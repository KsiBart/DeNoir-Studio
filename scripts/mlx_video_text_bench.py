"""MLX video experiment, step 2 · text (docs/MLX_VIDEO.md): LTX-2.5's Gemma-4 text encoder and connectors on MLX
(engines/mlx_video/text.py) against the app's torch path. Not part of the app.

  torch:   mlx_video_text_bench.py NAME --ref                 (the app's full path on MPS; saves the reference)
  mlx:     mlx_video_text_bench.py NAME --quant bf16|q8|q4 [--folder DIR]
           text.encode per prompt (timed, peak), text.prompt_embeds per prompt (saved), then real tensors handed
           across: MLX prompt embeds -> torch connectors, torch prompt embeds -> MLX connectors (ConnectorsShim)
  export:  mlx_video_text_bench.py NAME --export DIR --quant q8|q4
  compare: mlx_video_text_bench.py NAME --compare             (CPU, the tables from the saved runs)

Peak = the process's physical footprint sampled every 0.1 s. Run it through scripts/mlx_video_run.sh with
SCRIPT=mlx_video_text_bench.py (GPU lock, owner idle, mem-ok, watchdog).
"""

import argparse
import ctypes
import gc
import json
import threading
import time
from pathlib import Path

import psutil

GB = 2**30
PROMPTS = {
    "empty": "",
    "neutral": "The scene comes to life with natural, subtle motion; the camera holds steady.",  # engines.STILL_MOTION
    "ferry": "The man stands at the railing of the ferry and looks out over the river, he slowly turns his head towards "
             "the camera and back, the wind moves his scarf and hair, the ferry moves steadily past the city, the camera "
             "holds a medium close-up",
    "dialogue": "A lighthouse keeper in a yellow raincoat climbs the spiral stairs with a lantern while rain drums on the "
                "windows. She stops at the top, looks out to sea and says, \"The ships are late tonight.\" Thunder rolls "
                "in the distance and the lamp begins to turn.",
    "long": "A wide, slow dolly shot through a floating night market on a calm river in an invented city. Wooden boats "
            "lit by paper lanterns drift side by side, their decks piled with copper teapots, bolts of indigo cloth and "
            "baskets of glowing blue fruit. A vendor in a patched green coat lifts a steaming pot and pours tea into "
            "small clay cups, the steam curling into the cold air. Children on a footbridge lean over the rail and "
            "point at a paper boat with a candle inside. Reflections of the lanterns ripple and break on the water. "
            "Soft accordion music plays from somewhere upstream, mixed with low chatter, the creak of oars and a "
            "distant bell. The camera glides forward at walking pace, keeping the vendor in the left third of the "
            "frame, warm orange light against deep blue shadows, shallow depth of field, gentle film grain.",
}
p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--ref", action="store_true")
p.add_argument("--quant", default="q8")
p.add_argument("--folder", help="pre-quantized text encoder layers (--export)")
p.add_argument("--export")
p.add_argument("--compare", action="store_true")
p.add_argument("--repeat", type=int, default=1, help="encode each prompt this many times (time spread)")
p.add_argument("--out", default="/private/tmp/claude-501/s/519315766206/scratchpad/mlxv-text/out")
a = p.parse_args()


def footprint():
    buf = (ctypes.c_uint64 * 64)()
    ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(psutil.Process().pid, 2, buf)
    return buf[9]


class Meter:
    def __init__(self):
        self.peak, self.stage, self.stage_peak, self.times, self.t0 = 0, "start", {}, {}, time.perf_counter()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            f = footprint()
            self.peak = max(self.peak, f)
            self.stage_peak[self.stage] = max(self.stage_peak.get(self.stage, 0), f)
            time.sleep(0.1)

    def mark(self, stage):
        now = time.perf_counter()
        self.times[self.stage] = self.times.get(self.stage, 0) + now - self.t0
        self.t0, self.stage = now, stage
        print(f"[stage] {stage} {footprint() / GB:.1f} GB", flush=True)

    def report(self):
        self.mark("end")
        return {"peak_gb": round(self.peak / GB, 2), "stage_peak_gb": {k: round(v / GB, 2) for k, v in self.stage_peak.items()},
                "stage_s": {k: round(v, 2) for k, v in self.times.items() if k != "start"}}


m = Meter()
from atelier import config  # noqa: E402,F401  (first: points the HF cache at $ATELIER_HOME/models/hf)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import try_to_load_from_cache  # noqa: E402

snap = Path(try_to_load_from_cache("Lightricks/LTX-2.5-Diffusers", "model_index.json")).parent
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
result = {"name": a.name, "args": vars(a)}


def done(extra=None):
    result.update(m.report() | (extra or {}))
    print("RESULT " + json.dumps(result), flush=True)
    (out / f"{a.name}.json").write_text(json.dumps(result, indent=1))


def real_rows(embeds, mask):
    """The prompt's own token rows of (1, 1024, F) prompt embeds, bf16 on the CPU (padding rows are zeroed later)."""
    return embeds[0, mask[0].bool()].to("cpu", torch.bfloat16).clone()


def torch_connectors():
    from diffusers import LTX2TextConnectors

    co = LTX2TextConnectors.from_pretrained(str(snap / "connectors"), dtype=torch.bfloat16).to("mps").eval()
    for module in co.modules():  # as engines/ltx_video.py: Metal has no float64
        if getattr(module, "double_precision", False):
            module.double_precision = False
    return co


def padded(rows, n=1024):
    x = torch.zeros(1, n, rows.shape[-1], dtype=torch.bfloat16)
    x[0, n - rows.shape[0]:] = rows
    mask = torch.zeros(1, n, dtype=torch.int64)
    mask[0, n - rows.shape[0]:] = 1
    return x.to("mps"), mask.to("mps")


# --- torch reference: the app's full path ---------------------------------------------------------------------
if a.ref:
    from diffusers import LTX2Pipeline

    m.mark("load")
    pipe = LTX2Pipeline.from_pretrained(str(snap), dtype=torch.bfloat16, prompt_enhancer=None, transformer=None, vae=None,
                                        audio_vae=None, vocoder=None, duration_head=None, connectors=None)
    pipe.text_encoder.to("mps")
    co = torch_connectors()
    ref = {}
    for key, prompt in PROMPTS.items():
        for r in range(a.repeat):
            m.mark(f"encode {key}")
            with torch.no_grad():
                pe, pm, _, _ = pipe.encode_prompt(prompt, do_classifier_free_guidance=False, device="mps")
                v, au, vm = co(pe, pm, padding_side="left")
                torch.mps.synchronize()
        ref[key] = {"n": int(pm.sum()), "ids": pipe.tokenizer(prompt.strip())["input_ids"], "hidden": real_rows(pe, pm),
                    "video": v[0].cpu(), "audio": au[0].cpu(), "mask": vm[0].cpu()}
        print(key, ref[key]["n"], "tokens", flush=True)
    m.mark("save")
    torch.save(ref, out / f"{a.name}.pt")
    done()
    raise SystemExit

import mlx.core as mx  # noqa: E402

from atelier.engines.mlx_video import text  # noqa: E402

if a.export:
    m.mark("export")
    text.export(snap, a.quant, Path(a.export))
    done({"export_gb": round(sum(f.stat().st_size for f in Path(a.export).glob("*.safetensors")) / GB, 2)})
    raise SystemExit


# --- compare ----------------------------------------------------------------------------------------------------
def metrics(got, want):
    if not len(want):  # the empty prompt has no tokens (Gemma-4's tokenizer adds no BOS): nothing to compare
        return None
    g, w = got.double().reshape(len(got), -1), want.double().reshape(len(want), -1)
    cos = (g * w).sum(1) / (g.norm(dim=1) * w.norm(dim=1)).clamp_min(1e-30)
    return {"cos_min": round(cos.min().item(), 5), "cos_mean": round(cos.mean().item(), 5),
            "max_abs": round((g - w).abs().max().item(), 4), "ref_max": round(w.abs().max().item(), 2)}


if a.compare:
    ref = torch.load(out / "ref.pt")
    rows = {}
    for f in sorted(out.glob("mlx-*.pt")):
        run = torch.load(f)
        name = f.stem
        for key in PROMPTS:
            r, g = ref[key], run[key]
            assert g["ids"] == r["ids"], f"{name} {key}: tokens differ"
            rows.setdefault(name, {})[key] = {
                "n": r["n"], "hidden": metrics(g["hidden"], r["hidden"]),
                "video": metrics(g["video"], r["video"]), "audio": metrics(g["audio"], r["audio"]),
                "mlx_enc+torch_conn video": metrics(g["across_video"], r["video"]),
                "torch_enc+mlx_conn video": metrics(g["shim_video"], r["video"]),
                "torch_enc+mlx_conn audio": metrics(g["shim_audio"], r["audio"])}
    (out / "compare.json").write_text(json.dumps(rows, indent=1))
    for name, per in rows.items():
        for key, r in per.items():
            print(name, key, r["n"], json.dumps({k: v for k, v in r.items() if k != "n"}))
    raise SystemExit


# --- MLX --------------------------------------------------------------------------------------------------------
folder = Path(a.folder) if a.folder else None
saved = {}
times = {}
for key, prompt in PROMPTS.items():
    for r in range(a.repeat):
        m.mark(f"encode {key}")
        t = time.perf_counter()
        enc = text.encode(snap, [prompt], a.quant, folder)
        torch.mps.synchronize()
        times.setdefault(key, []).append(round(time.perf_counter() - t, 2))
        gc.collect()  # enc (12 MB of embeddings) stays: the comparison uses the last one
        print(f"after encode {key}: footprint {footprint() / GB:.2f} GB, mlx active {mx.get_active_memory() / GB:.2f} cache "
              f"{mx.get_cache_memory() / GB:.2f}, torch driver {torch.mps.driver_allocated_memory() / GB:.2f}", flush=True)
    m.mark(f"embeds {key}")
    t = time.perf_counter()
    pe, pm = text.prompt_embeds(snap, [prompt], a.quant, folder)
    times.setdefault(f"embeds {key}", []).append(round(time.perf_counter() - t, 2))
    ids, msk = text.tokenize(snap, [prompt])
    saved[key] = {"ids": ids[0][msk[0] == 1].tolist(), "hidden": real_rows(pe, pm), "video": enc["video"][0].cpu(),
                  "audio": enc["audio"][0].cpu(), "mx_peak_gb": round(mx.get_peak_memory() / GB, 2)}
    del enc, pe, pm
    mx.reset_peak_memory()
result["encode_s"] = times
result["mx_peak_gb"] = {k: v["mx_peak_gb"] for k, v in saved.items()}

# hand real tensors across both ways (not part of the timed encode)
m.mark("across")
ref = torch.load(out / "ref.pt")
co = torch_connectors()
shim = text.ConnectorsShim(text.connectors(snap, a.quant))
with torch.no_grad():
    for key in PROMPTS:
        x, mask = padded(saved[key]["hidden"])
        saved[key]["across_video"] = co(x, mask)[0][0].cpu()  # MLX prompt embeds -> torch connectors
        x, mask = padded(ref[key]["hidden"])
        v, au, vm = shim(x, mask)  # torch prompt embeds -> MLX connectors
        assert vm.dtype == torch.int64 and v.dtype == torch.bfloat16
        saved[key]["shim_video"], saved[key]["shim_audio"] = v[0].cpu(), au[0].cpu()
torch.save(saved, out / f"mlx-{a.name}.pt")
done()
