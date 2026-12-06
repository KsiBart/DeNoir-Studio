"""MLX video experiment (docs/MLX_VIDEO.md): one LTX-2.5 image-to-video clip, Best (two-stage), like engines/ltx_video.py,
with the denoising transformer on PyTorch (the app today) or on MLX. Not part of the app.

  torch:   mlx_video_bench.py NAME --engine torch [--low] [--capture DIR]
  mlx:     mlx_video_bench.py NAME --engine mlx --quant q8|q4|mixed|bf16 [--stream DIR --resident K] [--budget 16|24] [--fake]
  1 step:  mlx_video_bench.py NAME --onestep DIR --quant ...      (MLX on the inputs a torch run captured, vs its outputs)
  export:  mlx_video_bench.py NAME --export DIR --quant ...       (pre-quantized block files for --stream)
  prequant: mlx_video_bench.py NAME --prequant ROOT --quant ...   (as the app writes them: prequant.ensure, twice)

Text encoder, connectors, VAE, audio VAE, vocoder and upsampler always run on the app's path (low-memory: text
encoder and connectors streamed). Peak = the process's physical footprint sampled every 0.1 s. Run it through
scripts/mlx_video_run.sh (GPU lock, owner idle, mem-ok, watchdog).
"""

import argparse
import ctypes
import json
import sys
import threading
import time
from pathlib import Path

import psutil

GB = 2**30
p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--engine", choices=["torch", "mlx"], default="mlx")
p.add_argument("--low", action="store_true", help="torch: the app's low-memory (streamed) path")
p.add_argument("--quant", default="q8")
p.add_argument("--stream", help="folder of exported blocks: stream them")
p.add_argument("--resident", type=int, default=-1, help="blocks kept loaded when streaming (-1: from the budget)")
p.add_argument("--ahead", type=int, default=2)
p.add_argument("--fake", action="store_true", help="streaming: skip reads (compute ceiling)")
p.add_argument("--budget", type=int, help="simulate a Mac with this many GB of RAM")
p.add_argument("--capture", help="torch: save the first transformer call of each stage here")
p.add_argument("--onestep", help="compare MLX with a capture folder")
p.add_argument("--export")
p.add_argument("--prequant")
p.add_argument("--f32", action="store_true", help="one step: activations in float32 (weights as loaded)")
p.add_argument("--frames", type=int, default=121)
p.add_argument("--w", type=int, default=1280)
p.add_argument("--h", type=int, default=704)
p.add_argument("--seed", type=int, default=7)
p.add_argument("--image", default="ferry.png")
p.add_argument("--out", default="/private/tmp/claude-501/s/519315766206/scratchpad/mlxv/out")
p.add_argument("--prompt", default="The man stands at the railing of the ferry and looks out over the river, he slowly turns his head "
               "towards the camera and back, the wind moves his scarf and hair, the ferry moves steadily past the city, "
               "the camera holds a medium close-up")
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
                "stage_s": {k: round(v, 1) for k, v in self.times.items() if k != "start"}}


m = Meter()
import mlx.core as mx  # noqa: E402
import torch  # noqa: E402

from atelier import config  # noqa: E402
from atelier.engines.mlx_video import blocks as B  # noqa: E402
from atelier.engines.mlx_video import prequant as P  # noqa: E402
from atelier.engines.mlx_video import transformer as T  # noqa: E402

from huggingface_hub import try_to_load_from_cache  # noqa: E402

snap = Path(try_to_load_from_cache("Lightricks/LTX-2.5-Diffusers", "model_index.json")).parent
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
result = {"name": a.name, "args": {k: v for k, v in vars(a).items() if k != "prompt"}}


def done(extra=None):
    result.update(m.report() | (extra or {}) | {"mlx_peak_gb": round(mx.get_peak_memory() / GB, 2)})
    print("RESULT " + json.dumps(result), flush=True)
    (out / f"{a.name}.json").write_text(json.dumps(result, indent=1))




def apply_budget():
    """What memory.usable gives a job on that Mac (2/3 of the RAM up to 36 GB), for MLX and torch alike."""
    if a.budget:
        ws = int(a.budget * GB * 2 / 3)
        mx.set_memory_limit(ws)
        mx.set_cache_limit(1 * GB)
        torch.mps.set_per_process_memory_fraction(min(1.0, ws / torch.mps.recommended_max_memory()))
        result["working_set_gb"] = round(ws / GB, 1)


apply_budget()

# --- export / one step ------------------------------------------------------------------------------------------
if a.export:
    m.mark("export")
    B.export(snap, a.quant, Path(a.export))
    done()
    sys.exit(0)

if a.prequant:
    m.mark("prequant")
    shown = []

    def show(f, stage):
        if not shown or f - shown[-1] >= 0.1 or f == 1:
            shown.append(f)
            print(f"progress {f:.2f} {stage}", flush=True)
    folder = P.ensure(snap, a.quant, root=Path(a.prequant), progress=show)
    m.mark("prequant-reuse")  # the second call must find the files current and write nothing
    assert P.ensure(snap, a.quant, root=Path(a.prequant)) == folder
    done({"folder": str(folder), "gb": round(sum(f.stat().st_size for f in folder.iterdir()) / GB, 2),
          "manifest": {k: v for k, v in json.loads((folder / P.MANIFEST).read_text()).items() if k != "files"}})
    sys.exit(0)

if a.onestep:
    import numpy as np

    m.mark("load")
    t = time.perf_counter()
    model = T.load(snap, a.quant)
    result["load_s"] = round(time.perf_counter() - t, 1)
    result["weights_gb"] = round(T.nbytes(model) / GB, 2)
    shim = T.TorchShim(model)
    if a.f32:
        T.DT = mx.float32
    for cap in sorted(Path(a.onestep).glob("*.pt")):
        d = torch.load(cap)
        m.mark(f"step-{cap.stem}")
        t = time.perf_counter()
        v, au = shim(**d["kwargs"])
        dt = time.perf_counter() - t
        ref_v, ref_a = d["out"]
        stats = {"s": round(dt, 2)}
        for tag, x, r in (("video", v, ref_v), ("audio", au, ref_a)):
            x, r = x.float().cpu().numpy().ravel(), r.float().cpu().numpy().ravel()
            diff = np.abs(x - r)
            stats[tag] = {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()), "ref_mean_abs": float(np.abs(r).mean()),
                          "cos": float(x @ r / (np.linalg.norm(x) * np.linalg.norm(r)))}
        result[cap.stem] = stats
        print(cap.stem, json.dumps(stats), flush=True)
    done()
    sys.exit(0)

# --- one clip ---------------------------------------------------------------------------------------------------
from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT, DISTILLED_SIGMA_VALUES, STAGE_2_DISTILLED_SIGMA_VALUES  # noqa: E402
from diffusers.utils import encode_video, load_image  # noqa: E402

from atelier.engines import ltx_video  # noqa: E402
from atelier.engines.memory import empty_torch_cache, free_torch_modules  # noqa: E402

m.mark("load")
eng = ltx_video.Engine()
low = a.engine == "mlx" or a.low
t2v, i2v, upsample = eng._pipes("Lightricks/LTX-2.5-Diffusers", lambda f, s: None, low)
apply_budget()  # _pipes set the app's own torch cap
streamer = None
embeds = {}
if a.engine == "mlx":
    # Staged: the prompt is encoded once, before the MLX transformer loads, and both stages reuse it (the app's torch
    # path encodes it again for the refine stage). The text encoder is streamed, so nothing of it stays.
    m.mark("text-encoder")
    with torch.inference_mode():
        pe, pm, _, _ = i2v.encode_prompt(prompt=a.prompt, do_classifier_free_guidance=False, device="mps")
    embeds = dict(prompt=None, prompt_embeds=pe, prompt_attention_mask=pm)
    empty_torch_cache()
    m.mark("load-mlx")
    if a.stream:
        resident = a.resident
        if resident < 0:  # from the budget: what is left after the torch parts and the activations
            total = (a.budget or 256) * GB
            budget = int(total * 2 / 3) if a.budget else total - B.reserve(total)
            torch_parts = torch.mps.driver_allocated_memory()
            blk = (Path(a.stream) / "block10.safetensors").stat().st_size
            resident = B.resident_for(budget, torch_parts + (Path(a.stream) / "top.safetensors").stat().st_size, 4 * GB, blk, 48)
        streamer = B.Streamer(snap, Path(a.stream), a.quant, resident, ahead=a.ahead, fake=a.fake)
        model = streamer.model
        if a.budget:
            mx.set_wired_limit(min(streamer.resident_bytes() + 2 * GB, int(a.budget * GB * 2 / 3)))
        result["resident_blocks"] = streamer.resident
        shim = T.TorchShim(model, streamer.provider, streamer.after)
    else:
        model = T.load(snap, a.quant)
        shim = T.TorchShim(model)
    result["mlx_weights_gb"] = round(T.nbytes(model) / GB, 2)
    if not a.budget:
        mx.set_cache_limit(2 * GB)
    first = {"stage": None}

    def on_call(kw):  # the text encoder ran just before: its freed torch buffers would sit beside the MLX model
        if first["stage"] != m.stage:
            first["stage"] = m.stage
            empty_torch_cache()
    shim.on_call = on_call
    T.install(t2v.transformer, shim)  # i2v shares the module
    free_torch_modules([t2v.transformer])  # the torch transformer's resident bits (0.5 GB) are never used now

if a.capture:
    cap_dir = Path(a.capture)
    cap_dir.mkdir(parents=True, exist_ok=True)
    seen = set()

    def pre(mod, args, kwargs):
        mod._cap = None
        if len(seen) < 2 and pre.stage not in seen:
            mod._cap = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in kwargs.items()}
        return None

    def post(mod, args, kwargs, output):
        if mod._cap is not None:
            torch.save({"kwargs": mod._cap, "out": tuple(o.detach().cpu() for o in output)}, cap_dir / f"{pre.stage}.pt")
            seen.add(pre.stage)
        return None

    pre.stage = "s1"
    t2v.transformer.register_forward_pre_hook(pre, with_kwargs=True)
    t2v.transformer.register_forward_hook(post, with_kwargs=True)

steps = []


def cb(pipe, i, t, kw):
    torch.mps.synchronize()
    steps.append(round(time.perf_counter(), 2))
    print(f"step {i + 1} {footprint() / GB:.1f} GB (torch {torch.mps.current_allocated_memory() / GB:.1f} / driver "
          f"{torch.mps.driver_allocated_memory() / GB:.1f}, mlx {mx.get_active_memory() / GB:.1f} + cache {mx.get_cache_memory() / GB:.1f})", flush=True)
    if a.engine == "mlx" and i + 1 == len(pipe.scheduler.sigmas) - 1:  # last step: MLX's cache goes before the VAE decode
        if streamer and a.budget and m.stage == "refine":  # small Mac: the VAE decode gets the resident blocks' room too
            for j in range(streamer.resident):
                streamer._drop(j)
        mx.clear_cache()
        empty_torch_cache()
    return kw


image = load_image(str(config.UPLOADS / a.image))
shared = dict(prompt=a.prompt, negative_prompt=DEFAULT_NEGATIVE_PROMPT, frame_rate=24.0, num_frames=a.frames,
              generator=torch.Generator("mps").manual_seed(a.seed), return_dict=False, image=image, **ltx_video.UNGUIDED)
shared |= embeds
m.mark("draft")
t0 = time.perf_counter()
with torch.inference_mode():
    lat, alat = i2v(width=a.w // 2, height=a.h // 2, sigmas=DISTILLED_SIGMA_VALUES, output_type="latent", callback_on_step_end=cb, **shared)
    empty_torch_cache()
    m.mark("upsample")
    lat = upsample(latents=lat, output_type="latent", return_dict=False)[0]
    if a.engine == "mlx" and a.budget:  # small Mac: the upsampler (1 GB) is done for this clip
        free_torch_modules([upsample.latent_upsampler])
    m.mark("refine")
    if a.capture:
        pre.stage = "s2"
    video, audio = i2v(latents=lat, audio_latents=alat, sigmas=STAGE_2_DISTILLED_SIGMA_VALUES, noise_scale=STAGE_2_DISTILLED_SIGMA_VALUES[0],
                       output_type="np", callback_on_step_end=cb, **shared)
torch.mps.synchronize()
gen = time.perf_counter() - t0
m.mark("encode")
encode_video(video[0], fps=24, output_path=str(out / f"{a.name}.mp4"), audio=audio[0].float().cpu(),
             audio_sample_rate=t2v.vocoder.config.output_sampling_rate)
extra = {"generate_s": round(gen, 1), "step_times": steps}
if streamer:
    extra["stream"] = streamer.stats | {"gb_read": round(streamer.stats["bytes"] / GB, 1)}
    (out / f"{a.name}-blocks.json").write_text(json.dumps(streamer.per_block))
done(extra)
