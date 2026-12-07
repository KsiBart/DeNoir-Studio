"""The app's own upscale engine on a simulated small Mac (docs/LOW_MEMORY.md, "SeedVR2 on 16 GB"): the real
`mlx_upscale.Engine.run` with memory.usable and the MLX limit set to what a Mac with --budget GB gives a job (2/3 of
its RAM), as the low-memory app checks did. Not part of the app.

  upscale_check.py NAME --image start-4.jpg --size 1024x1024 --scale 2 --budget 16|24 [--mode auto|on|off] [--seed 7]
  upscale_check.py NAME ... --force PLAN      run PLAN (full, q8, q4, tiled) at the asked factor, no lowering
  upscale_check.py NAME ... --force full --ref  the owner's full path with a 1 GB cache: the quality reference
  upscale_check.py NAME ... --cancel-after 20   Cancel 20 s into the VAE decode (as the queue does: the next
                                                progress call raises); reports the time to stop and the model's state

The input is an app sample (atelier/ui/assets/samples, fictional) cropped to the aspect and resized to --size.
Peak = the process's physical footprint sampled every 0.1 s, kept per stage (load, encode, DiT, decode, colour, save),
plus MLX's own peak per stage. Run it through scripts/mlx_video_run.sh (SCRIPT=upscale_check.py): GPU lock, owner
idle, mem-ok, watchdog.
"""

import argparse
import ctypes
import json
import threading
import time
from pathlib import Path

import psutil

GB = 2**30
p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--image", default="start-4.jpg")
p.add_argument("--size", default="1024x1024")
p.add_argument("--scale", type=float, default=2)
p.add_argument("--budget", type=int, default=0, help="simulate a Mac with this many GB of RAM (0: this Mac)")
p.add_argument("--mode", default="auto", help="Settings → Low-memory mode")
p.add_argument("--force", default="", help="run this plan at the asked factor (diagnostics)")
p.add_argument("--keep-factor", action="store_true", help="with --force: lower the factor as the engine does")
p.add_argument("--ref", action="store_true", help="the full path with a 1 GB cache (same picture, docs/LOW_MEMORY.md)")
p.add_argument("--seed", type=int, default=7)
p.add_argument("--cancel-after", type=float, default=0, help="seconds into the decode to cancel at (0: never)")
p.add_argument("--out", default="/private/tmp/claude-501/s/519315766206/scratchpad/up/out")
a = p.parse_args()


def footprint():
    buf = (ctypes.c_uint64 * 64)()
    ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(psutil.Process().pid, 2, buf)
    return buf[9]


class Meter:
    def __init__(self):
        self.peak, self.stage, self.peaks, self.mlx, self.times, self.t0 = 0, "start", {}, {}, {}, time.perf_counter()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        n = 0
        while True:
            n += 1
            if n % 300 == 0:  # a heartbeat every 30 s: the runner's watchdog kills a run silent for 2 min
                print(f"[beat] {self.stage} {footprint() / GB:.2f} GB", flush=True)
            f = footprint()
            self.peak = max(self.peak, f)
            self.peaks[self.stage] = max(self.peaks.get(self.stage, 0), f)
            time.sleep(0.1)

    def mark(self, stage):
        if stage == self.stage:
            return
        now = time.perf_counter()
        self.times[self.stage] = self.times.get(self.stage, 0) + now - self.t0
        if "mx" in globals():
            self.mlx[self.stage] = max(self.mlx.get(self.stage, 0), mx.get_peak_memory())
            mx.reset_peak_memory()
        self.t0, self.stage = now, stage
        mlx = f" (MLX active {mx.get_active_memory() / GB:.2f}, cache {mx.get_cache_memory() / GB:.2f})" if "mx" in globals() else ""
        print(f"[stage] {stage} {footprint() / GB:.2f} GB{mlx}", flush=True)

    def report(self):
        self.mark("end")
        r = lambda d: {k: round(v / GB, 2) for k, v in d.items() if k not in ("start", "end")}  # noqa: E731
        return {"peak_gb": round(self.peak / GB, 2), "stage_peak_gb": r(self.peaks), "mlx_peak_gb": r(self.mlx),
                "stage_s": {k: round(v, 1) for k, v in self.times.items() if k != "start"}}


m = Meter()
import os  # noqa: E402

os.environ["HF_HUB_OFFLINE"] = "1"  # never download: the weights are installed
from atelier import config, jobs, models  # noqa: E402  (first: it points HF_HUB_CACHE at the models folder)
import mlx.core as mx  # noqa: E402
from mflux.models.common.vae.vae_util import VAEUtil  # noqa: E402
from mflux.models.seedvr2.model.seedvr2_transformer.transformer import SeedVR2Transformer  # noqa: E402
from mflux.models.seedvr2.variants.upscale.seedvr2_util import SeedVR2Util  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from atelier.engines import memory, mlx_upscale  # noqa: E402

model = models.BY_ID["seedvr2-7b"]
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
result = {"name": a.name, "args": vars(a)}
if a.budget:  # what memory.usable / cap_mlx give a job on that Mac
    ws = int(a.budget * GB * 2 / 3)
    memory.usable = lambda: ws

    def cap_mlx():
        mx.set_memory_limit(ws)
        return ws
    memory.cap_mlx = mlx_upscale.cap_mlx = cap_mlx
    result["working_set_gb"] = round(ws / GB, 1)
settings = config.settings()
config.settings = lambda: settings | {"low_memory": a.mode}
if a.force:  # this plan, at the asked factor (the free-memory lowering is what is being measured)
    mlx_upscale.low_plan = lambda *_, **__: None if a.force == "full" else a.force
    if not a.keep_factor:
        mlx_upscale.factor = lambda w, h, scale, free=None: mlx_upscale.upscale_factor(w, h, scale)
if a.ref:
    mlx_upscale.need = lambda *_, **__: (mlx_upscale.WORKING_GB + 1) * GB
mlx_upscale.random.randrange = lambda n: a.seed

w, h = map(int, a.size.split("x"))
src = Image.open(Path(__file__).parent.parent / "atelier/ui/assets/samples" / a.image).convert("RGB")
name = f"{Path(a.image).stem}-{w}x{h}.png"
ImageOps.fit(src, (w, h), Image.LANCZOS).save(config.UPLOADS / name)


def staged(stage, fn):
    def run(*args, **kw):
        m.mark(stage)
        r = fn(*args, **kw)
        mx.eval(r) if isinstance(r, mx.array) else None
        return r
    return run


VAEUtil.encode = staticmethod(staged("encode", VAEUtil.encode))
VAEUtil.decode = staticmethod(staged("decode", VAEUtil.decode))
SeedVR2Transformer.__call__ = staged("DiT", SeedVR2Transformer.__call__)
SeedVR2Util.apply_color_correction = staticmethod(staged("colour", SeedVR2Util.apply_color_correction))

job = jobs.Job(kind="upscale", model=model.id, params={"image": name, "scale": a.scale})
mp, least = w * h * a.scale**2 / 1e6, w * h * min(2, a.scale) ** 2 / 1e6
result["plan"] = memory.low_plan(model, mp, least_mp=least)
result["need_gb"] = round(memory.need(model, mp, least_mp=least) / GB, 1)
m.mark("import")
t0 = time.perf_counter()
ticks, cancel = [], {}  # (seconds, progress, text) of every progress call; when Cancel was asked


def progress(f, s=""):
    now = time.perf_counter()
    ticks.append((round(now - t0, 2), round(f, 4), s))
    if a.cancel_after and s.startswith("Decoding") and "decode" not in cancel:
        cancel["decode"] = now
        threading.Timer(a.cancel_after, lambda: cancel.setdefault("asked", time.perf_counter())).start()
    if "asked" in cancel:
        raise jobs.Cancelled()
    m.mark("load" if f < 0.3 else "save" if f >= 1 else m.stage)


engine = mlx_upscale.Engine()
try:
    files = engine.run(job, model, progress)
    result["file"] = str(files[0])
    result["size"] = Image.open(files[0]).size
except jobs.Cancelled:
    stopped = time.perf_counter()
    result["cancel_s"] = round(stopped - cancel["asked"], 2)  # Cancel asked → the job's thread out of the engine
    em = engine._model
    result["restored"] = {"transformer": type(em.transformer).__name__, "tiling_config": str(em.tiling_config),
                          "vae_wrappers_left": sorted(k for k in vars(em.vae) if k in ("encode", "decode"))}
except Exception as e:  # noqa: BLE001
    result["error"] = str(e)
result["seconds"] = round(time.perf_counter() - t0, 1)
tiles = [t for t in ticks if " · tile " in t[2]]
result["ticks"] = {"count": len(ticks), "tiles": len(tiles), "firsts": [t for t in tiles if " · tile 1 of " in t[2]],
                   "last": ticks[-2:], "max_gap_s": round(max((b[0] - x[0] for x, b in zip(tiles, tiles[1:])), default=0), 2)}
result["params"] = {k: v for k, v in job.params.items() if k in ("scale_used", "low_memory", "low_plan")}
result |= m.report()
if "file" in result:
    dst = out / f"{a.name}.png"
    Path(result["file"]).replace(dst)
    result["file"] = str(dst)
print("RESULT " + json.dumps(result), flush=True)
