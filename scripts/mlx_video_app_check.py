"""The app's own video engine on a simulated small Mac (docs/MLX_VIDEO.md, "Step 2 · wiring"): the real
`ltx_video.Engine.run` (and `long_video.run` for --long) with memory.usable, the MLX limit and the torch MPS fraction
set to what a Mac with --budget GB gives a job (2/3 of its RAM), as the low-memory app checks did. Not part of the app.

  mlx_video_app_check.py NAME --budget 16|24 [--seconds 5] [--image start-1.jpg] [--fast] [--long 30]
  mlx_video_app_check.py NAME --torch [--seconds 5] [--image ...]       the full torch path (Low-memory mode Off)
  mlx_video_app_check.py NAME --baseline [--image ...]                  the process before the prompt is read

Peak = the process's physical footprint sampled every 0.1 s, kept per progress stage. Run it through
scripts/mlx_video_run.sh (SCRIPT=mlx_video_app_check.py): GPU lock, owner idle, mem-ok, watchdog.
"""

import argparse
import ctypes
import json
import re
import shutil
import threading
import time
from pathlib import Path

import psutil

GB = 2**30
p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--budget", type=int, default=0, help="simulate a Mac with this many GB of RAM (0: this Mac)")
p.add_argument("--seconds", type=float, default=5)
p.add_argument("--long", type=float, default=0, help="a long video of this many seconds (joined clips)")
p.add_argument("--image", default="", help="a start image from atelier/ui/assets/samples (image to video)")
p.add_argument("--fast", action="store_true")
p.add_argument("--torch", action="store_true", help="Low-memory mode Off: the full torch path")
p.add_argument("--baseline", action="store_true")
p.add_argument("--seed", type=int, default=7)
p.add_argument("--w", type=int, default=1280)
p.add_argument("--h", type=int, default=704)
p.add_argument("--out", default="/private/tmp/claude-501/s/519315766206/scratchpad/mlxv/out")
p.add_argument("--prompt", default="")
a = p.parse_args()
T2V = ("A red wooden fishing boat rocks gently beside an empty pier at dawn, gulls circle overhead, small waves lap "
       "against the posts, mist lifts off the water, the camera slowly pans to the right")
I2V = ("Morning mist drifts slowly across the calm forest lake, small ripples spread over the water, the tall pines "
       "sway a little in the wind, a bird calls in the distance, the camera slowly pushes forward")


def footprint():
    buf = (ctypes.c_uint64 * 64)()
    ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(psutil.Process().pid, 2, buf)
    return buf[9]


def key(stage: str) -> str:
    """'Clip 2 of 3 · Refine · step 2/3' -> 'clip2 Refine'; '… · 40%' and step numbers dropped."""
    clip = re.match(r"Clip (\d+) of \d+(?: · )?", stage)
    s = stage[clip.end():] if clip else stage
    s = re.sub(r"( · )?step \d+/\d+$", "", s)
    s = re.sub(r" · \d+%$", "", s)
    s = re.sub(r" · \d+ of \d+ GB$", "", s)
    s = s or "Steps"
    return f"clip{clip.group(1)} {s}" if clip else s


class Meter:
    def __init__(self):
        self.peak, self.stage, self.peaks, self.times, self.t0 = 0, "start", {}, {}, time.perf_counter()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            f = footprint()
            self.peak = max(self.peak, f)
            self.peaks[self.stage] = max(self.peaks.get(self.stage, 0), f)
            time.sleep(0.1)

    def mark(self, stage):
        if stage == self.stage:
            return
        now = time.perf_counter()
        self.times[self.stage] = self.times.get(self.stage, 0) + now - self.t0
        self.t0, self.stage = now, stage
        print(f"[stage] {stage} {footprint() / GB:.2f} GB", flush=True)

    def report(self):
        self.mark("end")
        return {"peak_gb": round(self.peak / GB, 2), "stage_peak_gb": {k: round(v / GB, 2) for k, v in self.peaks.items()},
                "stage_s": {k: round(v, 1) for k, v in self.times.items() if k != "start"}}


m = Meter()
import mlx.core as mx  # noqa: E402
import torch  # noqa: E402

from atelier import config, jobs, long_video, models  # noqa: E402
from atelier import server  # noqa: E402,F401  (the app's server modules, as in the running app)
from atelier.engines import ltx_video, memory  # noqa: E402

import logging, sys  # noqa: E401,E402

from atelier import crashlog  # noqa: E402

crashlog.log.addHandler(logging.StreamHandler(sys.stdout))
crashlog.log.setLevel(logging.INFO)
model = models.BY_ID["ltx-2.5"]
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
result = {"name": a.name, "args": vars(a)}
if a.budget:  # what memory.usable / cap_mlx / cap_torch give a job on that Mac
    ws = int(a.budget * GB * 2 / 3)
    rec = torch.mps.recommended_max_memory()
    memory.usable = lambda: ws

    def cap_mlx():
        mx.set_memory_limit(ws)
        return ws

    def cap_torch():
        torch.mps.set_per_process_memory_fraction(min(1.0, ws / rec))
        return ws
    memory.cap_mlx, memory.cap_torch, ltx_video.cap_torch = cap_mlx, cap_torch, cap_torch
    result["working_set_gb"] = round(ws / GB, 1)
settings = config.settings()
config.settings = lambda: settings | {"low_memory": "off" if a.torch else "auto"}
image = ""
if a.image:
    image = a.image
    shutil.copy(Path(__file__).parent.parent / "atelier/ui/assets/samples" / a.image, config.UPLOADS / a.image)
prompt = a.prompt or (I2V if a.image else T2V)
seconds = a.long or a.seconds
params = {"prompt": prompt, "frames": int(round(seconds * 24)) + 1, "fps": 24, "width": a.w, "height": a.h, "seed": a.seed,
          "fast": a.fast} | ({"image": image} if image else {})
job = jobs.Job(kind="video", model=model.id, params=params)
result["plan"] = memory.low_plan(model, seconds=a.seconds)
result["is_long"] = long_video.is_long(model, params)  # what the queue decides: joined clips or one
result["need_gb"] = round(memory.need(model, seconds=min(seconds, memory.clip_cap(model))) / GB, 1)
engine = ltx_video.Engine()
m.mark("import")

if a.baseline:  # the process as the app holds it before the prompt is read: server, torch, the shells, the VAE encoder
    from atelier.engines.mlx_video import blocks, decode, text  # noqa: F401

    engine._mlx_pipes(ltx_video._snapshot(model.repo))
    torch.mps.synchronize()
    time.sleep(4)
    m.mark("baseline text to video")
    result["baseline_t2v_gb"] = round(footprint() / GB, 2)
    engine._vae_encoder()
    torch.mps.synchronize()
    time.sleep(4)
    m.mark("baseline image to video")
    result["baseline_i2v_gb"] = round(footprint() / GB, 2)
    result["torch_gb"] = round(torch.mps.driver_allocated_memory() / GB, 2)
else:
    from atelier.engines.mlx_video import transformer as T

    t0 = time.perf_counter()
    call = T.TorchShim.__call__

    def shim_call(self, *args, **kw):  # the steps' stage starts with the first transformer call, not the first step's end
        if m.stage.endswith(("Loading model", "Upscaling")):
            m.mark(((m.stage.split(" ")[0] + " ") if m.stage.startswith("clip") else "") +
                   ("Refine" if m.stage.endswith("Upscaling") else "Steps" if a.fast else "Draft"))
        return call(self, *args, **kw)
    T.TorchShim.__call__ = shim_call

    def progress(f, stage=""):
        m.mark(key(stage) if stage else m.stage)
        print(f"progress {f:.3f} {stage}", flush=True)

    if a.long:
        clip = lambda params, prog: engine.run(jobs.Job(kind="video", model=model.id, params=params, id=job.id), model, prog)  # noqa: E731
        result["clips"] = long_video.plan(params["frames"], 24, memory.clip_cap(model))
        files = long_video.run(job, model, job.params, clip, progress)
    else:
        files = engine.run(job, model, progress)
    torch.mps.synchronize()
    result["total_s"] = round(time.perf_counter() - t0, 1)
    m.mark("done")
    result["generate_s"] = round(result["total_s"] - sum(v for k, v in m.times.items() if "Preparing" in k), 1)
    mp4 = next(Path(f) for f in files if str(f).endswith(".mp4"))
    keep = out / f"{a.name}.mp4"
    shutil.copy(mp4, keep)
    result["mp4"] = str(keep)
    result["params"] = {k: v for k, v in job.params.items() if k != "prompt"}
    for f in files:
        Path(f).unlink(missing_ok=True)
result.update(m.report() | {"mlx_peak_gb": round(mx.get_peak_memory() / GB, 2)})
print("RESULT " + json.dumps(result), flush=True)
(out / f"{a.name}.json").write_text(json.dumps(result, indent=1))
