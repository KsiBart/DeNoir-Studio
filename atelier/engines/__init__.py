"""Engines turn a job into output files. Each engine is a module with one class implementing `Engine`.

An engine is imported only when its first job runs, so the app starts fast and a broken engine
(for example a missing optional dependency) does not take the others down.

To add an engine: write `atelier/engines/<name>.py` with a class `Engine`, add it to ENGINES below,
then add models that use it to atelier/models.py.
"""

import importlib
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path
from typing import Callable, Protocol

from .. import config

ENGINES = {
    "mlx_image": "atelier.engines.mlx_image",
    "ltx_video": "atelier.engines.ltx_video",
    "facefusion": "atelier.engines.facefusion",
    "mlx_upscale": "atelier.engines.mlx_upscale",
    "birefnet": "atelier.engines.birefnet",
}

Progress = Callable[..., None]  # progress(fraction_0_to_1, stage_text=""); raises jobs.Cancelled when cancelled

# Sizes each engine accepts: (multiple, smallest side, largest side). Its _snap rounds to these.
GRID = {"ltx_video": (64, 256, 1920), "mlx_image": (16, 256, 2048)}


def fit(aspect: float, pixels: int, engine: str) -> tuple[int, int]:
    """Width and height with this aspect ratio (width / height) and about `pixels` pixels, on the engine's grid
    and within its limits. A start image's shape ("Original"): a 3:4 photo stays portrait.
    The UI shows the same rule before you press Generate (`fit` in ui/js/views/studio.js): change both together."""
    step, lo, hi = GRID[engine]
    w, h = (pixels * aspect) ** 0.5, (pixels / aspect) ** 0.5
    k = min(hi / max(w, h), max(lo / min(w, h), 1))  # very wide or tall: shrink to fit hi first, then grow to lo
    return tuple(max(lo, min(hi, int(v * k / step + 0.5) * step)) for v in (w, h))


# A clip from a start image may come without a prompt (owner, 2026-12-06): the photo moves naturally.
STILL_MOTION = "The scene comes to life with natural, subtle motion; the camera holds steady."


def video_prompt(prompt) -> str:
    """The prompt LTX gets: as sent, or Camera / Motion chip words alone (their leading ", " dropped), or STILL_MOTION."""
    text = str(prompt or "").strip().lstrip(", ").strip()
    return text or STILL_MOTION


def overlap(fps: float) -> int:
    """Frames a long video's next clip repeats from the one before (long_video.py): about a second, on LTX's 8n + 1
    grid (25 at 24 fps), so the picture's motion and the sound carry on across the join."""
    return max(1, int(float(fps) / 8 + 0.5)) * 8 + 1  # rounds as the Video screen's JavaScript does


UPSCALE_MAX_SIDE = 4096


def upscale_factor(width: int, height: int, scale: float) -> float:
    """The scale an upscale uses: as asked, lowered so the long side stays within UPSCALE_MAX_SIDE."""
    return min(float(scale), UPSCALE_MAX_SIDE / max(width, height))


def clip_seconds(work) -> float:
    """A video job's (or one long-video clip's) length in seconds, which its memory need grows with (memory.need,
    Model.gb_per_s); 0 for other jobs and when no length was sent (the model's default)."""
    p = work.params
    try:
        return (float(p["frames"]) - 1) / float(p.get("fps") or 24) if work.kind == "video" and p.get("frames") else 0.0
    except (TypeError, ValueError):  # the engine reports a bad length; the memory guard must not fail the job
        return 0.0


def output_megapixels(work, least: bool = False) -> float:
    """The output size in megapixels of an upscale or a text-to-image job, which their memory need grows with
    (memory.need); 0 for other jobs (an edit or extend works at ~1 MP). least: an upscale's output at ×2 at most
    (memory.low_plan least_mp), 0 for other jobs."""
    p = work.params
    if work.kind == "image" and not (p.get("edit_image") or p.get("extend")) and not least:
        try:
            return float(p.get("width", 1024)) * float(p.get("height", 1024)) / 1e6
        except (TypeError, ValueError):  # the engine reports a bad size; the memory guard must not fail the job
            return 0.0
    if work.kind != "upscale" or not p.get("image"):
        return 0.0
    from PIL import Image

    try:
        with Image.open(config.UPLOADS / work.params["image"]) as im:
            w, h = im.size
    except OSError:  # unreadable: the engine reports that; the memory guard must not fail the job
        return 0.0
    f = upscale_factor(w, h, work.params.get("scale", 2))
    return w * h * (min(2.0, f) if least else f) ** 2 / 1e6


class Engine(Protocol):
    def run(self, job, model, progress: Progress) -> list[Path]:
        """Run the job; return the files written under config.OUTPUTS."""

    def unload(self) -> None:
        """Free memory held by loaded weights."""


_loaded: dict[str, Engine] = {}
PREVIEWS: dict[str, bytes] = {}  # job id -> newest step preview (JPEG) while it runs; served at /api/jobs/<id>/preview
_lock = threading.Lock()  # jobs can run in parallel (Settings → parallel jobs), one per engine


def get(name: str, busy: set[str] = frozenset()) -> Engine:
    """The engine, loaded on first use. With keep_models_loaded off, other idle engines are unloaded first;
    engines in `busy` are running a job and are never unloaded."""
    with _lock:
        idle = {} if name in _loaded or config.settings()["keep_models_loaded"] else {n: _loaded.pop(n) for n in list(_loaded) if n not in busy}
        if name not in _loaded:
            _loaded[name] = importlib.import_module(ENGINES[name]).Engine()
        engine = _loaded[name]
    for other, e in idle.items():  # outside the lock: on_own_thread takes it too
        on_own_thread(other, e.unload)
    return engine


def unload_idle(keep: str, busy: set[str] = frozenset()) -> bool:
    """Free every loaded engine but `keep` and those in `busy`; True if any was freed. For a job that ran out of
    memory because models kept loaded for later (keep_models_loaded) hold it."""
    with _lock:
        idle = {n: _loaded.pop(n) for n in list(_loaded) if n != keep and n not in busy}
    for name, e in idle.items():
        on_own_thread(name, e.unload)
    return bool(idle)


_threads: dict[str, ThreadPoolExecutor] = {}
MEMORY: dict[str, int] = {}  # engine -> GPU bytes it reported after its last load or job (read by the Monitor)


def read_ahead(files: list[Path], progress: Progress, label: str = "Loading model") -> None:
    """Read weight files once, in big sequential chunks, before a framework maps them. From a USB drive this is
    about three times faster than the page faults of a memory-mapped load (LTX-2.5: ~75 s instead of ~4 min), shows
    real progress, and lets Cancel stop the load (progress raises Cancelled). Files already in memory read in seconds."""
    total = sum(f.stat().st_size for f in files) or 1
    done, shown, buf = 0, 0, bytearray(64 << 20)
    for f in files:
        with open(f, "rb", buffering=0) as fh:
            while n := fh.readinto(buf):
                done += n
                if done - shown >= 1 << 30 or done == total:  # one update per GB
                    shown = done
                    progress(0, f"{label} · {done / 1e9:.0f} of {total / 1e9:.0f} GB")


def on_own_thread(name: str, fn, *args):
    """Run fn on the engine's own thread and wait. MLX (and Metal) tie GPU streams to the thread that created them:
    an engine loaded on one thread and run on another fails with "There is no Stream(gpu, 0) in current thread".
    The queue's workers change from job to job, so each engine keeps one thread for life; exceptions (Cancelled
    too) come back to the caller unchanged."""
    with _lock:
        pool = _threads.setdefault(name, ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"engine-{name}"))
    return pool.submit(fn, *args).result()


MLX = ("mlx_image", "mlx_upscale")  # engines on the process's one MLX allocator


def held(engines_: list[dict]) -> int:
    """GPU memory loaded() engines hold together: the shared MLX figure counted once."""
    return sum(e["memory"] or 0 for e in engines_ if e["name"] not in MLX) + max((e["memory"] or 0 for e in engines_ if e["name"] in MLX), default=0)


def loaded() -> list[dict]:
    """Engines holding weights right now, with the GPU memory their framework reports. Never imports a framework."""
    import sys

    out = []
    for name in _loaded:
        mem = None
        if name in MLX and "mlx.core" in sys.modules:  # one counter for the whole process: each MLX engine shows the total
            mx = sys.modules["mlx.core"]
            mem = mx.get_active_memory() + mx.get_cache_memory()  # freed buffers MLX keeps still count in the footprint
        else:  # torch's MPS counters wait for the engine's GPU work: never call them from the Monitor's thread
            mem = MEMORY.get(name)
        out.append({"name": name, "memory": mem})
    return out


def unload(name: str) -> bool:
    """Free one engine's weights (the Monitor's Unload beside its memory); False if it was not loaded."""
    with _lock:
        engine = _loaded.pop(name, None)
    if engine:
        on_own_thread(name, engine.unload)
    return engine is not None


def unload_all() -> None:
    with _lock:
        engines = dict(_loaded)
        _loaded.clear()
    for name, engine in engines.items():
        on_own_thread(name, engine.unload)


def opaque(path):
    """A picture for an engine that drops alpha: a transparent one (a Remove background result) flattened on white,
    so the colours hidden under its alpha (the removed background) never come back. Opaque ones: the path as is."""
    from PIL import Image

    with Image.open(path) as im:
        if not (im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info):
            return path
        rgba = im.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")


def output_path(job, suffix: str, index: int = 0) -> Path:
    """outputs/YYYY-MM-DD/<job id>[-n].<suffix>"""
    day = config.OUTPUTS / time.strftime("%Y-%m-%d")
    day.mkdir(exist_ok=True)
    return day / f"{job.id}{f'-{index}' if index else ''}.{suffix}"
