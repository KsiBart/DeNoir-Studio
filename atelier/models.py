"""The model catalog and its downloader.

To add a model: append a Model to CATALOG with the engine that runs it (see atelier/engines/__init__.py).
Downloads go to config.HF_CACHE (the Atelier drive) and are tracked per model in `<models>/<id>.installed`.
"""

import fnmatch
import json
import os
import re
import shutil
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath

from huggingface_hub import HfApi, hf_hub_download, scan_cache_dir
from huggingface_hub.errors import GatedRepoError

from . import config


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    kind: str  # "image" | "video" | "faceswap" | "upscale" | "remove_background"
    engine: str  # key in engines.ENGINES
    description: str
    repo: str | None = None  # Hugging Face repo; None for engines that install themselves (FaceFusion)
    size_gb: float = 0
    ignore: tuple[str, ...] = ()  # glob patterns of repo files we never need
    defaults: dict = field(default_factory=dict)  # default generation settings shown in the UI
    license_url: str | None = None
    peak_gb: float = 0  # memory a job takes at its peak, model load included (M5 Ultra, bf16); engines/memory.py waits for it
    gb_per_mp: float = 0  # more memory per output megapixel above the first, on top of peak_gb (memory.need, engines.output_megapixels)
    gb_per_s: float = 0  # video: more memory per second of clip above the default length, on top of peak_gb (memory.need, engines.clip_seconds)
    # low-memory mode (docs/LOW_MEMORY.md, engines/stream.py): (plan, peak_gb, gb_per_mp) best quality first, measured
    # like peak_gb; memory.low_plan picks the first that fits the Mac. () = no low-memory path
    low_plans: tuple = ()
    # first time estimate before this Mac has run the model, per mode ("full" or a low plan): seconds at the defaults on
    # the reference Mac (M5 Ultra, 64 GPU cores, weights in RAM) and GB read from the drive per run. Video: {"best", "fast"}.
    # ((megapixels, seconds), ...): measured at those output sizes, in between on a straight line (estimate)
    seconds: dict = field(default_factory=dict)
    drive_gb: dict = field(default_factory=dict)
    clip_seconds: float = 0  # video: the longest single clip; a longer video is joined clips (long_video.py). 0 = no limit


CATALOG: list[Model] = [
    Model(
        id="qwen-image-2.1",
        name="Qwen-Image 2.1",
        kind="image",
        engine="mlx_image",
        description="Best quality. Photoreal, sharp text, follows long prompts.",
        repo="Qwen/Qwen-Image-2.1",
        size_gb=33.1,
        peak_gb=48,  # up to 1 MP, with mlx_image.CACHE_GB: 2026-12-05 peaks 43.7-46.6 GB (1024², 1360x768, edit, extend)
        gb_per_mp=13,  # VAE decode: 2048² (4.2 MP) peaked at 87.3 GB, 85 of them in use; 1 MP at 42.7 in use
        # low-memory mode, 2026-12-06 (docs/LOW_MEMORY.md): text encoder read layer by layer, tiled decode, and the
        # transformer in 8-bit (13.8 GB at 1 MP, 13.5 at 2048² on Turbo) or read block by block every step (7.1 / 6.7 GB)
        low_plans=(("q8", 14, 0.3), ("stream", 7.5, 0.1)),
        seconds={"full": 34, "q8": 33, "stream": 75},
        drive_gb={"q8": 14, "stream": 586},  # the text encoder once per new prompt; streamed: + 41 passes of 14.2 GB
        defaults={"steps": 40, "guidance": 1.0, "width": 1024, "height": 1024},
        license_url="https://huggingface.co/Qwen/Qwen-Image-2.1",
    ),
    Model(
        id="qwen-image-2.1-turbo",
        name="Qwen-Image 2.1 Turbo",
        kind="image",
        engine="mlx_image",
        description="8 steps instead of 40: fast drafts, slightly less detail.",
        repo="Qwen/Qwen-Image-2.1-Turbo",
        size_gb=32.5,
        peak_gb=48,  # same weights and peaks as the base model (measured on Turbo, 2026-12-05)
        gb_per_mp=13,
        low_plans=(("q8", 14, 0.3), ("stream", 7.5, 0.1)),
        seconds={"full": 9, "q8": 11, "stream": 17},  # the app's own runs, model load included
        drive_gb={"q8": 14, "stream": 140},  # 9 passes of the transformer (text cache + 8 steps)
        defaults={"steps": 8, "guidance": 1.0, "width": 1024, "height": 1024},
        license_url="https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo",
    ),
    Model(
        id="ltx-2.5",
        name="LTX-2.5",
        kind="video",
        engine="ltx_video",
        description="Short realistic video with sound, from text or a start image.",
        repo="Lightricks/LTX-2.5-Diffusers",
        size_gb=62,
        peak_gb=72,
        # low-memory mode, 2026-12-06: text encoder, connectors and transformer read block by block, 5 s at 1280x704:
        # 18.2 GB in the app (MPS capped at 16 GB, next block read ahead), frames identical to the full path
        # mlx-q8 (docs/MLX_VIDEO.md, 2026-12-07; picked first where MLX runs): MLX text encoder, 8-bit transformer read
        # block by block from files prepared on first use, MLX decode. Process peak with no block resident: 6.9 GB at
        # 5 s, +0.58 GB per second (refine stage, image to video); the engine fills the rest of the budget with blocks
        low_plans=(("mlx-q8", 7, 0, 0.6), ("stream", 18, 0)),
        seconds={"full": {"best": 51, "fast": 77}, "stream": {"best": 76, "fast": 85},  # fast: 115 measured without read-ahead
                 "mlx-q8": {"best": 62, "fast": 85}},  # best measured at a 24 GB budget; fast estimated (8 full-size steps)
        drive_gb={"stream": {"best": 470, "fast": 328}, "mlx-q8": {"best": 180, "fast": 135}},  # text 17 + ~38 streamed blocks x 0.39 GB per pass
        ignore=("transformer_full/*", "*distilled-lora*", "prompt_enhancer/*", "README.md", ".gitattributes"),
        defaults={"width": 1280, "height": 704, "frames": 121, "fps": 24},
        # one clip up to 15 s (2026-12-06, docs/LONG_VIDEO.md: 1280x704 Best peaked 85 / 88 / 93 / 101 GB at 10 / 12 / 15 / 20 s,
        # 99.7 GB for 15 s from a start frame; 20 s stalls in its second half); longer videos are joined 15 s clips
        clip_seconds=15,
        gb_per_s=2.8,  # 72 GB at 5 s to the 99.7 GB measured at 15 s, rounded up: a 10 s clip waits for 86 GB, 15 s for 100
        license_url="https://huggingface.co/Lightricks/LTX-2.5-Diffusers",
    ),
    Model(
        id="seedvr2-7b",
        name="SeedVR2 7B",
        kind="upscale",
        engine="mlx_upscale",
        description="Upscale ×2 or ×4 with real added detail.",
        repo="numz/SeedVR2_comfyUI",  # ByteDance's SeedVR2 as safetensors, the files mflux loads (Apache 2.0)
        size_gb=17,
        peak_gb=46,  # up to a 1 MP output; 2026-12-05 footprints: weights and work 24 GB + the MLX cache it may keep
        gb_per_mp=16,  # cache per output MP: less slows it (4.2 MP: 14 s with 67 GB, 27 s with 16); uncapped it took 74-114 GB at any size
        # low-memory mode, 2026-12-06: 8-bit / 4-bit with a 1 GB cache, ×2 to 1 MP: 16.9 / 12.9 GB, 12.3 / 12.4 s (bf16
        # 24.6 GB, 12.0 s); 54.6 / 35.4 dB from bf16, no visible change. Per MP: the engine's GB_PER_MP of working memory.
        # tiled (2026-12-07, 16 GB Macs): 4-bit DiT and VAE on tiles, 8.0 / 8.3 / 9.6 GB at 1 / 4.2 / 16.8 MP out
        low_plans=(("q8", 17, 5), ("q4", 13, 5), ("tiled", 9, 0.1)),
        seconds={"full": 12, "q8": 12, "q4": 12, "tiled": ((1, 12.8), (4.2, 68), (16.8, 248))},  # tiled: (output MP, s) measured
        ignore=("*fp8*", "*3b*", "*sharp*", "README.md", ".gitattributes"),
        license_url="https://huggingface.co/ByteDance-Seed/SeedVR2-7B",
    ),
    Model(
        id="birefnet",
        name="BiRefNet",
        kind="remove_background",
        engine="birefnet",
        description="Remove the background: transparent PNG, hair included.",
        repo="ZhengPeng7/BiRefNet",
        size_gb=0.44,
        peak_gb=10,  # 9.4 GB process footprint at peak, fp32 at 1024² (M5 Ultra)
        ignore=("*.py", "requirements.txt", "README.md", ".gitattributes", ".gitignore"),  # weights only: its code is vendored (engines/birefnet_arch.py)
        license_url="https://huggingface.co/ZhengPeng7/BiRefNet",
    ),
    Model(
        id="facefusion",
        name="FaceFusion 3.9",
        kind="faceswap",
        engine="facefusion",
        description="Face swap in images and video; FaceFusion's content check stays on.",
        size_gb=2,
        peak_gb=4,
        license_url="https://github.com/facefusion/facefusion/blob/master/LICENSE.md",
    ),
]

BY_ID = {m.id: m for m in CATALOG}


def _marker(model: Model):
    return config.MODELS / f"{model.id}.installed"


def installed_revision(model: Model) -> str | None:
    """The Hugging Face commit the installed files came from (markers before 0.2 hold only a date: None)."""
    try:
        return json.loads(_marker(model).read_text()).get("revision")
    except (OSError, ValueError, AttributeError):
        return None


def is_installed(model: Model) -> bool:
    if model.engine == "facefusion":
        from .engines.facefusion import is_installed as ff_installed

        return ff_installed()
    return _marker(model).exists()


# --- downloads -------------------------------------------------------------------------------------------

_progress: dict[str, dict] = {}  # model id -> {"state", "done", "total", "error"}
_lock = threading.Lock()
_stops: dict[str, threading.Event] = {}  # model id -> set to pause or cancel its download
_threads: dict[str, threading.Thread] = {}
_cancel: set[str] = set()  # stopped downloads whose files go (Cancel download), the rest pause


class _Stopped(Exception):
    """Raised inside a download when the user pauses or cancels it."""


def repo_dir(model: Model):
    """The model's folder in the Hugging Face cache (FaceFusion: its engine folder)."""
    if not model.repo:
        return config.ENGINES / "facefusion"
    return config.HF_CACHE / f"models--{model.repo.replace('/', '--')}"


def _bytes_in(folder) -> int:
    total = 0
    for root, _, files in os.walk(folder):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size  # blobs, not the snapshot links to them
            except OSError:
                pass
    return total


def status(model: Model) -> dict:
    with _lock:
        p = dict(_progress.get(model.id, {}))
    if is_installed(model) and p.get("state") not in ("downloading", "paused"):  # an update in progress keeps showing its progress
        p = {"state": "installed"}
    elif not p and model.repo and (done := _bytes_in(repo_dir(model) / "blobs")):  # stopped before the app quit: Resume goes on
        p = {"state": "paused", "done": done, "total": int(model.size_gb * 1e9)}
    from .engines.memory import clip_cap, low_plan  # psutil and config only, no framework

    plan = low_plan(model)
    extra = {"size_gb": round(model.size_gb + made / 1e9, 1)} if (made := prepared_bytes(model)) else {}
    if model.clip_seconds:
        extra["clip_seconds"] = clip_cap(model)  # what long_video.plan joins clips of on this Mac
        extra["single_clip_seconds"] = clip_cap(model, later=False)  # up to this a video is one clip (long_video.is_long)
    return asdict(model) | extra | {"status": p or {"state": "available"}, "update": _updates.get("models", {}).get(model.id),
                                    "low_memory": plan is not None, "estimate_s": estimate(model, plan or "full")}


def prepared(model: Model) -> list:
    """Folders the app wrote for this model on first use, next to the models: the MLX video plan's per-layer files
    (engines/mlx_video/prequant.py: <models>/mlx-video/<part>-<quant>, ~30 GB for LTX-2.5), and unfinished ones."""
    from .engines.mlx_video.prequant import MODEL_PARTS  # no framework imports

    root = config.MODELS / "mlx-video"
    names = {f"{p.name}-{q}" for p in MODEL_PARTS.get(model.id, ()) for q in p.quants}
    names |= {f".{n}.partial" for n in names}
    return sorted(f for f in root.iterdir() if f.name in names) if root.is_dir() else []


def prepared_bytes(model: Model) -> int:
    return sum(_bytes_in(f) for f in prepared(model))


REFERENCE_GPU_CORES = 64  # the Mac Model.seconds were measured on
DRIVE_GBPS = 3  # shortcut: a guess for a small Mac's internal SSD (this Mac: 13 internal, 1 on USB); the first run corrects it


def estimate(model: Model, mode: str, megapixels: float = 1):
    """Seconds a job takes on this Mac before it has run one: the reference time scaled by GPU cores, plus reading the
    streamed weights from the drive in low-memory mode. shortcut: cores ignore chip generations; history replaces it.
    megapixels: the output size, for times measured at several sizes (SeedVR2 tiled)."""
    if mode not in model.seconds:
        return None
    scale = REFERENCE_GPU_CORES / max(1, config.TIER.get("gpu_cores") or REFERENCE_GPU_CORES)
    drive = model.drive_gb.get(mode, 0)
    if isinstance(points := model.seconds[mode], tuple):  # the segment around megapixels, the first or last one outside
        (m0, s0), (m1, s1) = next((a, b) for a, b in zip(points, points[1:]) if megapixels <= b[0] or b == points[-1])
        mp = max(megapixels, points[0][0])  # never below the smallest measured
        return round((s0 + (s1 - s0) * (mp - m0) / (m1 - m0)) * scale + drive / DRIVE_GBPS)
    if isinstance(model.seconds[mode], dict):
        return {k: round(v * scale + (drive.get(k, 0) if isinstance(drive, dict) else drive) / DRIVE_GBPS) for k, v in model.seconds[mode].items()}
    return round(model.seconds[mode] * scale + drive / DRIVE_GBPS)


def _volume(path) -> str:
    """'Macintosh HD', or the external drive's name."""
    parts = path.resolve().parts
    if len(parts) > 2 and parts[1] == "Volumes":
        return parts[2]
    try:
        return next(v.name for v in os.scandir("/Volumes") if os.path.realpath(v.path) == "/")
    except (OSError, StopIteration):
        return "this Mac"


def disk() -> dict:
    """The models drive: free and total bytes, its name, and the GB the installed models take."""
    path = config.MODELS
    while not path.exists():
        path = path.parent
    usage = shutil.disk_usage(path)
    return {"free": usage.free, "total": usage.total, "volume": _volume(path),
            "installed_gb": round(sum(m.size_gb + prepared_bytes(m) / 1e9 for m in CATALOG if is_installed(m)), 2)}


def disk_full_text(free: int, need: int) -> str:
    gb = lambda b: f"{b / 1e9:.0f}" if b >= 100e9 else f"{b / 1e9:.1f}".removesuffix(".0")  # noqa: E731
    return f"The drive is full: {gb(free)} GB free, {gb(need)} GB needed. Free space or move the models folder."


def missing_bytes(model: Model) -> int:
    """Bytes still to download (a paused download has some already)."""
    have = _bytes_in(repo_dir(model) / "blobs") if model.repo else 0
    return max(0, int(model.size_gb * 1e9) - have)


def plan_files(repo: str, ignore: tuple[str, ...]) -> tuple[list[tuple[str, int]], str]:
    """Files to fetch with their sizes, and the commit they belong to. In folders with a sharded-weights index, keep
    only the shards the index uses: some repos ship two shardings of the same weights and we must not download both."""
    info = HfApi().model_info(repo, files_metadata=True)
    files = {s.rfilename: s.size or 0 for s in info.siblings}
    keep = {f: s for f, s in files.items() if not any(fnmatch.fnmatch(f, p) for p in ignore)}
    for idx in [f for f in keep if f.endswith(".safetensors.index.json")]:
        folder = str(PurePosixPath(idx).parent)
        used = set(json.load(open(hf_hub_download(repo, idx, revision=info.sha)))["weight_map"].values())
        for f in list(keep):
            if f.endswith(".safetensors") and str(PurePosixPath(f).parent) == folder and PurePosixPath(f).name not in used:
                del keep[f]
    return sorted(keep.items()), info.sha


def _drop_old_revisions(repo: str, keep: str) -> None:
    """After an update, free the disk space the previous weights used (files shared with the new commit stay)."""
    cache = scan_cache_dir(config.HF_CACHE)
    old = [r.commit_hash for repo_info in cache.repos if repo_info.repo_id == repo for r in repo_info.revisions if r.commit_hash != keep]
    if old:
        cache.delete_revisions(*old).execute()


def _progress_bar(stop: threading.Event):
    """A silent progress bar for hf_hub_download that ends the transfer at once when `stop` is set."""
    from huggingface_hub.utils import tqdm as hf_tqdm

    class Bar(hf_tqdm):
        def __init__(self, *a, **kw):
            super().__init__(*a, **(kw | {"disable": True}))

        def update(self, n=1):
            if stop.is_set():
                raise _Stopped
            return super().update(n)

    return Bar


def _download(model: Model):
    def set_(**kw):
        with _lock:
            _progress[model.id] = _progress.get(model.id, {}) | kw

    halt = _stops.setdefault(model.id, threading.Event())  # the user paused or cancelled
    try:
        if model.engine == "facefusion":
            from .engines.facefusion import install

            set_(state="downloading", done=0, total=1)
            install(lambda frac: set_(done=frac, total=1))
        else:
            files, sha = plan_files(model.repo, model.ignore)
            total = sum(s for _, s in files)
            set_(state="downloading", done=0, total=total)
            done = 0
            for name, size in files:
                for attempt in range(1, RETRIES + 1):
                    if halt.is_set():
                        raise _Stopped
                    watch = threading.Thread(target=_watch_bytes, args=(model.repo, done, set_, stop := threading.Event()), daemon=True)
                    watch.start()
                    try:
                        hf_hub_download(model.repo, name, revision=sha, tqdm_class=_progress_bar(halt))  # whole files stay
                        break
                    except (GatedRepoError, _Stopped):
                        raise
                    except Exception:  # a stalled (10 s without bytes) or dropped connection
                        if attempt == RETRIES:
                            raise
                        set_(stage=f"Connection stalled, retrying ({attempt} of {RETRIES - 1})")
                        time.sleep(RETRY_WAIT)
                    finally:
                        stop.set()
                        watch.join()
                done += size
                set_(done=done, stage="")
            _marker(model).write_text(json.dumps({"installed": time.strftime("%Y-%m-%d %H:%M:%S"), "revision": sha}))
            _drop_old_revisions(model.repo, sha)
            _updates.get("models", {}).pop(model.id, None)
        set_(state="installed")
    except _Stopped:
        if model.id in _cancel:
            _discard(model)
        else:
            set_(state="paused", stage="")
    except GatedRepoError:
        set_(state="gated", error=f"Request access on {model.license_url}, then sign in under Settings → Hugging Face.")
    except Exception as e:  # shown in the Models screen; the user can retry
        full = isinstance(e, OSError) and e.errno == 28  # ENOSPC
        set_(state="error", error=disk_full_text(disk()["free"], missing_bytes(model)) if full else str(e))
    finally:
        halt.clear()
        _cancel.discard(model.id)


RETRIES, RETRY_WAIT = 4, 5  # tries per file; a retry resumes where the last one stopped


def _watch_bytes(repo: str, done: int, set_, stop: threading.Event) -> None:
    """Live progress inside a big file (a 10 GB shard otherwise froze the bar for minutes): the partial file's size."""
    blobs = config.HF_CACHE / f"models--{repo.replace('/', '--')}" / "blobs"
    while not stop.wait(1):
        try:
            set_(done=done + sum(f.stat().st_size for f in blobs.glob("*.incomplete")))
        except OSError:
            pass


def start_download(model: Model) -> None:
    with _lock:
        if _progress.get(model.id, {}).get("state") == "downloading":
            return
        _progress[model.id] = {"state": "downloading", "done": 0, "total": 0}
        _stops.setdefault(model.id, threading.Event()).clear()
    t = _threads[model.id] = threading.Thread(target=_download, args=(model,), daemon=True, name=f"download-{model.id}")
    t.start()


def downloading() -> bool:
    """Whether a model is downloading: the every-second snapshot says so, so every window learns of a download started
    in another window or through the API, not only from its own buttons."""
    with _lock:
        return any(p.get("state") == "downloading" for p in _progress.values())


def stop_download(model: Model, cancel: bool = False) -> None:
    """Pause (keep the files, Resume goes on) or cancel (remove them) a download; waits a moment for it to stop.
    Cancelling a paused download removes its files too."""
    if not model.repo:
        raise ValueError(f"{model.name} installs in one go and can't be paused")
    with _lock:
        state = _progress.get(model.id, {}).get("state")
    if state == "downloading":
        if cancel:
            _cancel.add(model.id)
        _stops.setdefault(model.id, threading.Event()).set()
        if t := _threads.get(model.id):
            t.join(10)
    elif cancel:
        _discard(model)


def _discard(model: Model) -> None:
    """A cancelled download's files go; an update keeps the installed weights."""
    if not is_installed(model):
        shutil.rmtree(repo_dir(model), ignore_errors=True)
    elif have := installed_revision(model):
        try:
            _drop_old_revisions(model.repo, have)
        except Exception:  # nothing of the new revision on disk yet
            pass
    with _lock:
        _progress.pop(model.id, None)


def remove(model: Model) -> int:
    """Delete the model's weights (and the files the app prepared from them) from the Mac -> bytes freed. Not while it downloads."""
    with _lock:
        if _progress.get(model.id, {}).get("state") == "downloading":
            raise RuntimeError(f"{model.name} is downloading; cancel the download first")
    folder = repo_dir(model)
    freed = (_bytes_in(folder) if folder.exists() else 0) + prepared_bytes(model)
    _marker(model).unlink(missing_ok=True)
    for f in [folder, *prepared(model)]:  # the files prepared from these weights are of no use without them
        shutil.rmtree(f, ignore_errors=True)
    with _lock:
        _progress.pop(model.id, None)
    _updates.get("models", {}).pop(model.id, None)
    return freed


def later(model: Model) -> None:
    """Hide a model's update until the next check finds it again."""
    if _updates.get("models", {}).pop(model.id, None) is not None:
        UPDATES_FILE.write_text(json.dumps(_updates, indent=2))


# --- update checks ---------------------------------------------------------------------------------------
# Two kinds of news, checked on launch and every 12 h while `check_model_updates` is on:
#  1. an installed model whose publisher pushed new weights (its repo's commit differs from the installed one);
#  2. a new model from a publisher we follow, newer than the models in CATALOG. Atelier can't run a new
#     architecture before its engine supports it, so these are listed as news, not offered for download.

WATCH = [  # (publisher, search text, full-name pattern of a new base model, family label). LoRAs and helper repos don't match.
    ("Qwen", "Qwen-Image", r"Qwen-Image-\d+(\.\d+)*(-Turbo)?", "Qwen-Image"),
    ("Lightricks", "LTX", r"LTX-\d+(\.\d+)*(-Diffusers)?", "LTX"),
]
UPDATES_FILE = config.APP_DIR / "model-updates.json"
CHECK_EVERY = 12 * 3600
_updates: dict = {}


def _load_updates() -> None:
    try:
        _updates.update(json.loads(UPDATES_FILE.read_text()))
    except (OSError, ValueError):
        pass


def check_updates() -> dict:
    api = HfApi()
    found: dict = {"checked": time.time(), "models": {}, "new": [], "errors": []}
    for model in CATALOG:
        if not model.repo or not is_installed(model):
            continue
        try:
            sha = api.model_info(model.repo).sha
        except Exception as e:
            found["errors"].append(f"{model.name}: {type(e).__name__}")
            continue
        have = installed_revision(model)
        if have is None:  # installed before revisions were recorded: the current commit becomes the baseline
            _marker(model).write_text(json.dumps({"installed": "unknown", "revision": sha}))
        elif have != sha:
            found["models"][model.id] = {"revision": sha[:8], "url": f"https://huggingface.co/{model.repo}/commits/main"}
    known = {m.repo for m in CATALOG if m.repo}
    for author, contains, pattern, family in WATCH:
        try:
            ours = [api.model_info(m.repo).created_at for m in CATALOG if m.repo and m.repo.split("/")[0] == author]
            newest_ours = max(ours) if ours else None
            for m in api.list_models(author=author, search=contains, sort="created_at", limit=20):
                if m.id in known or not re.fullmatch(pattern, m.id.split("/")[1]) or (newest_ours and m.created_at and m.created_at <= newest_ours):
                    continue
                found["new"].append({"repo": m.id, "family": family, "created": m.created_at.isoformat() if m.created_at else None,
                                     "url": f"https://huggingface.co/{m.id}"})
        except Exception as e:
            found["errors"].append(f"{author}: {type(e).__name__}")
    try:  # FaceFusion ships as GitHub releases; Atelier pins a tested version (engines/facefusion.py VERSION)
        from . import updates as app_updates
        from .engines.facefusion import VERSION as ff_version

        req = urllib.request.Request("https://api.github.com/repos/facefusion/facefusion/releases/latest",
                                     headers={"User-Agent": f"{config.BRAND['short_name']}-updater"})
        with urllib.request.urlopen(req, timeout=10) as r:
            tag = json.load(r)["tag_name"]
        if app_updates.newer(tag, ff_version):
            found["new"].append({"repo": "facefusion/facefusion", "family": "FaceFusion", "version": tag,
                                 "url": f"https://github.com/facefusion/facefusion/releases/tag/{tag}"})
    except Exception as e:
        found["errors"].append(f"FaceFusion: {type(e).__name__}")
    _updates.clear()
    _updates.update(found)
    UPDATES_FILE.write_text(json.dumps(found, indent=2))
    return found


def updates() -> dict:
    return dict(_updates)


def start_background_checks() -> None:
    _load_updates()

    def loop():
        while True:
            if config.settings()["check_model_updates"] and time.time() - _updates.get("checked", 0) > CHECK_EVERY:
                try:
                    check_updates()
                except Exception:  # offline: try again next round
                    pass
            time.sleep(600)

    threading.Thread(target=loop, daemon=True, name="model-update-check").start()
