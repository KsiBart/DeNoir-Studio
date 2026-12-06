"""Where the app keeps things, and the user's settings.

Two folders, both changeable in Settings (applied after a restart):
  models folder  weights (hf/), engines (engines/facefusion) and install markers. Large: put it on a fast drive.
  data folder    outputs/, uploads/, jobs.jsonl, logs/.

Settings themselves always live on the internal disk, in APP_DIR/settings.json, so they survive a folder change
or an unplugged drive. Folder resolution, first match wins:
  1. $ATELIER_HOME (both folders under it: <home>/models and <home>)  — for tests and dev
  2. the folders saved in settings
  3. /Volumes/AI/<name> when a drive named AI is mounted
  4. ~/Library/Application Support/<name>

<name> is the brand name (ui/brand/brand.json), the only place the name lives. Folders under a previous name
(brand.json previous_names) are moved to the current one once, when the app starts (move_previous_folders).
"""

import json
import os
import shutil
import sys
import tomllib
from pathlib import Path


def auto_folder(name: str) -> Path:
    """Where a folder named `name` goes when the user did not choose one."""
    return Path("/Volumes/AI") / name if Path("/Volumes/AI").is_dir() else Path.home() / "Library/Application Support" / name


try:
    APP_PKG = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())["project"]["name"]  # the distribution name, e.g. "atelier"
except (OSError, KeyError, tomllib.TOMLDecodeError):
    APP_PKG = "atelier"
BRAND = json.loads((Path(__file__).parent / "ui/brand/brand.json").read_text())
DISPLAY_NAME = BRAND["name"]
# Features the App Store restricts (face swap, face lock, no content filter): one shared switch each (see its _about)
FEATURES = {k: v for k, v in json.loads((Path(__file__).parent / "ui/brand/features.json").read_text()).items() if not k.startswith("_")}


def move_previous_folders(home: Path = Path.home(), volume: Path = Path("/Volumes/AI")) -> list[str]:
    """Move each folder still under a previous brand name (Application Support and the AI drive) to the current name,
    and leave a link at the old path, so anything that still uses it keeps working: another copy of the app, an
    agent's MCP server, the absolute paths inside a DMG install's .venv. Skips a pair when the new folder exists.
    shortcut: the links stay for good; drop them in a later release once no old copy can be running."""
    moved = []
    for parent in (home / "Library/Application Support", volume):
        for old_name in BRAND.get("previous_names", []):
            old, new = parent / old_name, parent / DISPLAY_NAME
            if old.is_dir() and not old.is_symlink() and new.is_dir() and not any(f.is_file() for f in new.rglob("*")):
                shutil.rmtree(new)  # only empty folders: made by anything that imported this module before the move
            if old.is_dir() and not old.is_symlink() and not new.exists():
                old.rename(new)
                old.symlink_to(new)
                moved.append(f"{old} -> {new}")
    settings_file = home / "Library/Application Support" / DISPLAY_NAME / "settings.json"
    if moved and settings_file.exists():  # folders chosen in Settings that sat inside a moved folder
        s = json.loads(settings_file.read_text())
        for key in ("models_dir", "data_dir"):
            for parent in (home / "Library/Application Support", volume):
                for old_name in BRAND.get("previous_names", []):
                    old = str(parent / old_name)
                    if s.get(key) and (s[key] == old or s[key].startswith(old + "/")):
                        s[key] = str(parent / DISPLAY_NAME) + s[key][len(old):]
        settings_file.write_text(json.dumps(s, indent=2))
    return moved


def other_copies() -> list:
    """Other running copies of the app (`-m atelier.app` processes), as psutil processes."""
    import psutil
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if p.info["pid"] != os.getpid() and "atelier.app" in (p.info["cmdline"] or []):
                out.append(p)
        except psutil.Error:
            continue
    return out


def _only_copy_starting() -> bool:
    """This process is the app (not a test, a script or an agent's MCP server) and no other copy of it runs."""
    if os.environ.get("ATELIER_HOME") or "atelier.app" not in getattr(sys, "orig_argv", []):
        return False
    return not other_copies()


MOVED = move_previous_folders() if _only_copy_starting() else []
APP_DIR = Path(os.environ["ATELIER_HOME"]).expanduser() if os.environ.get("ATELIER_HOME") else Path.home() / "Library/Application Support" / DISPLAY_NAME
SETTINGS_FILE = APP_DIR / "settings.json"
APP_DIR.mkdir(parents=True, exist_ok=True)  # app.py writes server.json here at start, before any setting is saved

DEFAULT_SETTINGS = {
    # storage (restart)
    "models_dir": "",  # "" = automatic, see above
    "data_dir": "",
    # performance
    "keep_models_loaded": True,  # keep weights in memory between jobs; off frees memory when switching engines
    "image_precision": "bf16",  # bf16 | 8 | 4 : MLX quantization of the image transformer, smaller = less memory
    "video_cpu_offload": False,  # move idle video sub-models to CPU memory; for Macs under 128 GB
    "low_memory": "auto",  # auto | on | off: read weights from the drive while a job runs (engines/memory.low_memory)
    "face_swap_execution": "coreml",  # coreml (Neural Engine + GPU) | cpu
    "face_swap_model": "hyperswap_1a_256",
    "parallel_jobs": 1,  # how many jobs may run at once (never two on the same engine); 1 = a strict queue
    # app
    "theme": "system",  # system | dark | light
    "start_view": "image",
    "port": 0,  # 0 = the first free port from 7860 (restart)
    # network: off = this Mac only. On = also reachable on the Wi-Fi (the iOS app); restart
    "share_on_network": False,
    "access_key": "",  # "" = none. Other devices must send it (Authorization: Bearer <key> or ?key=); this Mac never
    # updates
    "check_updates": True,  # look for a new release on GitHub at launch and every 6 h (no download until asked)
    "check_model_updates": True,  # look for new weights of installed models and new releases from model publishers
    # prompt helper (prompt_helper.py): an OpenAI-compatible chat server rewrites prompts; off = no Improve prompt button
    "prompt_helper": False,
    "prompt_helper_url": "http://127.0.0.1:47831/v1",  # this Mac (Strata); any other host is sent the prompt text
    "prompt_helper_model": "",  # "" = the first model the server has loaded
    "prompt_helper_timeout": 60,  # seconds to wait for an answer
}

CHOICES = {
    "image_precision": ["bf16", "8", "4"],
    "low_memory": ["auto", "on", "off"],
    "face_swap_execution": ["coreml", "cpu"],
    "face_swap_model": [
        "hyperswap_1a_256", "hyperswap_1b_256", "hyperswap_1c_256", "inswapper_128", "inswapper_128_fp16",
        "simswap_unofficial_512", "simswap_256", "ghost_3_256", "uniface_256", "blendswap_256",
    ],  # fmt: skip
    "theme": ["system", "dark", "light"],
    "start_view": ["image", "video", *(["faceswap"] if FEATURES.get("face_swap", True) else []), "gallery", "monitor"],
}
RESTART_KEYS = {"models_dir", "data_dir", "port", "share_on_network"}


# --- hardware tier: the defaults are the best quality this Mac can hold -------------------------------------
# Unified memory decides what fits. Measured peaks: Qwen-Image 2.1 bf16 ~46 GB, LTX-2.5 bf16 ~90 GB.
TIERS = [  # (name, min GB of unified memory, recommended settings)
    ("Ultra", 192, {"image_precision": "bf16", "keep_models_loaded": True, "video_cpu_offload": False}),
    ("Pro", 96, {"image_precision": "bf16", "keep_models_loaded": False, "video_cpu_offload": False}),
    ("Plus", 48, {"image_precision": "8", "keep_models_loaded": False, "video_cpu_offload": True}),
    ("Base", 0, {"image_precision": "4", "keep_models_loaded": False, "video_cpu_offload": True}),
]


def _sysctl(name: str) -> str:
    import subprocess

    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _gpu_cores() -> int:
    import re
    import subprocess

    try:
        out = subprocess.run(["ioreg", "-rc", "AGXAccelerator", "-d1"], capture_output=True, text=True, timeout=2).stdout
        return int(m.group(1)) if (m := re.search(r'"gpu-core-count" = (\d+)', out)) else 0
    except (OSError, subprocess.TimeoutExpired):
        return 0


def _detect_tier() -> dict:
    ram_gb = round(int(_sysctl("hw.memsize") or 0) / 2**30)
    name, _, recommended = next(t for t in TIERS if ram_gb >= t[1])
    return {"name": name, "chip": _sysctl("machdep.cpu.brand_string") or "Unknown chip", "ram_gb": ram_gb, "recommended": recommended,
            "gpu_cores": _gpu_cores()}  # scales the first time estimates (models.estimate)


TIER = _detect_tier()

# Peak memory of each engine during a job, measured on an M5 Ultra (docs/STATUS.md). Used to suggest parallel_jobs.
ENGINE_PEAK_GB = {"video": 72, "image": 46, "face swap": 4}


def parallel_estimate() -> dict:
    """How many jobs this Mac can safely run at once: the largest k whose k heaviest engines fit together in the
    memory left after the macOS reserve (10 %, at least 16 GB). Jobs still share one GPU, so each runs slower."""
    usable = TIER["ram_gb"] - max(16, TIER["ram_gb"] * 0.10)
    peaks = sorted(ENGINE_PEAK_GB.values(), reverse=True)
    fits = [k for k in range(1, len(peaks) + 1) if sum(peaks[:k]) <= usable]
    return {"max": max(fits, default=1), "usable_gb": round(usable), "cpu_cores": os.cpu_count(), "peaks_gb": ENGINE_PEAK_GB}


def _stored() -> dict:
    """Only the values the user chose. Everything else follows DEFAULT_SETTINGS and the tier."""
    try:
        return {k: v for k, v in json.loads(SETTINGS_FILE.read_text()).items() if k in DEFAULT_SETTINGS}
    except (OSError, ValueError):
        return {}


def settings() -> dict:
    return DEFAULT_SETTINGS | TIER["recommended"] | _stored()


def overridden() -> list[str]:
    """Keys the user set by hand, which differ from what the app would pick."""
    auto = DEFAULT_SETTINGS | TIER["recommended"]
    return [k for k, v in _stored().items() if v != auto[k]]


def _whole(key: str, value) -> int:
    """7904, 7904.0 or "7904"; never a truncated 7904.5 or Python's own int() error text."""
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int):
        raise ValueError(f"{key}: a whole number")
    return value


def save_settings(values: dict) -> dict:
    """Validate and store the user's choices. A value of None returns a key to automatic.
    Raises ValueError with a message the UI can show."""
    clean, reset = {}, set()
    for key, value in values.items():
        if key not in DEFAULT_SETTINGS:
            continue
        if value is None:
            reset.add(key)
            continue
        default = DEFAULT_SETTINGS[key]
        if isinstance(value, (list, dict)) or (not isinstance(default, bool) and isinstance(value, bool)) or value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{key}: not a value this setting takes")  # a list, an object, true for a number or a path, NaN or infinity
        if key.endswith("_dir") and value and not isinstance(value, str):
            raise ValueError(f"{key}: a folder path")
        if key in CHOICES and value not in CHOICES[key]:
            raise ValueError(f"{key}: must be one of {', '.join(CHOICES[key])}")
        if isinstance(default, bool):
            if not isinstance(value, bool):  # bool("false") is True
                raise ValueError(f"{key}: true or false")
        elif key == "port":
            value = _whole(key, value)
            if value and not 1024 <= value <= 65535:
                raise ValueError("Use a port from 1024 to 65535, or tick Automatic.")
        elif key == "parallel_jobs":
            value = _whole(key, value)
            if not 1 <= value <= 3:
                raise ValueError("parallel jobs: 1 to 3 (one per engine)")
        elif key == "prompt_helper_url":
            from .prompt_helper import check_address

            value = check_address(value)
        elif key == "prompt_helper_model":
            value = str(value).strip()
            if len(value) > 200:
                raise ValueError("prompt helper model: up to 200 characters")
        elif key == "prompt_helper_timeout":
            value = _whole(key, value)
            if not 1 <= value <= 600:
                raise ValueError("prompt helper wait: 1 to 600 seconds")
        elif key == "access_key":
            value = str(value).strip()
            if len(value) > 128 or not value.isprintable() or " " in value:
                raise ValueError("The access key can have up to 128 characters and no spaces.")
        elif key.endswith("_dir") and value:
            path = Path(value).expanduser()
            if not path.is_absolute():
                raise ValueError("Use a full path, starting with / (for example /Volumes/Drive/Folder).")
            try:
                path.mkdir(parents=True, exist_ok=True)  # raises if the drive is read-only or missing
            except OSError as e:  # shown as is in Settings: plain words, no "[Errno 13]"
                raise ValueError(f"Can't create a folder at {path}: {(e.strerror or 'not allowed').lower()}.") from e
            if not os.access(path, os.W_OK):
                raise ValueError(f"Can't save to {path}: the folder is read-only.")
            value = str(path)
        clean[key] = value
    auto = DEFAULT_SETTINGS | TIER["recommended"]
    stored = {k: v for k, v in (_stored() | clean).items() if k not in reset and v != auto[k]}  # automatic values are not stored
    APP_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(stored, indent=2))
    return settings()


def _resolve() -> tuple[Path, Path]:
    if env := os.environ.get("ATELIER_HOME"):
        home = Path(env).expanduser()
        return home / "models", home
    s = settings()
    return (
        Path(s["models_dir"]) if s["models_dir"] else auto_folder(DISPLAY_NAME) / "models",
        Path(s["data_dir"]) if s["data_dir"] else auto_folder(DISPLAY_NAME),
    )


MODELS, HOME = _resolve()  # HOME is the data folder
STORAGE_WARNING = ""
try:
    for _d in (MODELS / "hf", MODELS / "engines", HOME / "outputs", HOME / "uploads", HOME / "logs"):
        _d.mkdir(parents=True, exist_ok=True)
except OSError as e:  # e.g. the external drive is unplugged: start anyway on the internal disk and say so in the UI
    STORAGE_WARNING = f"Could not use {_d} ({e.strerror}). Using {APP_DIR} until the folder is back."
    MODELS, HOME = APP_DIR / "models", APP_DIR
    for _d in (MODELS / "hf", MODELS / "engines", HOME / "outputs", HOME / "uploads", HOME / "logs"):
        _d.mkdir(parents=True, exist_ok=True)

HF_CACHE = MODELS / "hf"
ENGINES = MODELS / "engines"
OUTPUTS = HOME / "outputs"
UPLOADS = HOME / "uploads"
LOGS = HOME / "logs"
JOBS_FILE = HOME / "jobs.jsonl"

# Every Hugging Face download (mflux, diffusers, our own) lands in the models folder. Set before those libraries import.
os.environ["HF_HUB_CACHE"] = str(HF_CACHE)
# Plain HTTP, not Xet: a Xet transfer hung for good with no error (BiRefNet, 2026-12-04), while HTTP times out after
# 10 s without bytes, so models._download can resume and retry
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def paths() -> dict:
    return {"models": str(MODELS), "data": str(HOME), "settings": str(SETTINGS_FILE), "logs": str(LOGS), "warning": STORAGE_WARNING}


def uv() -> str:
    """Path of uv. Apps started from Finder get a minimal PATH: look where uv usually lives, and next to a DMG install
    (its setup app copies the bundled uv to <Application Support>/<name>/uv)."""
    import shutil
    for p in (shutil.which("uv"), str(APP_DIR / "uv"), "/opt/homebrew/bin/uv", str(Path.home() / ".local/bin/uv"),
              "/usr/local/bin/uv"):
        if p and Path(p).exists():
            return p
    raise RuntimeError("uv not found. Install it from https://docs.astral.sh/uv/ and try again.")
