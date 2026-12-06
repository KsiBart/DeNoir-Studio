"""Pre-quantized transformer block files for streaming (blocks.Streamer), written on first use next to the models.

<models folder>/mlx-video/<name>-<quant>/ holds top.safetensors, block00..NN.safetensors and manifest.json. The
manifest records what the files were made from (a hash of the installed transformer files), the format, the
quantization and its bits per block, and each file's size: a folder is reused only when all of that still matches,
so the files are rebuilt when the model updates and never half-written ones are read. Writing goes to a
.partial folder renamed into place at the end; any failure or cancel removes it. A free-disk check runs first.
"""

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

GB = 2**30
FORMAT = 1  # bump when blocks.export or transformer.predicate change what the files hold
QUANTS = ("q8", "q4", "mixed")
# files / bf16 transformer bytes; measured 0.53 / 0.28 / 0.32 on LTX-2.5 (docs/MLX_VIDEO.md), rounded up
SIZE = {"q8": 0.55, "q4": 0.30, "mixed": 0.34}
MARGIN = 2 * GB  # left free on the drive after writing
MANIFEST = "manifest.json"
STAGE = "Preparing the video model for this Mac (once)"


def default_root() -> Path:
    from atelier import config

    return config.MODELS / "mlx-video"


def _sources(snapshot: Path) -> list[Path]:
    t = Path(snapshot) / "transformer"
    return sorted(t.glob("*.safetensors")) + [t / "config.json"]


def source_hash(snapshot: Path) -> str:
    """Identifies the installed transformer without reading 35 GB: per file its name, size and, for a Hugging Face
    cache symlink, the blob it points to (named by the content's sha256); a plain copy uses its modified time."""
    h = hashlib.sha256()
    for f in _sources(snapshot):
        st = f.stat()
        ident = Path(os.readlink(f)).name if f.is_symlink() else str(st.st_mtime_ns)
        h.update(f"{f.name}\0{st.st_size}\0{ident}\n".encode())
    return h.hexdigest()


def bits(quant: str, layers: int) -> dict:
    """Bits per block and for the top level (16 = bf16), read off transformer.predicate (what export applies)."""
    from mlx import nn

    from .transformer import predicate

    probe = nn.Linear(64, 64)
    of = lambda block: (predicate(quant, layers, block)("", probe) or {"bits": 16})["bits"]
    return {"top": of(None), "blocks": [of(i) for i in range(layers)]}


def _want(snapshot: Path, quant: str) -> dict:
    layers = json.loads((Path(snapshot) / "transformer" / "config.json").read_text())["num_layers"]
    return {"format": FORMAT, "source": source_hash(snapshot), "quant": quant, "bits": bits(quant, layers),
            "blocks": layers}


def _manifest(folder: Path) -> dict | None:
    try:
        return json.loads((folder / MANIFEST).read_text())
    except (OSError, ValueError):
        return None


def current(folder: Path, want: dict) -> bool:
    """The folder holds complete files for exactly `want` (same model, format, quantization, every file there and
    of the size it was written with)."""
    m = _manifest(folder)
    if not m or any(m.get(k) != v for k, v in want.items()):
        return False
    names = {"top.safetensors"} | {f"block{i:02d}.safetensors" for i in range(want["blocks"])}
    files = m.get("files", {})
    if set(files) != names:
        return False
    try:
        return all((folder / n).stat().st_size == size for n, size in files.items())
    except OSError:
        return False


def _remove_stale(root: Path, name: str, source: str, keep: Path) -> None:
    """Folders of this model made from other weights (an update) or left unfinished: of no use any more."""
    for f in root.glob(f"{name}-*"):
        if f != keep and f.is_dir() and (_manifest(f) or {}).get("source") != source:
            shutil.rmtree(f, ignore_errors=True)
    for f in root.glob(f".{name}-*.partial"):
        shutil.rmtree(f, ignore_errors=True)  # a crash or power cut during a write


def ensure(snapshot: Path, quant: str = "q8", root: Path | None = None, name: str = "ltx-2.5-transformer",
           progress=None, log=print, export=None) -> Path:
    """The folder of pre-quantized block files for `snapshot`'s transformer at `quant`, written first if missing or
    out of date. progress(fraction, stage) as engines report it; an exception from it (Cancelled) stops the write
    and removes what was written. Raises RuntimeError with a sentence for people when the drive is too full.
    shortcut: one writer at a time (the app runs one video job at a time); a lock file if that ever changes."""
    if quant not in QUANTS:
        raise ValueError(f"unknown quantization {quant!r}, expected one of {QUANTS}")
    if export is None:
        from .blocks import export
    snapshot, root = Path(snapshot), Path(root or default_root())
    dest = root / f"{name}-{quant}"
    want = _want(snapshot, quant)
    if current(dest, want):
        return dest
    root.mkdir(parents=True, exist_ok=True)
    _remove_stale(root, name, want["source"], keep=dest)
    shutil.rmtree(dest, ignore_errors=True)  # out of date or incomplete
    need = int(sum(f.stat().st_size for f in _sources(snapshot)) * SIZE[quant]) + MARGIN
    free = shutil.disk_usage(root).free
    if free < need:
        raise RuntimeError(f"Preparing the video model needs {need / GB:.0f} GB free on the models drive and "
                           f"{free / GB:.0f} GB are free. Free some space, or choose another models folder in Settings.")
    partial = root / f".{dest.name}.partial"
    t0 = time.monotonic()
    try:
        export(snapshot, quant, partial, log=log,
               progress=(lambda done, total: progress(done / max(total, 1), STAGE)) if progress else None)
        files = {f.name: f.stat().st_size for f in partial.glob("*.safetensors")}
        (partial / MANIFEST).write_text(json.dumps(want | {"files": files, "seconds": round(time.monotonic() - t0, 1)},
                                                   indent=1))
        os.rename(partial, dest)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return dest
