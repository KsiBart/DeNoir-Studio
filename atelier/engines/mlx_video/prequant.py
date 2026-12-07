"""Pre-quantized per-layer files for streaming, written on first use next to the models: the transformer's blocks
(blocks.Streamer) and the text encoder's layers (text.Gemma).

<models folder>/mlx-video/<name>-<quant>/ holds the per-layer files (block00..NN / layer00..NN.safetensors, plus
top.safetensors for the transformer) and manifest.json. The manifest records what the files were made from (a hash
of the installed files of that part), the format, the quantization and its bits per layer, and each file's size: a
folder is reused only when all of that still matches, so the files are rebuilt when the model updates and never
half-written ones are read. Writing goes to a .partial folder renamed into place at the end; any failure or cancel
removes it. A free-disk check runs first.
"""

import hashlib
import importlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

GB = 2**30
FORMAT = 1  # bump when an export or a predicate changes what the files hold
MARGIN = 2 * GB  # left free on the drive after writing
MANIFEST = "manifest.json"
STAGE = "Preparing the video model for this Mac (first time only)"


class NoSpace(RuntimeError):
    """The models drive is too full for the files (a sentence for people)."""


def bits(quant: str, layers: int) -> dict:
    """Bits per block and for the top level (16 = bf16), read off transformer.predicate (what export applies)."""
    from mlx import nn

    from .transformer import predicate

    probe = nn.Linear(64, 64)
    of = lambda block: (predicate(quant, layers, block)("", probe) or {"bits": 16})["bits"]
    return {"top": of(None), "blocks": [of(i) for i in range(layers)]}


@dataclass(frozen=True)
class Part:
    """One model part written as per-layer files: where its weights are, how its files are named, how it quantizes."""
    name: str  # folder <name>-<quant>
    sub: str  # the part's folder in the snapshot
    unit: str  # per-layer file prefix: <unit>00.safetensors
    top: bool  # plus top.safetensors (the weights outside the repeated layers)
    quants: tuple
    size: dict  # files / bf16 source bytes, per quantization (measured, rounded up)
    count: Callable[[dict], int]  # layers, from the part's config.json
    bits: Callable[[str, int], dict]  # manifest "bits" for (quant, layers)
    export: str  # "module:function" here; export(snapshot, quant, out, log=, progress=(done, total))

    def names(self, layers: int) -> set:
        return {f"{self.unit}{i:02d}.safetensors" for i in range(layers)} | ({"top.safetensors"} if self.top else set())


# measured on LTX-2.5 (docs/MLX_VIDEO.md): transformer 0.53 / 0.28 / 0.32, text encoder 10.8 / 5.7 of 22.3 GB
TRANSFORMER = Part("ltx-2.5-transformer", "transformer", "block", True, ("q8", "q4", "mixed"),
                   {"q8": 0.55, "q4": 0.30, "mixed": 0.34}, lambda c: c["num_layers"], bits,
                   "blocks:export")
TEXT = Part("ltx-2.5-text-encoder", "text_encoder", "layer", False, ("q8", "q4"), {"q8": 0.50, "q4": 0.27},
            lambda c: c["text_config"]["num_hidden_layers"],
            lambda quant, layers: {"blocks": [{"q8": 8, "q4": 4}[quant]] * layers},  # text.predicate: every Linear
            "text:export")
MODEL_PARTS = {"ltx-2.5": (TRANSFORMER, TEXT)}  # models.prepared: the folders each catalog model's files are written to


def default_root() -> Path:
    from atelier import config

    return config.MODELS / "mlx-video"


def _sources(snapshot: Path, part: Part = TRANSFORMER) -> list[Path]:
    t = Path(snapshot) / part.sub
    return sorted(t.glob("*.safetensors")) + [t / "config.json"]


def source_hash(snapshot: Path, part: Part = TRANSFORMER) -> str:
    """Identifies the installed part without reading its 20-35 GB: per file its name, size and, for a Hugging Face
    cache symlink, the blob it points to (named by the content's sha256); a plain copy uses its modified time."""
    h = hashlib.sha256()
    for f in _sources(snapshot, part):
        st = f.stat()
        ident = Path(os.readlink(f)).name if f.is_symlink() else str(st.st_mtime_ns)
        h.update(f"{f.name}\0{st.st_size}\0{ident}\n".encode())
    return h.hexdigest()


def _want(snapshot: Path, quant: str, part: Part = TRANSFORMER) -> dict:
    layers = part.count(json.loads((Path(snapshot) / part.sub / "config.json").read_text()))
    return {"format": FORMAT, "source": source_hash(snapshot, part), "quant": quant, "bits": part.bits(quant, layers),
            "blocks": layers}


def _manifest(folder: Path) -> dict | None:
    try:
        return json.loads((folder / MANIFEST).read_text())
    except (OSError, ValueError):
        return None


def current(folder: Path, want: dict, part: Part = TRANSFORMER) -> bool:
    """The folder holds complete files for exactly `want` (same model, format, quantization, every file there and
    of the size it was written with)."""
    m = _manifest(folder)
    if not m or any(m.get(k) != v for k, v in want.items()):
        return False
    names = part.names(want["blocks"])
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


def ensure(snapshot: Path, quant: str = "q8", root: Path | None = None, name: str | None = None,
           progress=None, log=print, export=None, part: Part = TRANSFORMER) -> Path:
    """The folder of pre-quantized per-layer files for `snapshot`'s `part` (TRANSFORMER: blocks.Streamer's folder,
    TEXT: text.Gemma's / text.encode's `folder`) at `quant`, written first if missing or out of date.
    progress(fraction, stage) as engines report it; an exception from it (Cancelled) stops the write and removes what
    was written. Raises RuntimeError with a sentence for people when the drive is too full.
    shortcut: one writer at a time (the app runs one video job at a time); a lock file if that ever changes."""
    if quant not in part.quants:
        raise ValueError(f"unknown quantization {quant!r}, expected one of {part.quants}")
    if export is None:
        module, fn = part.export.split(":")
        export = getattr(importlib.import_module(f".{module}", __package__), fn)
    snapshot, root, name = Path(snapshot), Path(root or default_root()), name or part.name
    dest = root / f"{name}-{quant}"
    want = _want(snapshot, quant, part)
    if current(dest, want, part):
        return dest
    root.mkdir(parents=True, exist_ok=True)
    _remove_stale(root, name, want["source"], keep=dest)
    shutil.rmtree(dest, ignore_errors=True)  # out of date or incomplete
    need = int(sum(f.stat().st_size for f in _sources(snapshot, part)) * part.size[quant]) + MARGIN
    free = shutil.disk_usage(root).free
    if free < need:
        raise NoSpace(f"Preparing the video model needs {need / GB:.0f} GB free on the models drive and "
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
