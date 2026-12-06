"""Face swap with FaceFusion (https://github.com/facefusion/facefusion, OpenRAIL-AS licence).

FaceFusion is not vendored. Its tagged source is downloaded into <home>/engines/facefusion with its own virtualenv and run
headless as a subprocess, so its dependencies never mix with ours. Its content filter stays on: Atelier
does not patch or bypass it.

Params: source (uploaded face image), target (uploaded image or video), enhance (bool, adds face_enhancer).
"""

import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from .. import config
from . import output_path

VERSION = "3.9.2"
DIR = config.ENGINES / "facefusion"
PYTHON = DIR / ".venv/bin/python"
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
_PERCENT = re.compile(r"(\d{1,3})%\|")
# What a stop says (UX rule R2 "FaceFusion"): never an exit code or a log path. FaceFusion's content check refuses the target
# without a word (workflows/to_image.py, to_video.py return 3); headless-run turns that into exit 1 right after
# "processing step 1 of 1" (core.process_headless). It logs "no source face detected" for a face photo without a face.
CONTENT_CHECK = "FaceFusion's content check stopped this swap"
NO_FACE = "No face found in the face photo"


_STEP = re.compile(r"processing step \d+ of \d+")


def stop_reason(returncode: int, no_face: bool, silent: bool = False) -> str:
    """The job's error for a FaceFusion run that left no output. silent: nothing was said after "processing step"."""
    if no_face:
        return f"{NO_FACE}. Use a photo where the face is clear."
    if returncode in (0, 3) or silent:  # 3: the content check; 0 with nothing written: the same check on a path that does not say so
        return f"{CONTENT_CHECK}. Nothing was saved; another target usually works."
    return "FaceFusion stopped before it finished. Its log has the details."


def lock_reason(e: BaseException) -> str:
    """Why an avatar's face lock was skipped, for "Face not locked · <reason>"."""
    msg = str(e)
    if CONTENT_CHECK in msg:
        return "FaceFusion's content check stopped it"
    if NO_FACE in msg:
        return "no face found"
    if msg.startswith("Not enough memory"):
        return "not enough memory"
    return "FaceFusion stopped before it finished"


def is_installed() -> bool:
    return PYTHON.exists() and (DIR / ".assets/models").is_dir()


def _download_source() -> None:
    """FaceFusion's tagged source from GitHub, as a tarball: no git needed (DMG installs have none)."""
    url = f"https://github.com/facefusion/facefusion/archive/refs/tags/{VERSION}.tar.gz"
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "ff.tar.gz"
        with urllib.request.urlopen(url, timeout=60) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f)
        with tarfile.open(archive) as t:
            t.extractall(Path(tmp) / "src", filter="data")
        (top,) = (Path(tmp) / "src").iterdir()
        shutil.move(str(top), DIR)


def install(progress) -> None:
    uv = config.uv()
    steps = [
        [uv, "venv", "--python", "3.13", str(DIR / ".venv")],
        [uv, "pip", "install", "--python", str(PYTHON), "-r", str(DIR / "requirements.txt")],
        [str(PYTHON), "facefusion.py", "force-download", "--download-scope", "lite"],
    ]
    if not DIR.exists():
        _download_source()
    for i, cmd in enumerate(steps):
        subprocess.run(cmd, cwd=DIR, check=True, capture_output=True)
        progress((i + 1) / len(steps))


class Engine:
    def run(self, job, model, progress):
        if not is_installed():
            raise RuntimeError("FaceFusion is not installed yet. Install it from the Models screen.")
        p = job.params
        if "_target" in p:  # an avatar's face lock (avatars.py; never from a client): absolute paths, written in place
            out = Path(p["_out"])
            swap([Path(x) for x in p["_sources"]], Path(p["_target"]), out, progress, enhance=p.get("enhance", True),
                 log=config.LOGS / f"facefusion-{out.stem}.log", stage=p.get("_stage") or "Locking the face", every_frame=True,
                 position=p.get("_position"))
            return [out]
        source, target = config.UPLOADS / p["source"], config.UPLOADS / p["target"]
        out = output_path(job, "mp4" if target.suffix.lower() in VIDEO_SUFFIXES else target.suffix.lstrip(".").lower())  # FaceFusion 3.9 keeps the target's format
        # every_frame: the largest face in the target gets the new face, as the Face Swap screen says ("1 face · gets the new face")
        swap([source], target, out, progress, enhance=p.get("enhance", True), log=config.LOGS / f"facefusion-{job.id}.log", every_frame=True)
        return [out]

    def unload(self):
        pass


def swap(sources: list[Path], target: Path, out: Path, progress, enhance: bool = True, log: Path | None = None, stage: str = "",
         execution: str | None = None, every_frame: bool = False, position: int | None = None, threads: int | None = None) -> None:
    """Put the face of `sources` (several pictures of one person are averaged) onto `target`, written to `out`.
    progress(fraction, stage); raises when FaceFusion fails or finds nothing to do (no face, content filter).
    If a model fails to load on Core ML, drops broken Core ML cache entries and runs once more with one thread, then on
    the CPU. Why: on a video FaceFusion's 8 frame threads all compile the swapper for Core ML at once into the same cache;
    one reads the others' half-written model, fails, and the exit leaves that entry broken, so every later video failed
    (2026-12-04, every swapper model). One thread compiles it cleanly; after that 8 threads load it from the cache.
    Measured 2026-12-05 on an M5 Ultra, 97 frames at 1280x704, hyperswap_1a: Core ML 4.9 s, first run 19 s, CPU 14.5 s.
    With enhance it always runs on the CPU (faster: 40 s vs 59 s for that video, 3.6 s vs 4.5 s for a photo).
    every_frame: swap the largest face in every frame. FaceFusion's default only swaps faces like the first frame's, and a
    generated face that drifted (an avatar video after she turned away and back) no longer matched and was left as is.
    position: swap only the face at this place in the first frame, largest first, and in a video the faces like it
    (several avatars in one picture: one pass per avatar)."""
    # GFPGAN (face_enhancer) on Core ML is ~0.6 s a frame whatever the threads: 97 frames took 59 s vs 40 s on the CPU
    execution = execution or ("cpu" if enhance else config.settings()["face_swap_execution"])
    is_video = target.suffix.lower() in VIDEO_SUFFIXES
    processors = ["face_swapper"] + (["face_enhancer"] if enhance else [])
    cmd = [
        str(PYTHON), "facefusion.py", "headless-run",
        "--source-paths", *map(str, sources),
        "--target-path", str(target),
        "--output-path", str(out),
        "--processors", *processors,
        "--face-swapper-model", config.settings()["face_swap_model"],
        "--execution-providers", *dict.fromkeys([execution, "cpu"]),
        *(["--execution-thread-count", str(threads)] if threads else []),
        *(["--face-selector-mode", "one"] if every_frame and position is None else []),
        *(["--face-selector-mode", "reference", "--face-selector-order", "large-small", "--reference-face-position", str(position),
           "--reference-frame-number", "0"] if position is not None else []),
        # a video's faces drift from the first frame (LTX-2.5: 0.91 -> 0.25 alike within 4 s); at FaceFusion's default 0.3
        # the drifted frames were left as they were, at 0.6 one person's pass changed the other person too (2026-12-05)
        *(["--reference-face-distance", "0.45"] if position is not None and is_video else []),
        "--output-video-quality", "90",
        "--log-level", "info",
    ]  # fmt: skip
    stage = stage or ("Processing frames" if is_video else "Swapping faces")
    progress(0, stage)
    log = log or config.LOGS / f"facefusion-{out.stem}.log"
    model_failed = no_face = silent = False
    with subprocess.Popen(cmd, cwd=DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc, open(log, "a" if execution == "cpu" or threads else "w") as f:
        try:
            for line in _lines(proc.stdout):
                f.write(line + "\n")
                model_failed = model_failed or ("loading model" in line and line.rstrip().endswith("failed"))
                no_face = no_face or "no source face detected" in line
                if m := _PERCENT.findall(line):
                    progress(int(m[-1]) / 100, stage)
                else:  # a progress bar (a video's content analysis) says nothing; any other line after the step does
                    silent = bool(_STEP.search(line))
        except BaseException:  # cancelled or failed: never leave FaceFusion running
            proc.kill()
            raise
    if proc.returncode != 0 and model_failed and execution != "cpu":
        if threads:  # Core ML failed with one thread too
            return swap(sources, target, out, progress, enhance, log, stage, execution="cpu", every_frame=every_frame, position=position)
        _drop_broken_cache()
        return swap(sources, target, out, progress, enhance, log, stage, execution, every_frame, position=position, threads=1)
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(stop_reason(proc.returncode, no_face, silent))


def _drop_broken_cache() -> None:
    """Remove Core ML cache entries (.caches/<onnxruntime>/<model hash>/<partition>) without a compiled model, left by a
    compile that was cut off: onnxruntime then fails to load that model on every run until the entry is gone."""
    for part in list((DIR / ".caches").glob("*/*/*/")):
        if part.is_dir() and not any(part.glob("compiled_model.mlmodelc")) and not any(part.glob("model/compiled_model.mlmodelc")):
            shutil.rmtree(part.parent, ignore_errors=True)


def _lines(stream):
    """tqdm redraws with \\r, not \\n: split on both so progress arrives while a step runs."""
    buf = ""
    while chunk := stream.read(256):
        buf += chunk
        *done, buf = re.split(r"[\r\n]", buf)
        yield from (d for d in done if d.strip())
    if buf.strip():
        yield buf
