"""Long video (owner, 2026-12-06): a video longer than the model's longest single clip (Model.clip_seconds) is ONE job
of joined clips. Each clip after the first starts from the previous clip's last frame (as Video's Continue clip), with
the same prompt, seed and shape, and drops that first frame when joined. The clips are joined into one MP4; the sound
is joined with a one-frame crossfade, so a join never clicks.

params.frames is the whole length (frames - 1 = seconds × fps); the job records params.segments (how many clips).
Stop, or a clip that fails, keeps the clips already finished as the result, with params.long_note saying so
("Stopped · 30 s kept (2 of 4 clips)"), params.kept_clips (2) and params.duration (the kept length).
Memory: each clip is an ordinary engine run, so the queue checks memory per clip (memory.need), never for the length.
"""

import math
import random
import uuid
from pathlib import Path

from . import config, engines

LONGEST_SECONDS = 90  # the longest video the app makes


def longest_clip(fps: float, seconds: float) -> int:
    """Frames of the longest single clip at `fps` (8n + 1, LTX's grid)."""
    return int(seconds * fps) // 8 * 8 + 1


def plan(frames: int, fps: float, clip_seconds: float) -> list[int]:
    """Frames of each clip (8n + 1): one clip when it fits, else the fewest equal clips. Clip n > 0 adds its
    frames - 1, so the joined video has sum(f - 1) + 1 frames, the asked length rounded to 8 frames per clip."""
    longest = longest_clip(fps, clip_seconds)
    if frames <= longest:
        return [frames]
    n = math.ceil((frames - 1) / (longest - 1))
    return [max(8, round((frames - 1) / n / 8) * 8) + 1] * n


def is_long(model, params: dict) -> bool:
    return bool(model.clip_seconds) and len(plan(int(params.get("frames") or 0), float(params.get("fps") or 24), model.clip_seconds)) > 1


def run(job, model, params: dict, clip, progress) -> list[Path]:
    """Make the clips with `clip(params, progress) -> [paths]` (one engine run each) and join them. Notes go on
    job.params; `params` is what the engine reads (the job's own, or an avatar job's copy)."""
    from .jobs import Cancelled, friendly_error  # jobs imports this module

    fps = float(params.get("fps") or model.defaults.get("fps", 24))
    lengths = plan(int(params["frames"]), fps, model.clip_seconds)
    n = len(lengths)
    seed = int(params["seed"]) if params.get("seed") not in (None, "", -1) else random.randrange(2**31)
    job.params["seed"] = params["seed"] = seed  # every clip the same: the scene keeps its look
    job.params["segments"] = n
    image, parts, note = params.get("image"), [], None
    try:
        for i, frames in enumerate(lengths):
            def prog(f, stage="", i=i):
                progress((i + f) / n * 0.97, f"Clip {i + 1} of {n}{' · ' + stage if stage else ''}")
            p = {k: v for k, v in params.items() if k != "shape"} | {"frames": frames, "seed": seed, "last_frame": True}
            if image:
                p["image"] = image
            prog(0)
            files = [Path(f) for f in clip(p, prog)]
            if p.get("low_memory"):  # the engine marks its own params; the gallery and the estimate read the job's
                job.params["low_memory"] = True
            mp4 = next(f for f in files if f.suffix == ".mp4")
            part = mp4.with_name(f".{job.id}.part{i}.mp4")
            mp4.replace(part)
            parts.append(part)
            image = f"{uuid.uuid4().hex[:12]}.png"  # the next clip's start: an ordinary upload, as Continue clip makes
            if last := next((f for f in files if f.suffix == ".png"), None):
                last.replace(config.UPLOADS / image)  # the engine's own frame, never through the video codec
            else:
                from . import posters

                posters.frame(part).save(config.UPLOADS / image)
    except Cancelled:
        if not parts:
            raise
        note = f"Stopped · {kept(lengths, len(parts), fps)}"
    except Exception as e:  # noqa: BLE001 - a failed clip keeps the finished ones
        if not parts:
            raise
        from .crashlog import log

        log.warning("job %s: clip %d of %d failed", job.id, len(parts) + 1, n, exc_info=True)
        note = f"Clip {len(parts) + 1} of {n} didn't finish ({friendly_error(e)}) · {kept(lengths, len(parts), fps)}"
    out = engines.output_path(job, "mp4")
    try:
        if not note:
            progress(0.98, "Joining clips")
        join(parts, out, fps)
    finally:
        for part in parts:
            part.unlink(missing_ok=True)
    job.params["duration"] = (sum(f - 1 for f in lengths[:len(parts)]) + 1) / fps  # the kept length, the same on tile, player and note
    if note:
        job.params["long_note"] = note
        job.params["kept_clips"] = len(parts)  # stopped or failed in clip kept_clips + 1 of segments
    return [out]


def seconds(lengths: list[int], fps: float) -> str:
    """The joined length in the R2 style: "30 s", "1 min", "1 min 30 s"."""
    s = round((sum(f - 1 for f in lengths) + 1) / fps)
    return f"{s} s" if s < 60 else f"{s // 60} min" + (f" {s % 60} s" if s % 60 else "")


def kept(lengths: list[int], done: int, fps: float) -> str:
    """ "30 s kept (2 of 4 clips)": what a stopped or failed long video keeps (r4 #5)."""
    return f"{seconds(lengths[:done], fps)} kept ({done} of {len(lengths)} {'clip' if len(lengths) == 1 else 'clips'})"


def join(parts: list[Path], out: Path, fps: float) -> None:
    """One MP4 from clips that each start on the previous clip's last frame: that first frame is dropped. Each clip's
    sound starts where its first frame is shown and crossfades (equal power) into the sound before it, so the sound
    stays in step with the picture and a join never clicks or drops out."""
    import av
    import numpy as np
    from fractions import Fraction

    rate = Fraction(fps).limit_denominator(1001)
    with av.open(str(parts[0])) as first:  # every stream exists before the first packet is written
        v, a = first.streams.video[0], first.streams.audio
        width, height, sr = v.codec_context.width, v.codec_context.height, a[0].rate if a else None
    pcms, starts, written = [], [], 0
    with av.open(str(out), "w") as dst:
        vs = dst.add_stream("libx264", rate=rate)
        vs.width, vs.height, vs.pix_fmt = width, height, "yuv420p"
        vs.options = {"crf": "18"}  # encoded once more: keep the clips' detail
        if sr:
            aus = dst.add_stream("aac", rate=sr)
            aus.layout, aus.codec_context.time_base = "stereo", Fraction(1, sr)
        for i, part in enumerate(parts):
            starts.append(round(max(0, written - 1) * sr / float(rate)) if sr else 0)  # clip i's frame 0 is the frame shown last
            with av.open(str(part)) as src:
                for k, frame in enumerate(src.decode(video=0)):
                    if i and k == 0:
                        continue
                    frame = frame.reformat(format="yuv420p")
                    frame.pts, frame.time_base = written, 1 / rate
                    for packet in vs.encode(frame):
                        dst.mux(packet)
                    written += 1
            if sr:
                with av.open(str(part)) as src:  # a second pass: the picture's pass skipped the sound's packets
                    rs = av.AudioResampler(format="fltp", layout="stereo", rate=sr)
                    blocks = [r.to_ndarray() for f in src.decode(audio=0) for r in rs.resample(f)] + [r.to_ndarray() for r in rs.resample(None)]
                    pcms.append(np.concatenate(blocks, axis=1).astype(np.float32) if blocks else np.zeros((2, 0), np.float32))
        for packet in vs.encode():
            dst.mux(packet)
        if sr:
            sound = mix(pcms, starts, round(written * sr / float(rate)), sr, fps)
            frame = av.AudioFrame.from_ndarray((np.clip(sound, -1, 1) * 32767).astype(np.int16).T.reshape(1, -1).copy(), format="s16", layout="stereo")
            frame.sample_rate, frame.pts, frame.time_base = sr, 0, Fraction(1, sr)
            for f in av.AudioResampler(format="fltp", layout="stereo", rate=sr).resample(frame):
                for packet in aus.encode(f):
                    dst.mux(packet)
            for packet in aus.encode():
                dst.mux(packet)


def mix(pcms: list, starts: list[int], total: int, sr: int, fps: float):
    """The clips' sound [2, samples] laid end to end, each from its start sample: a clip that overlaps the one before
    crossfades over up to one frame; one that would leave a gap starts 10 ms before the earlier one ends instead
    (shortcut: up to ~20 ms ahead of its picture, unnoticeable, and it never adds up over the clips)."""
    import numpy as np

    sound = np.zeros((2, 0), np.float32)
    frame, least = max(1, round(sr / fps)), max(1, round(sr / 100))
    for pcm, at in zip(pcms, starts):
        end = sound.shape[1]
        at = max(0, min(at, end - least)) if end else 0
        w = min(end - at, frame, pcm.shape[1])
        if w > 0:
            t = np.linspace(0, np.pi / 2, w, dtype=np.float32)
            sound = np.concatenate([sound[:, :at], sound[:, at:at + w] * np.cos(t) + pcm[:, :w] * np.sin(t), pcm[:, w:]], axis=1)
        else:
            sound = np.concatenate([sound[:, :at], pcm], axis=1)
    return np.pad(sound[:, :total], ((0, 0), (0, max(0, total - sound.shape[1]))))
