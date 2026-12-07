"""Long video (owner, 2026-12-06): a video longer than the model's longest single clip (Model.clip_seconds) is ONE job
of joined clips that should read as one continuous shot (docs/LONG_VIDEO.md). Each clip after the first opens on the
previous clip's last second (engines.overlap frames, and its sound) and also sees the video's first picture (the
start image, else clip 1's first frame: params.anchor), with the same seed and shape and a built-in continuation
prompt beside the user's (clip_prompt; the user's prompt is never changed). The join drops that repeated
second, matches the sound's level and crossfades it, so a join never clicks, and eases later clips' colour and
loudness back towards clip 1's (grade, level).

params.frames is the whole length (frames - 1 = seconds × fps); the job records params.segments (how many clips).
Stop, or a clip that fails, keeps the clips already finished as the result, with params.long_note saying so
("Stopped · 30 s kept (2 of 4 clips)"), params.kept_clips (2) and params.duration (the kept length).
Memory: each clip is an ordinary engine run, so the queue checks memory per clip (memory.need), never for the length.
"""

import math
import random
import re
import uuid
from pathlib import Path

from . import config, engines
from .engines.memory import clip_cap  # the longest clip on this Mac: Model.clip_seconds, shorter where memory is small

LONGEST_SECONDS = 90  # the longest video the app makes

# The hidden prompt around the user's (owner, 2026-12-06: the clips must not be told apart). Every clip gets a sound
# sentence, so clip 1 and the rest agree on what is heard; clips 2..n also get CONTINUE before and SOUND_ON after.
CONTINUE = ("Continuation of the same single shot, seamless with the previous moment. The same people with the same faces, "
            "hair and clothes as at the start; the same place, lighting, colours and time of day. Motion and camera "
            "continue smoothly from the first frame.")
SOUND_ON = "The sound continues exactly as before: the same ambience, music and voices at the same level; no new music, no new speakers."
MUSIC = re.compile(r"\b(music\w*|songs?|sing\w*|melod\w*|band|guitar\w*|piano|violin|drums?|beats?|soundtrack|orchestra\w*|choir|dj|concert|jazz|hum\w*)\b", re.I)
SPEECH = re.compile(r"\b(say|says|said|saying|speak\w*|spoke|talk\w*|speech|dialogue|voices?|narrat\w*|whisper\w*|shout\w*|asks?|asking|asked|repl(y|ies|ied)|conversation|interview\w*|tell|tells|telling|told)\b|\"[^\"]+\"", re.I)


def sound(prompt: str) -> str:
    """What every clip should sound like: kept as the prompt says when it names music or speech, else ambience only."""
    music, speech = MUSIC.search(prompt), SPEECH.search(prompt)
    if music and speech:
        return ""
    if music:
        return "The music plays throughout; no speech."
    if speech:
        return "No music."
    return "Natural ambient sound only: no music, no speech."


def clip_prompt(prompt, i: int) -> str:
    """The prompt clip i (from 0) of a long video is made with: the user's prompt (with its chips), the sound sentence,
    and for every clip after the first the continuation sentences around them."""
    text = engines.video_prompt(prompt)
    text += "" if text.endswith((".", "!", "?", '"')) else "."
    return " ".join(t for t in (CONTINUE if i else "", text, sound(text), SOUND_ON if i else "") if t)


def longest_clip(fps: float, seconds: float) -> int:
    """Frames of the longest single clip at `fps` (8n + 1, LTX's grid)."""
    return int(seconds * fps) // 8 * 8 + 1


def plan(frames: int, fps: float, clip_seconds: float) -> list[int]:
    """Frames of each clip (8n + 1): one clip when it fits, else the fewest clips. Each clip after the first repeats
    the last `engines.overlap` frames of the one before, so the video has sum(f) - (n - 1) × overlap frames: equal
    clips, the last ones 8 frames longer to make up the asked length (to within 4 frames)."""
    longest, lap = longest_clip(fps, clip_seconds), engines.overlap(fps)
    if frames <= longest:
        return [frames]
    n = math.ceil((frames - lap) / (longest - lap))
    k = int((frames - n + (n - 1) * lap) / 8 + 0.5)  # 8-frame steps over all clips (rounds as the Video screen does)
    return [min(longest, (k // n + (i >= n - k % n)) * 8 + 1) for i in range(n)]


def is_long(model, params: dict) -> bool:
    # unconditioned: a single clip carries no tail, so on 16 GB 6-11 s stays one clip (run() then joins clip_cap clips)
    return bool(model.clip_seconds) and len(plan(int(params.get("frames") or 0), float(params.get("fps") or 24), clip_cap(model, later=False))) > 1


def run(job, model, params: dict, clip, progress) -> list[Path]:
    """Make the clips with `clip(params, progress) -> [paths]` (one engine run each) and join them. Notes go on
    job.params; `params` is what the engine reads (the job's own, or an avatar job's copy)."""
    from .jobs import Cancelled, friendly_error  # jobs imports this module

    fps = float(params.get("fps") or model.defaults.get("fps", 24))
    lengths = plan(int(params["frames"]), fps, clip_cap(model))
    n = len(lengths)
    seed = int(params["seed"]) if params.get("seed") not in (None, "", -1) else random.randrange(2**31)
    job.params["seed"] = params["seed"] = seed  # every clip the same: the scene keeps its look
    job.params["segments"] = n
    tail, anchor, parts, note = None, params.get("image"), [], None
    made = None  # the anchor this job made (text to video): deleted at the end
    try:
        for i, frames in enumerate(lengths):
            def prog(f, stage="", i=i):
                progress((i + f) / n * 0.97, f"Clip {i + 1} of {n}{' · ' + stage if stage else ''}")
            p = {k: v for k, v in params.items() if k not in ("shape", "tail")} | {
                "frames": frames, "seed": seed, "last_frame": True, "prompt": clip_prompt(params.get("prompt"), i)}
            if tail:  # opens on the previous clip's last second instead of the start image, and sees the first picture
                p.pop("image", None)
                p["tail"], p["anchor"] = tail.name, anchor
            prog(0)
            files = [Path(f) for f in clip(p, prog)]
            if p.get("low_memory"):  # the engine marks its own params; the gallery and the estimate read the job's
                job.params["low_memory"] = True
            mp4 = next(f for f in files if f.suffix == ".mp4")
            part = mp4.with_name(f".{job.id}.part{i}.mp4")
            mp4.replace(part)
            parts.append(part)
            if not anchor:  # text to video: clip 1's first frame is who and where
                from . import posters

                made = anchor = f".{uuid.uuid4().hex[:12]}.png"
                posters.frame(part, 0).save(config.UPLOADS / anchor)
            if tail:
                tail.unlink(missing_ok=True)
            tail = config.UPLOADS / f".{uuid.uuid4().hex[:12]}.npz"  # the engine's own frames and sound, never through a codec
            next(f for f in files if f.suffix == ".npz").replace(tail)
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
    finally:
        for f in (tail, made and config.UPLOADS / made):
            if f:
                f.unlink(missing_ok=True)
    out = engines.output_path(job, "mp4")
    try:
        if not note:
            progress(0.98, "Joining clips")
        join(parts, out, fps, engines.overlap(fps))
    finally:
        for part in parts:
            part.unlink(missing_ok=True)
    job.params["duration"] = joined(lengths[:len(parts)], fps) / fps  # the kept length (the real joined frames), the same on tile, player and note
    if note:
        job.params["long_note"] = note
        job.params["kept_clips"] = len(parts)  # stopped or failed in clip kept_clips + 1 of segments
    return [out]


def seconds(lengths: list[int], fps: float) -> str:
    """The joined length in the R2 style: "30 s", "1 min", "1 min 30 s"."""
    s = round(joined(lengths, fps) / fps)
    return f"{s} s" if s < 60 else f"{s // 60} min" + (f" {s % 60} s" if s % 60 else "")


def joined(lengths: list[int], fps: float) -> int:
    """Frames of the video joined from these clips: each after the first repeats the last second of the one before."""
    return sum(lengths) - max(0, len(lengths) - 1) * engines.overlap(fps)


def kept(lengths: list[int], done: int, fps: float) -> str:
    """ "30 s kept (2 of 4 clips)": what a stopped or failed long video keeps (r4 #5)."""
    return f"{seconds(lengths[:done], fps)} kept ({done} of {len(lengths)} {'clip' if len(lengths) == 1 else 'clips'})"


def join(parts: list[Path], out: Path, fps: float, lap: int) -> None:
    """One MP4 from clips that each open on the previous clip's last `lap` frames: those are dropped, except the last
    few, which the picture crossfades over (the two clips decode the same moment a little differently). Each clip's
    sound starts where its first frame is shown and takes over where its own picture does (mix), so the sound stays
    in step with the picture and a join never clicks or drops out. Later clips are pulled gently back towards clip 1's
    saturation and contrast (grade, ramped between the clips' centres) and loudness (level, a slow ramp)."""
    import collections

    import av
    import numpy as np
    from fractions import Fraction

    rate = Fraction(fps).limit_denominator(1001)
    looks = [look(part, lap if i else 0) for i, part in enumerate(parts)]  # (frames, saturation, contrast) per clip
    ref, centres, own = looks[0], [], 0
    for i, (count, _, _) in enumerate(looks):
        mine = count - (lap if i else 0)
        centres.append(own + mine / 2)
        own += mine
    sat = ramp(centres, [toward(ref[1], s, SAT_CAP) for _, s, _ in looks], own)
    con = ramp(centres, [toward(ref[2], c, CON_CAP) for _, _, c in looks], own)
    with av.open(str(parts[0])) as first:  # every stream exists before the first packet is written
        v, a = first.streams.video[0], first.streams.audio
        width, height, sr = v.codec_context.width, v.codec_context.height, a[0].rate if a else None
    pcms, starts, written, held = [], [], 0, []
    blend = min(8, lap - 1)  # frames the picture crossfades over at a join
    with av.open(str(out), "w") as dst:
        vs = dst.add_stream("libx264", rate=rate)
        vs.width, vs.height, vs.pix_fmt = width, height, "yuv420p"
        vs.options = {"crf": "18"}  # encoded once more: keep the clips' detail
        if sr:
            aus = dst.add_stream("aac", rate=sr)
            aus.layout, aus.codec_context.time_base = "stereo", Fraction(1, sr)
        def emit(px):
            nonlocal written
            px = grade(px, sat[min(written, own - 1)], con[min(written, own - 1)])
            frame = av.VideoFrame.from_ndarray(px, format="rgb24").reformat(format="yuv420p")
            frame.pts, frame.time_base = written, 1 / rate
            for packet in vs.encode(frame):
                dst.mux(packet)
            written += 1

        for i, part in enumerate(parts):
            shown = written + len(held)  # frames before clip i's own
            starts.append(round(max(0, shown - lap) * sr / float(rate)) if sr and i else 0)  # where clip i's frame 0 is shown
            tail = collections.deque()  # the clip's last `blend` frames wait for the next clip's matching ones
            with av.open(str(part)) as src:
                for k, frame in enumerate(src.decode(video=0)):
                    px = frame.to_ndarray(format="rgb24")
                    if i and k < lap:
                        j = k - (lap - len(held))
                        if j >= 0:
                            w = (j + 1) / (len(held) + 1)
                            emit((held[j] * (1 - w) + px * w).round().astype(np.uint8))
                        continue
                    tail.append(px)
                    if len(tail) > blend:
                        emit(tail.popleft())
            held = list(tail)
            if sr:
                with av.open(str(part)) as src:  # a second pass: the picture's pass skipped the sound's packets
                    rs = av.AudioResampler(format="fltp", layout="stereo", rate=sr)
                    blocks = [r.to_ndarray() for f in src.decode(audio=0) for r in rs.resample(f)] + [r.to_ndarray() for r in rs.resample(None)]
                    pcms.append(np.concatenate(blocks, axis=1).astype(np.float32) if blocks else np.zeros((2, 0), np.float32))
        for px in held:
            emit(px)
        for packet in vs.encode():
            dst.mux(packet)
        if sr:
            lead = round(lap * sr / float(rate))
            sound = level(mix(pcms, starts, round(written * sr / float(rate)), sr, lead), [s + (lead if i else 0) for i, s in enumerate(starts)], sr)
            frame = av.AudioFrame.from_ndarray((np.clip(sound, -1, 1) * 32767).astype(np.int16).T.reshape(1, -1).copy(), format="s16", layout="stereo")
            frame.sample_rate, frame.pts, frame.time_base = sr, 0, Fraction(1, sr)
            for f in av.AudioResampler(format="fltp", layout="stereo", rate=sr).resample(frame):
                for packet in aus.encode(f):
                    dst.mux(packet)
            for packet in aus.encode():
                dst.mux(packet)


# The join's gentle grade (2026-12-06, late): later clips drift paler and quieter (60 s: saturation 18 -> 14, sound
# -43 -> -51 LUFS). Each clip is pulled part of the way back towards clip 1, the pull capped and ramped between the
# clips' centres, so nothing steps at a join. Saturation and contrast only, around each frame's own luma: matching
# each channel's mean and spread made later clips milky (LONG_VIDEO.md, Drift).
SOFT, SAT_CAP, CON_CAP = 0.75, 1.25, 1.08  # pull 75 % of the way; at most ×1.25 saturation, ×1.08 contrast
LOUD_UP, LOUD_DOWN = 9.0, 6.0  # dB: the most the sound is raised or lowered towards clip 1's
LUMA = (0.299, 0.587, 0.114)


def look(part, skip: int) -> tuple[int, float, float]:
    """A clip's frame count and the mean saturation (HSV, 0-1) and luma spread of its own frames (every 6th, small)."""
    import av
    import numpy as np

    count, sats, spreads = 0, [], []
    with av.open(str(part)) as src:
        src.streams.video[0].thread_type = "AUTO"
        for k, frame in enumerate(src.decode(video=0)):
            count += 1
            if k >= skip and (k - skip) % 6 == 0:
                x = frame.to_ndarray(width=320, height=176, format="rgb24").astype(np.float32) / 255
                top = x.max(-1)
                sats.append(float(((top - x.min(-1)) / np.maximum(top, 1e-6)).mean()))
                spreads.append(float((x @ np.float32(LUMA)).std()))
    return count, float(np.mean(sats)) if sats else 0.0, float(np.mean(spreads)) if spreads else 0.0


def toward(ref: float, x: float, cap: float) -> float:
    """The factor that takes `x` SOFT of the way to `ref`, within 1/cap..cap (1 when either is ~0)."""
    import numpy as np

    return float(np.clip(1 + SOFT * (ref / x - 1), 1 / cap, cap)) if ref > 1e-4 and x > 1e-4 else 1.0


def ramp(centres: list[float], values: list[float], n: int):
    """n values: clip 1's up to its centre, straight lines between the clips' centres, the last clip's after its own."""
    import numpy as np

    return np.interp(np.arange(n), centres, values)


def grade(px, sat: float, con: float):
    """A frame [h, w, 3] uint8 with its colour (distance from its luma) scaled by `sat` and its luma spread around the
    frame's mean by `con`; unchanged when both are ~1."""
    import numpy as np

    if abs(sat - 1) < 0.004 and abs(con - 1) < 0.004:
        return px
    x = px.astype(np.float32)
    y = x @ np.float32(LUMA)
    m = y.mean()
    x = (x - y[..., None]) * np.float32(sat) + ((y - m) * np.float32(con) + m)[..., None]
    return np.clip(x + 0.5, 0, 255).astype(np.uint8)


def level(sound, starts: list[int], sr: int):
    """The joined sound [2, samples] levelled slowly towards clip 1's typical loudness (clip 1 runs to starts[1]): the
    loudness over 6 s windows of 0.4 s blocks, a gain of at most +LOUD_UP / -LOUD_DOWN dB (and none that would lift a
    block's peak past 0.98) averaged over 3 s and ramped sample by sample, so it never pumps or steps. LTX's sound also
    fades inside a clip and rises again at the next, which levelling per clip would leave. Silence stays silence."""
    import numpy as np

    block = max(1, int(0.4 * sr))
    n = sound.shape[1] // block
    if n < 2:
        return sound
    b = sound[:, :n * block].reshape(sound.shape[0], n, block)
    power, peak = (b ** 2).mean((0, 2)), np.abs(b).max((0, 2))
    heard = power > 1e-7  # -70 dB
    smooth = lambda x, k: np.convolve(x, np.ones(k), "same") / np.convolve(np.ones_like(x), np.ones(k), "same")  # noqa: E731
    wide = smooth(power * heard, 7) / np.maximum(smooth(heard.astype(float), 7), 1e-9)  # loudness of the heard blocks around
    db = 10 * np.log10(np.maximum(wide, 1e-12))
    first = heard[:max(1, (starts[1] if len(starts) > 1 else sound.shape[1]) // block)]
    if not first.any():
        return sound
    ref = float(np.median(db[:len(first)][first]))  # clip 1's typical level: a loud opening or a fade-out moves it little
    gain = np.clip(ref - db, -LOUD_DOWN, LOUD_UP)
    room = 20 * np.log10(0.98 / np.maximum(peak, 1e-9))
    room = np.min([np.roll(np.pad(room, 1, mode="edge"), k)[1:-1] for k in (-1, 0, 1)], axis=0)  # a block and its neighbours
    gain = np.minimum(smooth(np.where(wide > 1e-7, np.minimum(gain, room), 0.0), 4), room)
    if np.abs(gain).max() < 0.1:
        return sound
    curve = np.interp(np.arange(sound.shape[1]), (np.arange(n) + 0.5) * block, gain)
    return sound * (10 ** (curve / 20)).astype(np.float32)


def mix(pcms: list, starts: list[int], total: int, sr: int, lead: int):
    """The clips' sound [2, samples] laid end to end, each from its start sample (where its frame 0 is shown). A later
    clip's first `lead` samples repeat the end of the one before. Its level is matched (within 12 dB): its first second
    after its own picture starts is made as loud as the second before that. It crossfades in over the repeated
    stretch's last half second, ending where its picture starts (equal gain where the two agree, equal power where not). One that would leave a gap starts 10 ms before the earlier one ends
    instead (shortcut: a little ahead of its picture, unnoticeable, and it never adds up over the clips)."""
    import numpy as np

    sound = np.zeros((2, 0), np.float32)
    least, fade = max(1, round(sr / 100)), max(1, min(lead, sr // 2))
    rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0  # noqa: E731
    for pcm, at in zip(pcms, starts):
        end = sound.shape[1]
        if not end:
            sound = pcm
            continue
        switch = min(at + lead, end)  # where its own picture starts
        before, after = rms(sound[:, max(0, switch - sr):switch]), rms(pcm[:, lead:lead + sr] if pcm.shape[1] > lead else pcm)
        if before > 1e-4 and after > 1e-4:  # the second after the switch as loud as the second before it
            pcm = pcm * np.float32(np.clip(before / after, 0.25, 4.0))
        cut = max(0, min(at + lead - fade, end - least))
        pcm = pcm[:, max(0, cut - at):]
        w = min(end - cut, fade, pcm.shape[1])
        old, new = sound[:, cut:cut + w], pcm[:, :w]
        t = np.linspace(0, 1, w, dtype=np.float32)
        if w > 8 and np.corrcoef(old.ravel(), new.ravel())[0, 1] > 0.5:
            fade_out, fade_in = 1 - t, t
        else:
            fade_out, fade_in = np.cos(t * np.pi / 2), np.sin(t * np.pi / 2)
        sound = np.concatenate([sound[:, :cut], old * fade_out + new * fade_in, pcm[:, w:]], axis=1)
    return np.pad(sound[:, :total], ((0, 0), (0, max(0, total - sound.shape[1]))))
