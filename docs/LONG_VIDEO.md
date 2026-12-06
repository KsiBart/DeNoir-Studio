# Long video

Videos longer than one clip, and how long one clip can be. Study and implementation of 2026-12-06 (owner approved the
same day: "videos of 60–90 s"). Code: `atelier/long_video.py`, `Model.clip_seconds` in `models.py`,
`jobs.Queue._long`, `params.last_frame` / `params.tail` and `SoundScheduler` in `engines/ltx_video.py`, the Length / Long
rows in `ui/js/views/video.js`. Continuity (one shot, not clips): see [Continuity](#continuity-2026-12-06-evening) below.

## What the client sees

- **Video → Clip → Length**: 3 s, 5 s, 8 s, 10 s and now **15 s** (one clip). A new row **Long**: 20 s, 30 s, 45 s,
  1 min, 1.5 min. The line under Generate says "60 s, 5 clips joined · … · about N min".
- While it runs: "Making your video · clip 2 of 4" with that clip's Draft / Upscale / Refine steps; the bar and the
  time left cover the whole video. Stop works at any time.
- The result is one MP4 in the strip and the Gallery. Stop during clip 2 or later, or a clip that fails, keeps the
  clips already made as the result, with a line above its buttons: "Stopped during clip 3 of 4: kept the first 30 s".

## How it is made

- `plan()`: the fewest clips of up to `clip_seconds` (15 s for LTX-2.5), each 8n + 1 frames; every later clip repeats
  the last second of the one before (`engines.overlap`: 25 frames at 24 fps), so 20 s = 249 + 257 frames,
  30 s = 3 × 257, 45 s = 4 × 289, 60 s = 3 × 305 + 2 × 313, 90 s = 6 × 329 + 337 (about 10-14 s a clip).
- Every clip runs through LTX's condition pipeline with the same seed, shape, mode and negative prompt. Clip 1 starts
  from the start image (if any); each later clip opens on the previous clip's tail: its last 25 frames as a video
  condition (motion carries on, not just a still), and its last second of sound latents held in the new clip's first
  second (`SoundScheduler`). The engine hands the tail over as an `.npz` (`params.last_frame` → `params.tail`), never
  through a codec, and it is deleted once used.
- Each clip's prompt is built behind the scenes (`clip_prompt`), never written into the prompt box: see Continuity.
- `join()`: the clips' frames are re-encoded into one MP4 (libx264, CRF 18); each later clip's repeated second is
  dropped. Each clip's sound starts where its first frame is shown, is level-matched to the repeated second (within
  6 dB), and crossfades in over that second's last half (equal gain where the two agree, equal power where not), so it
  takes over exactly where its picture does; a clip whose sound ends early starts 10 ms before the end instead, so
  there is never a gap. The sound is exactly as long as the picture.
- Memory: every clip is an ordinary engine run, so the queue's memory check (`memory.need`) applies per clip, never
  to the whole length. Only the sound (a few MB) is held in memory while joining.

## GPU test (M5 Ultra, 256 GB, LTX-2.5 full path, Best, 1280×704, 24 fps, seed 7)

Prompt (fictional): "A woman in a yellow raincoat walks slowly along a quiet wooden harbour pier at dawn, gulls call
overhead, water laps against the posts, fishing boats rock gently, the camera tracks beside her at walking pace, soft
natural light". Peak = the process's physical footprint; time without the model load.

| Clip | Peak | Time | Seen in the frames |
|---|---|---|---|
| 5 s (earlier, l-full) | 80 GB | 51 s | reference |
| 10 s | 84.8 GB | 113 s | good: she walks, the camera tracks |
| 12 s | 87.8 GB | 138 s | good, motion slows in the last quarter |
| 15 s | 93.0 GB | 184 s | good: coherent, she keeps walking to the end of the pier |
| 20 s | 100.6 GB | 272 s | sharp, but she stops and stands for the second half (motion stalls) |

Decision: the longest single clip is **15 s** (`clip_seconds = 15`). Peaks grow ~1.6 GB per second of clip; an image-to-video clip of 15 s peaked at 99.7 GB. The queue waits for memory by the clip actually made: `Model.gb_per_s` = 2.8 GB per second above 5 s on top of
`peak_gb` (72 GB at 5 s), so a 5 s clip waits for 72 GB as before, 10 s for 86 GB and 15 s (every clip of a long video)
for 100 GB (`memory.full_need`, `engines.clip_seconds`). Low-memory mode Auto uses the same length: on a 128 GB Mac
(96 GB for a job) a 10 s clip runs on the full path and a 15 s clip, so a long video, streams. The streamed plan's own
peak (18 GB) was measured at 5 s only and does not grow with length yet. Sheet: [single-clips-10-12-15-20s.jpg](long-video/single-clips-10-12-15-20s.jpg).

Long videos through the real queue (`jobs.py` → `long_video.py` → `ltx_video.py`):

| Video | Clips | Total time | Peak | Joins |
|---|---|---|---|---|
| 60 s | 6 × 10 s | 13.0 min (load 50 s, ~118 s a clip, join 7 s) | 92.7 GB | no visible jump; sound: no click or drop-out, length = picture |
| 60 s | 4 × 15 s | 13.8 min (load ~50 s, ~193 s a clip, join 7 s) | 99.7 GB (clips 2-4 start from a frame: +7 GB over clip 1) | no visible jump; sound: no click or drop-out, length = picture |

Sheets: one frame from the middle of each clip, and the frames around each join (-2, -1, the shared frame, +1, +2):
[60s-6x10s-clips.jpg](long-video/60s-6x10s-clips.jpg), [60s-6x10s-joins.jpg](long-video/60s-6x10s-joins.jpg),
[60s-4x15s-clips.jpg](long-video/60s-4x15s-clips.jpg), [60s-4x15s-joins.jpg](long-video/60s-4x15s-joins.jpg).

### Drift

The person (face, hair, coat) stays the same over 60 s, and the joins cannot be seen. The scene drifts slowly, as
image-to-video chains do: more boats gather, the picture gets warmer and punchier. Over 6 × 10 s, saturation went
from 66 (5 s) to 92 (55 s) and contrast from 62 to 75; over 4 × 15 s saturation stayed at 69-72 and contrast went from 65 to 78, and the boats come closer because she walks towards them. Fewer, longer clips drift less, one more
reason for 15 s clips.

Tried and dropped: matching each clip's colours back to the first clip's (per-channel mean and spread, ramped so there
is no jump) made later clips milky and flat, because the content changed too, not only the colour.

Next, if the drift matters: condition every clip on the first clip's start frame as well (LTX-2 takes several
keyframes), or regenerate a clip whose colour statistics move too far.
