# Long video

Videos longer than one clip, and how long one clip can be. Study and implementation of 2026-12-06 (owner approved the
same day: "videos of 60–90 s"). Code: `atelier/long_video.py`, `Model.clip_seconds` in `models.py`,
`jobs.Queue._long`, `params.last_frame` / `params.tail` and `SoundScheduler` in `engines/ltx_video.py`, the Length / Long
rows in `ui/js/views/video.js`. Continuity (one shot, not clips): see [Continuity](#continuity-2026-12-06-evening) below.

## What the client sees

- **Video → Clip → Length** (one chip row since r4): 3 s, 5 s, 10 s, 15 s (one clip), 30 s, 1 min, 1 min 30 s.
  Past the model's longest clip a note under the row says "Joined from 5 clips" (60 s), counted by the same plan.
- While it runs: "Video · clip 2 of 5" with that clip's Draft / Upscale / Refine steps; the bar and the
  time left cover the whole video. Stop works at any time.
- The result is one MP4 in the strip and the Gallery. Stop during clip 2 or later, or a clip that fails, keeps the
  clips already made as the result, with a line under its caption: "Stopped · 24 s kept (2 of 5 clips) · during clip
  3 of 5" (24 s: the kept clips' real joined length, each repeated second counted once), and "Make the rest · n clips"
  on the bar, n counted by the plan for the missing seconds.

## How it is made

- `is_long()`: joined clips only above the longest single clip, `memory.clip_cap(model, later=False)` (15 s; 11 s on a 16 GB Mac, where a clip on its own fits longer than a later clip of a long video; `single_clip_seconds` in `GET /api/models`).
- `plan()`: the fewest clips of up to `clip_seconds` (15 s for LTX-2.5; on Macs where the low-memory MLX plan would not fit that for a later clip, `memory.clip_cap`: 13 s on 24 GB, 5 s on 16 GB, see MLX_VIDEO.md "Step 2 · wiring"), each 8n + 1 frames; every later clip repeats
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
  there is never a gap. The sound is exactly as long as the picture. Then later clips are eased back towards clip 1's look and
  loudness (`grade`, `level`; see [Colour and loudness](#colour-and-loudness-and-a-walking-shot-2026-12-06-late)).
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
keyframes), or regenerate a clip whose colour statistics move too far. (Done the same evening: Continuity, below.)

## Continuity (2026-12-06 evening)

Owner: the joined clips were "quite off": the first clip had music, the second speech, and people and scenery
drifted. Goal: a 60 s video reads as ONE continuous shot: the same people, place, light and colour, continuous
motion, and the same kind of sound throughout. Four changes, all hidden from the client except the clip count:

1. **A hidden prompt per clip** (`long_video.clip_prompt`; `params.prompt` stays exactly what the user typed).
   Every clip, clip 1 included, gets a sound sentence (`sound()`): a prompt that names neither music nor speech gets
   "Natural ambient sound only: no music, no speech."; one with music only "The music plays throughout; no speech.";
   speech only "No music."; both: nothing. Clips 2..n also get, before the user's prompt, `CONTINUE`:
   "Continuation of the same single shot, seamless with the previous moment. The same people with the same faces,
   hair and clothes as at the start; the same place, lighting, colours and time of day. Motion and camera continue
   smoothly from the first frame." and after it `SOUND_ON`: "The sound continues exactly as before: the same
   ambience, music and voices at the same level; no new music, no new speakers."
2. **The previous clip's last second, not its last frame.** Every clip runs through diffusers' `LTX2ConditionPipeline`
   (`LTX2VideoCondition`): clip 1 from the start image, each later clip from the previous clip's last 25 frames
   (`engines.overlap`, about a second, 4 latent frames) as a clean video condition, so motion carries on instead of
   restarting from a still. **Sound:** LTX conditions sound on nothing, so `SoundScheduler` (the pipeline's audio
   scheduler) holds the new clip's first second of sound latents on the previous clip's last second, replaced after
   every step by the known latents noised to that step's level (RePaint). Checked on the clips: the repeated second
   comes out at the same level to 0.1 dB (-41.7/-41.7, -43.4/-43.3, -46.6/-46.5, -44.2/-44.2).
3. **An anchor on the first picture.** Each later clip also gets the start image (text to video: clip 1's first
   frame) as a keyframe at latent 2, inside the repeated second whose frames the join drops: it steers faces and
   place without being shown.
4. **The join** drops the repeated second but crossfades the picture over its last 8 frames (the two clips decode the
   same moment slightly differently), and the sound: level-matched across the switch (the second after it as loud as
   the second before, within 12 dB), crossfaded over the repeated second's last half (equal gain where the two agree,
   equal power where not).

Cost: each later clip repeats a second, so 60 s is 5 clips of 12.7-13 s instead of 4 × 15 s, in no more time
(14.0 min against 14.9, M5 Ultra) and at a lower peak (97 GB against 101.5: shorter clips).

### Measured (M5 Ultra, 1280×704 Best, 24 fps, seed 7, same start image and prompt)

Start image: a fictional man in a navy coat at a ferry railing (Qwen-Image Turbo). Prompt, no sound words: "The man
stands at the railing of the ferry and looks out over the river, he slowly turns his head towards the camera and
back, the wind moves his scarf and hair, the ferry moves steadily past the city, the camera holds a medium close-up".
Face = ArcFace cosine similarity of 5 frames per clip to the start image (FaceFusion's recogniser, only frames where
a face is found); colour over every 6th frame; loudness EBU R128 integrated per clip (ffmpeg ebur128); words = what
whisper-large-v3-turbo hears (a "Thank you." on wind noise is whisper's well-known hallucination, not speech); seam =
the picture's change at the join ÷ the median change of the 24 frames around it (1 = no jump).

| Clip | Face before → after | Saturation | Contrast | Loudness (LUFS) | Whisper hears |
|---|---|---|---|---|---|
| 1 | 0.63 → 0.77 | 18.7 → 18.2 | 34.6 → 34.2 | -34.1 → -43.4 | "Thank you." both |
| 2 | 0.52 → 0.68 (2 of 5 frames: back turned) | 18.3 → 16.4 | 34.8 → 33.5 | -27.6 → -42.4 | nothing both |
| 3 | 0.46 → 0.59 | 18.6 → 14.9 | 35.0 → 32.5 | -19.5 → -43.4 | "so" → "Thank you." |
| 4 | 0.40 → 0.59 | 19.2 → 14.8 | 35.0 → 32.4 | -14.6 → -46.2 | "Thank you." → nothing |
| 5 | (4 clips before) → 0.55 | → 13.9 | → 31.9 | → -50.5 | → "Thank you." |

Before = main e1d5b41 (4 × 15 s, last frame only, the user's prompt alone): 14.9 min, peak 101.5 GB. After = this
branch (5 clips, everything above): 14.0 min, peak 97.0 GB. Seams (1 = no jump): before 2.81, 2.17, 1.85; after
1.94, 0.57, 0.78, 1.40 (the first join falls in a fast head turn, motion-blurred on both sides).

- **Sound.** Before: the wind roars up by 20 dB over the minute, in a step at every join. After: one steady
  ambience, no step at any join; it fades slowly inside the last two clips (about 7 dB over the minute). No music
  and no speech in either version of this prompt. In the run without the anchor and the switch-point level match,
  one clip turned into a fading harmonic hum with 13 dB jumps at its joins: the hidden sound sentence does not stop
  that alone; the held-over sound and the level match do. Sheets: [before](long-video/continuity/before60-sound.png),
  [after](long-video/continuity/after60-sound.png).
- **People.** Before, the face drifts away from the start image clip by clip (0.63 to 0.40) and the hair darkens and
  thickens; after it holds better (0.77 to 0.55), and the same coat, scarf and hair stay. He turns his back for long
  stretches in both versions (the prompt asks him to look out over the river).
- **Place and colour.** Same river, railing and skyline throughout both. After is a little paler towards the end
  (saturation 18 to 14, unchanged before); without the anchor it went to 12.
- Sheets (one frame per clip; ±2 frames at each join): [before clips](long-video/continuity/before60-clips.jpg),
  [before joins](long-video/continuity/before60-joins.jpg), [after clips](long-video/continuity/after60-clips.jpg),
  [after joins](long-video/continuity/after60-joins.jpg); numbers: `before60.json`, `after60.json` there.
- Tried on the way, same seed: the held-over second without the anchor and with the old level match (on the
  repeated second, which matches by construction): faces 0.77 / 0.59 / 0.52 / 0.56 / 0.49, saturation down to 12, and
  the hum and jumps above. Adding the anchor and moving the level match to the switch fixed both.

Read with care: one seed and one scene; the face number also drops when he turns away (fewer frames with a face).

Not done: FaceFusion face lock on later clips. The anchor already lifts the face match, he spends much of each clip
turned away (no face to lock), and a per-frame swap over 1,440 frames is minutes of extra work with its own flicker
risk at 1280×704. The walking shot and the remaining fade in colour and sound: next section.

## Colour and loudness, and a walking shot (2026-12-06, late)

The two weaknesses left above, fixed gently in the join (`long_video.join`, no extra GPU work, about 8 s more per
60 s join), and the walking test the anchor still needed.

- **Colour (`look`, `toward`, `ramp`, `grade`).** Each clip's own frames (every 6th, small) give its mean saturation
  and luma spread. A later clip is pulled 75 % of the way back to clip 1's (`SOFT`), at most ×1.25 saturation
  (`SAT_CAP`) and ×1.08 contrast (`CON_CAP`), either way; the factor ramps in a straight line between the clips'
  centres, so nothing steps at a join. Only the colour's distance from each pixel's luma is scaled and the luma's
  spread around the frame's mean, so brightness stays: the earlier per-channel mean and spread match (Drift, above)
  is what made clips milky. Checked by eye at full size on both videos: richer, never milky or garish.
- **Loudness (`level`).** The joined sound is levelled slowly towards clip 1's typical loudness (the median of its
  3 s loudness): 0.4 s blocks gated at -70 dB, their loudness over 3 s, a gain of at most +9 / -6 dB (`LOUD_UP`,
  `LOUD_DOWN`) averaged over 1.6 s and ramped sample by sample; never past a peak of 0.98; silence stays silence.
  Levelling per clip (tried first) fixed the ferry but not LTX's habit, seen on the walk, of fading inside each
  clip and coming back up at the next; a 6 s window was too slow for it. No pumping on the ferry's steady wind.

### Measured (same clips re-joined, so only the join differs)

Ferry (the 60 s above, 5 clips, before = the join without grade and level):

| Clip | Saturation before → after | Contrast | Loudness (LUFS) | Face |
|---|---|---|---|---|
| 1 | 18.2 → 18.5 | 34.2 → 34.4 | -43.4 → -43.4 | 0.77 → 0.77 |
| 2 | 16.4 → 18.0 | 33.5 → 34.3 | -42.4 → -43.5 | 0.68 → 0.67 |
| 3 | 14.9 → 17.4 | 32.5 → 33.6 | -43.4 → -43.5 | 0.59 → 0.59 |
| 4 | 14.8 → 18.1 | 32.4 → 33.6 | -46.2 → -43.6 | 0.59 → 0.59 |
| 5 | 13.9 → 18.3 | 31.9 → 33.4 | -50.5 → -43.6 | 0.55 → 0.55 |

Seams 1.94 / 0.56 / 0.78 / 1.32 (before 1.94 / 0.57 / 0.78 / 1.40). Sheets: [clips](long-video/continuity/graded60-clips.jpg),
[sound](long-video/continuity/graded60-sound.png) (flat at -43 to -44 over the minute), `graded60.json`.

Walk, new (M5 Ultra, 1280×704 Best, 24 fps, seed 7, 5 clips, 14.2 min, peak 96.4 GB). Start image: a fictional young
woman in a green jacket on a park path (Qwen-Image Turbo). Prompt: "The woman walks forward steadily along the park
path towards the camera, passing benches, lamp posts and trees one after another, autumn leaves drift down, the camera
tracks backwards in front of her at walking pace, the path stretches on ahead, soft afternoon light".

| Clip | Saturation before → after | Contrast | Loudness (LUFS) | Face |
|---|---|---|---|---|
| 1 | 52.1 → 52.5 | 23.0 → 23.2 | -36.0 → -43.9 | 0.41 |
| 2 | 47.9 → 51.5 | 21.1 → 22.3 | -51.5 → -49.5 | 0.35 |
| 3 | 43.8 → 49.9 | 19.4 → 20.8 | -54.1 → -49.3 | 0.29 |
| 4 | 40.9 → 48.6 | 19.1 → 20.6 | -57.7 → -50.6 | 0.32 |
| 5 | 38.3 → 46.6 | 18.0 → 19.4 | -56.9 → -50.1 | 0.28 |

- **The anchor does not pull the walk back.** She walks on for the whole minute; benches, lamp posts and trees pass
  and new ones come (sheet every 4 s: [walk60-every4s.jpg](long-video/continuity/walk60-every4s.jpg)). The
  picture's likeness to the start image (correlation of small grey frames) falls steadily, 0.77 / 0.60 / 0.51 / 0.40
  by quarter, with no rise after any join (after minus before each join: -0.07, +0.01, +0.01, -0.04):
  [walk60-likeness.png](long-video/continuity/walk60-likeness.png). Joins invisible (seams 0.84-1.03):
  [joins](long-video/continuity/walk60-graded-joins.jpg). So the anchor stays at full strength for every prompt.
- **What does drift on a walk:** the trees turn more autumnal and warmer over the minute (the prompt's "autumn
  leaves"), and her face drifts more than the ferry man's (0.41 to 0.28; she is small in the frame, so the number is
  low from the start). Saturation fell 52 to 38 before the join's grade, 52 to 47 after it (the cap holds it back).
- **Sound:** clip 1 came out as a ringing tone that dies away to silence by 10 s, then wind from clip 2 on: the hum
  the hidden sound sentence does not always prevent (Continuity, above). Every later clip also fades about 13 dB
  inside itself and comes back up at the next join. Levelling holds clips 2-3 flat at -49 and clips 4-5 within
  -46 to -57 instead of -53 to -66 (the +9 dB cap). Sheets: [before](long-video/continuity/walk60-sound.png),
  [after](long-video/continuity/walk60-graded-sound.png); numbers `walk60.json`, `walk60-graded.json`.

Not fixed: the fade inside each clip and its rise at the next join where it is deeper than 9 dB (raising quiet wind
more would raise its noise), and the occasional tone in clip 1; both come from LTX's sound, not the join. One seed and
one scene each, as before.
