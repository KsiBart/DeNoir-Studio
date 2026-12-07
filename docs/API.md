# Using DeNoir Studio from agents and scripts

DeNoir Studio's local API is open to any program on this Mac: an AI agent, a script, a shortcut. Jobs go into the same queue as the app's, show live in the app, land in the Gallery, and run one at a time. DeNoir Studio (or `uv run python -m atelier.app --server`) must be running.

## MCP: for Claude Code, Codex, Cursor and other agents

```bash
claude mcp add --scope user atelier -- uv --directory ~/DeNoir-Studio run atelier-mcp
```

Other agents: add an MCP server with the command `uv --directory <path to this repo> run atelier-mcp` (stdio).

| Tool | Does |
|---|---|
| `generate_image(prompt, width, height, count, negative_prompt, seed, steps, model, image_path, strength, edit_path)` | 1–8 PNGs; `image_path` = image to image from a local file (without width/height: in that file's shape); `edit_path` = edit that local photo by instruction (the prompt), keeping the rest of it |
| `generate_video(prompt, seconds, width, height, fast, negative_prompt, seed, image_path)` | 2–90 s MP4 with sound (above 15 s: joined 15 s clips, see Long video below); `image_path` = start image (without width/height the video keeps its shape: a 3:4 photo stays portrait); with `image_path` the prompt may be empty (the photo moves naturally) |
| `list_models()` | what is installed |
| `list_avatars()` | avatars: reusable people (`id, name, description, state`) |
| `create_avatar(name, description, photo_paths, person)` | a new avatar (always one person), drawn from the description (front portrait, side view, full body; 1–2 min, ready at once), or from 1–4 local photos: with several people it returns them (`people`, each with a face picture) and you call again with `person`; the chosen person's head is cut out of each photo (background removed), and it comes back as a **draft** with each picture's likeness |
| `accept_avatar(avatar_id)` | accept a draft once the user agrees it is the person |

`generate_image` and `generate_video` take `avatar` (an id or a name) or `avatars` (2–3 of them, named in the prompt: "Mira and Tomas play chess in a café"): the result shows those people, the prompt is the scene; with `edit_path` the avatars are put into that photo. Their result then also has `identity`: each output's face match with the avatar (0–1; above 0.5 is the same person), or `{avatar id: match}` per output with several. See [AVATARS.md](AVATARS.md).

Each call waits for the result, reports progress, and returns `{job_id, files, seed, seconds}` with absolute paths. If the agent cancels the call, the job is cancelled too.

## REST

The address is in `~/Library/Application Support/Atelier/server.json` (`{"url": "http://127.0.0.1:<port>"}`), written at every start; each copy of DeNoir Studio takes the first free port from 7860 unless Settings → Network → Port is set.

```bash
URL=$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/Library/Application Support/Atelier/server.json")))["url"])')
JOB=$(curl -s $URL/api/jobs -H 'Content-Type: application/json' \
  -d '{"kind":"image","model":"qwen-image-2.1","params":{"prompt":"a lighthouse at dusk","width":1360,"height":768}}' | jq -r .id)
curl -s "$URL/api/jobs/$JOB?wait=600" | jq .files      # waits until done, then lists the PNG paths
```

| Call | |
|---|---|
| `POST /api/jobs` `{kind, model, params}` | queue a job; `kind` is `image`, `video`, `faceswap`, `upscale` or `remove_background` |
| `GET /api/jobs/{id}?wait=S` | the job, waiting up to S seconds (max 600) for it to finish; `files` = absolute output paths |
| `POST /api/jobs/{id}/cancel` | cancel (an image run keeps the images it finished: `state` is `cancelled`, `outputs` not empty) |
| `GET /api/jobs/{id}/preview` | live step preview of a running image job (JPEG, a quarter of the final size, refreshed a few times a second), or a running video's draft frame (JPEG at half size, once the draft is done; Best mode only); 404 before there is one and after the end |
| `GET /api/prompts` | example prompts: `{image: [...], video: [...]}`, each `{label, prompt, negative_prompt, params}`; yours first, then the built-in ones |
| | also `styles: [{label, suffix}]` (the Image style chips: append `suffix` to the prompt, send `params.style` = label) and `presets: {image: [...], video: [...]}` (yours, same entry shape) |
| `POST /api/prompts/presets` | `{kind: "image"\|"video", label, prompt, negative_prompt?, params}` saves a preset in your prompts file (a preset with the same label is replaced); 400 on a bad field, 409 when your file has a JSON error (never overwritten). This Mac only |
| `DELETE /api/prompts/presets?kind=&label=` | removes one preset (404 if there is none). This Mac only |
| `POST /api/prompts/enhance` | `{kind: "image"\|"video", prompt, hint?}` → `{enhanced, model, ms, address, local, warnings}`: the prompt helper's rewrite (Settings → Prompt helper), to show beside the prompt; it never replaces it. Errors are `{detail, state}`: 409 `off` or `no_model`, 502 `unreachable`, `empty` or `error`, 504 `timeout`, 400 / 422 `blocked`. `warnings`: a remote address, or low memory for a helper on this Mac. This Mac only `hint` (video only): `{camera, motion, sound}`, each one of `prompt_helper.HINTS` or null; anything else is a 400. |
| `GET /api/prompts/helper` | the Settings test: `{on, address, local, model, models, state: "ok"\|"no_model"\|"unreachable"\|"timeout"\|"error", message, warnings}`; works while the helper is off. This Mac only |
| `POST /api/jobs/{id}/use?index=I` | copy result I into uploads, to start another job from it (`{name}`, used like an upload) |
| `POST /api/jobs/{id}/frame?index=I&at=last\|SECONDS` | one frame of video result I (the last, or the one shown at SECONDS) saved into uploads as a PNG (`{name}`): the start image that continues a clip. 400 for another `at`, 404 for a picture |
| `GET /api/queue` | `{waiting: [job ids]}`: this copy's waiting jobs in the order they will start. This Mac only |
| `PUT /api/queue` | `{waiting: [the same ids, reordered]}` -> the new order. 400 when it is not a list of ids, 409 when it is not exactly the waiting jobs (one started or was added meanwhile: reload and try again). This Mac only |
| `POST /api/jobs/{id}/trash` | `{indices: [I, ...]}`: those outputs of a finished run go to the macOS Trash (recoverable, Finder's Put Back works) and the run keeps the others, at least one -> `{undo, job}`. 400 on bad indices, 409 while the run is still going. This Mac only |
| `POST /api/jobs/{id}/untrash` | `{undo}` from `/trash`: the files come back to their places in the run (while the app runs) -> job; 404 for an unknown token, 410 if the Trash was emptied |
| `POST /api/samples/{file}` | use an example input (`/assets/samples/index.json` lists them): returns `{name}` like an upload |
| `PUT /api/uploads/{name}` (raw body) | upload an input file, returns `{name}` to use as `params.image` / `source` / `target` |
| `GET /api/models` | catalog and install state |
| `GET /api/avatars`, `GET /api/avatars/{id}` | avatars, newest first: `{id, name, description, state (creating, draft, ready, error), source ("photos" when drawn from photos), likeness (a draft's pictures vs the photos), refs, urls, face_url (the face cut out of the first reference, for cards and pickers), files, job, error, has_embedding, sources (a photo avatar's photos in the order given: `[{url, person}]`, `person` true where they are in it), person_n (which person of the photos, 1-based), ref_sources (cut-out *k* came from `sources[ref_sources[k]]`)}`; pictures at `/avatars/{id}/{file}` |
| `POST /api/avatars` | `{name, description, model?, seed?}` draws the references (a job of kind `avatar`, shown in the queue) → `{avatar, job}`; or `{name, photos: [upload names]}` (1–4) → `{avatar}`, ready at once; each photo must show exactly one face (400 "Photo 2 shows 3 people…" otherwise, with FaceFusion installed) |
| `POST /api/avatars/detect` | `{photos: [upload names]}` (1–4) → `{detection, people: [{id, face (an upload: their face), file, photos (in how many), in (which: photo indexes)}]}`: every person in the photos, the same person grouped across them, most often seen first |
| `POST /api/avatars` with `{name, detection, person}` | a **draft** avatar of that one person: their head and hair cut out of each photo they are in, largest first, up to 4 (background removed with Remove background, when installed; a job of kind `avatar`, a few seconds) → `{avatar, job}`; 409 when the detection expired (an hour, or a restart) |
| `POST /api/avatars/{id}/photos` with `{photos: [upload names]}` | more photos of a photo avatar's person (4 photos in all at most); the face most like them in each joins their faces and they are cut out again from all of them → `{avatar, job}`; 400 when none shows them. This Mac only |
| `POST /api/avatars/{id}/accept` | a draft becomes ready (only ready avatars can be used); Choose another person is `DELETE` |
| `PATCH /api/avatars/{id}` | `{name?, description?, photos?}`: rename, edit the description, or replace the references with photos |
| `POST /api/avatars/{id}/draw` | `{description?, model?, seed?}`: draw the references again → `{avatar, job}` |
| `DELETE /api/avatars/{id}` | the avatar and its pictures (409 while a job uses it); results made with it stay |

While an image run is going, `outputs` grows as each image finishes, so a client can show the first one before the run ends. Jobs wait in a queue; by default one runs at a time (Settings → Jobs at once).

Upscale: `kind: "upscale"`, `model: "seedvr2-7b"`, params `image` (an upload, e.g. from `/use`) and `scale` (2 or 4).

Remove background: `kind: "remove_background"`, `model: "birefnet"`, params `image` (an upload, e.g. from `/use`). The result is a PNG with transparency at the picture's full size (any size; a 4K picture stays 4K); the job's `width`/`height` are set to it. About a second per picture once the model is loaded (4K included).

Image params: `prompt, negative_prompt, width, height, count (1-8), steps, guidance, seed, image, strength, edit_image`. `edit_image` (an upload, not together with `image`) edits that photo: the prompt is the instruction ("change her jacket to a red raincoat"), the person, pose and background stay; the output follows the photo's shape at about 1 MP (`width`/`height` are ignored and set to the real size). HEIC photos are converted with `sips`.

Extend (outpaint): an image job (`qwen-image-2.1` or `-turbo`) with `image` (an upload, e.g. from `/use`) and `extend: {"shape": "16:9" | "9:16" | "4:3" | "3:4" | "1:1" | "21:9" | "margin"}` (`margin`: the same shape, 1/8 larger on every side). `prompt` is optional: what the new area should show. `source_prompt` (optional, stored as is) is the picture's own prompt; the Mac shows it in the result's caption ("Extended to 16:9 · from “…”"). The canvas grows around the picture at its own pixel scale (`width`/`height` are set to the result's size); the original's pixels come back unchanged except a blend band of 2 % of its shorter side at the inner edge of a grown side. Up to 3 tries run (progress "Try 1 of 3"), each checked for kept, copied or mismatched borders; the first that passes is kept, else the best one with `params.extend_note` saying why. `params.extend_tries` is the number of tries used; about 45 s when the first passes, up to ~3.5 min. 400 for an unknown shape, a picture that already has that shape, a missing `image`, or `extend` with `edit_image`, `avatar` or another kind. Video params: `prompt, negative_prompt, width, height, fps, frames (seconds × fps + 1), fast, seed, image, shape`.

Video prompt (2026-12-06): with `image` the `prompt` may be empty or missing: the photo comes to life with natural, subtle motion and a steady camera; Camera / Motion chip suffixes alone (`", a slow pan across the scene"`) are used as the prompt. Without `image` an empty prompt is a 400 (`prompt is required (or a start image: params.image)`).

Long video (2026-12-06): `frames` is the whole length, `seconds × fps + 1`, from 9 up to 90 s (`frames ≤ 90 × fps + 1`, `fps` 8–60; anything else is a 400). The model's longest single clip is `clip_seconds` in `GET /api/models` (LTX-2.5: 15). A longer video is still ONE job: clips of up to `clip_seconds`, each opening on the previous clip's last second (picture and sound, `lap = round(fps / 8) × 8 + 1` frames: 25 at 24 fps) with the same prompt, seed and shape, joined into one MP4 (`outputs[0]`); the join eases later clips' saturation, contrast and loudness back towards clip 1's (capped, ramped). Clip count: `1` if `frames ≤ longest`, else `m = ceil((frames - lap) / (longest - lap))`, `longest = floor(clip_seconds × fps / 8) × 8 + 1` (361 at 24 fps); since each later clip repeats a second, 20 s = 2 clips, 30 s = 3, 45 s = 4, 60 s = 5, 90 s = 7 (about 13 s each). The joined video has `sum(clip frames) - (m - 1) × lap` frames. The server adds a hidden continuation and sound sentence to each clip's prompt; `params.prompt` stays as sent. While it runs, `stage` starts with `"Clip n of m · "` (then the usual `Draft · step 3/8`, `Upscaling`, `Refine · …`, finally `"Joining clips"`) and `progress` covers the whole video. The job gets `params.segments` (m), `params.seed` and `params.duration` (the real joined length in seconds, joined frames / fps). Cancel (`POST /api/jobs/{id}/cancel`) during clip 2 or later, or a clip that fails, still ends `done` with the finished clips joined, and `params.long_note` says so (`"Stopped · 24 s kept (2 of 5 clips)"`, `"Clip 3 of 5 didn't finish (…) · 24 s kept (2 of 5 clips)"`, since r4; the length reads `"1 min 4 s"` from 60 s up); `params.kept_clips` is the number of clips kept (it stopped or failed in clip `kept_clips + 1` of `segments`) and `params.duration` is the kept length in seconds (each kept clip's repeated second counted once), so tile, player and detail show one length. To make the rest (r4 #25, "Make the rest · n clips", n = the clip count above for the missing seconds): `POST /api/jobs/{id}/frame` for the last frame (as Continue clip), then a new video job with that frame as `image`, the same prompt, seed, size, fps and `fast`, and `frames = (round((frames - 1) / fps) - round(duration)) × fps + 1`. A failure or cancel in clip 1 behaves as before (`error` / `cancelled`). Time: about the single-clip time × m (60 s ≈ 14 min on an M5 Ultra, 90 s ≈ 21 min).

`avatars: ["<id>", …]` (1–3; or `avatar: "<id>"` for one): several avatars in one picture or video, each drawn from one of its portraits (another photo per picture) named in the prompt; with `edit_image` (image jobs) the avatars are put into that photo, which keeps its own shape. The face lock then pairs faces with avatars by likeness and locks each avatar on its own face; `params.identity` is `[{avatar id: match}, …]` per output. `avatar: "<id>"` (image or video job): the result shows that avatar; the prompt is the scene ("on a beach at sunset, white linen shirt, waist-up"); where it names no expression or head angle, each picture gets a random one. `vary_expression: true` (the Vary expression switch, on in the app): every picture after the first drops the prompt's phrases naming an expression or angle and gets its own; `false`: none added. `vary_hair: true`: each picture its own hairstyle, same hair colour. Both apply to one avatar without `edit_image`. An image runs Qwen-Image 2.1's edit pipeline, each picture from another of the avatar's portrait references in turn (a full-body photo is not drawn from); a video without `image` first draws a start frame of the avatar in the scene at the video's shape (with Qwen-Image 2.1, or `image_model`), saved as an upload and written back to `params.image`, then animates it. `face_lock` (default true; needs FaceFusion) puts the avatar's face onto every image or video frame afterwards. When done, `params.identity` lists each output's face match (`null`: no face found). When the lock did not happen on an output (FaceFusion's content check, no face found, FaceFusion stopped), `params.face_lock_notes` lists each output's note by index (`"Face not locked · <reason>"`, `null` where it was locked) and `params.face_lock_note` holds the first; the picture stays as drawn. Params whose name starts with `_` are refused.

`shape: "original"` (image or video job, with `image`): the result keeps the start image's aspect ratio (after its EXIF rotation, so a phone photo taken upright stays portrait) at the model's default pixel count: about 1280×704 for video, snapped to multiples of 64 within 256–1920 (a 3:4 photo gives 832×1088), and about 1024×1024 for images, multiples of 16 within 256–2048 (880×1184). The server computes `width`/`height`, overwrites whatever was sent and returns them in the job. Without `shape`, `width`/`height` are used as sent. The full route list is at the top of `atelier/server.py`.

## From other devices (iPhone app)

Off by default. With **Settings → Network → Share on local network** on (and a restart), DeNoir Studio also listens on the Wi-Fi and announces itself with Bonjour as `_atelier._tcp` (TXT `name=<app name>`, `key=yes|no`), so the iPhone app lists every running DeNoir Studio by name and port. Without discovery, use `http://<mac>.local:<port>` as shown in Settings.

Other devices reach `GET /api/info` (`{name, version, key_required}`, always open), `GET /api/models`, `GET /api/system`, the job routes (`GET/POST /api/jobs`, `GET/DELETE /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`), `PUT /api/uploads/{name}`, the example inputs (`GET /assets/samples/...`, `POST /api/samples/{file}`), `GET /outputs/...`, `GET /uploads/...`, the avatar routes (`GET/POST /api/avatars`, `GET/PATCH/DELETE /api/avatars/{id}`, `POST /api/avatars/{id}/draw`, `POST /api/avatars/detect`, `POST /api/avatars/{id}/accept`, `GET /avatars/...`) and the `/api/events` websocket. Everything else answers 403. With an access key set, send `Authorization: Bearer <key>` (or `?key=<key>` for media URLs); a wrong or missing key answers 401.

## Security

Unless you turn on sharing, the API listens on 127.0.0.1 only, so nothing on the network can reach it. Shared, other devices get only the routes above, and only with the key if you set one; use a key on any Wi-Fi you don't control. Requests that carry another site's `Origin` are refused, so a web page in your browser cannot start jobs. Any program running as you on this Mac can use it, the same as it could use your files.
