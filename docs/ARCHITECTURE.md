# Architecture

DeNoir Studio is one Python process with three layers. The UI never talks to a model directly; it talks to a small local API, and the API hands work to a single job queue that runs engines.

```
 ┌──────────── native window (pywebview / WebKit) ────────────┐
 │  atelier/ui  — HTML + CSS + ES modules, no build step       │
 └───────────────▲──────────────────────────┬─────────────────┘
                 │ websocket /api/events     │ REST /api/*
 ┌───────────────┴──────────────────────────▼─────────────────┐
 │  atelier/server.py   FastAPI on 127.0.0.1, port 7860+       │
 │  atelier/jobs.py     one worker thread, one job at a time   │
 │  atelier/models.py   catalog + Hugging Face downloader      │
 │  atelier/monitor.py  GPU / RAM / CPU / disk, no sudo        │
 └───────────────┬────────────────────────────────────────────┘
                 │ engines.get(name).run(job, model, progress)
 ┌───────────────▼────────────────────────────────────────────┐
 │  engines/mlx_image.py   mflux (MLX)       Qwen-Image 2.1    │
 │  engines/ltx_video.py   diffusers (MPS)   LTX-2.5           │
 │  engines/facefusion.py  FaceFusion subprocess (own venv)    │
 │  engines/mlx_upscale.py mflux (MLX)       SeedVR2 7B        │
 │  engines/birefnet.py    PyTorch (MPS)     BiRefNet          │
 └────────────────────────────────────────────────────────────┘
```

## Where things live

### Source (this repository)

| Path | What it does |
|---|---|
| `atelier/app.py` | Entry point. Starts the server on a free loopback port, opens the window. `--server` runs the server alone on :7860. |
| `atelier/config.py` | User settings (keys, defaults, allowed values, validation) and the two folders: models and data. Sets `HF_HUB_CACHE` so every download lands in the models folder. |
| `atelier/server.py` | The whole HTTP/websocket API (the list of routes is in its docstring). Validates uploads and requests. |
| `atelier/jobs.py` | `Job` record and `Queue`: submit, cancel, delete, history in `jobs.jsonl`, events to the UI. |
| `atelier/models.py` | `CATALOG` of models, install state, the downloader (keeps only the weight shards a repo's index uses; plain HTTP, not Xet, which hung with no error; a stalled file resumes and retries; progress moves inside big files). |
| `atelier/monitor.py` | Snapshot of machine stats, read once a second by the websocket. |
| `atelier/posters.py` | Poster frames: a video result's first frame as `<name>.poster.jpg` next to it and its length (`params.duration`), made when the job finishes or on the first `GET /api/jobs/{id}/poster` for older videos. The Gallery shows it with a play badge instead of a black tile. `frame()` reads any one frame (the last, or the one at a time) for `POST /api/jobs/{id}/frame` (Video's Continue clip). |
| `atelier/long_video.py` | Long video (up to 90 s): a video longer than the model's `clip_seconds` is one job of joined clips that should read as one shot. `plan()` splits the length into clips (8n + 1 frames) where each later clip repeats the last second of the one before (`engines.overlap`); every clip gets a hidden prompt around the user's (`clip_prompt`: a sound sentence for all, continuation sentences for clips 2..n); each later clip opens on the previous clip's tail (the engine returns its last second of frames and sound latents as an `.npz` with `params.last_frame`, the next clip gets it as `params.tail`), same seed and shape; `join()` drops the repeated second, matches the sound's level and crossfades it (`mix()`). Stop or a failed clip keeps the finished clips with `params.long_note`. Called from `jobs.Queue._long`, one engine run (and memory check) per clip. Study and measurements: [LONG_VIDEO.md](LONG_VIDEO.md), sheets in `docs/long-video/`. |
| `atelier/avatars.py` | Avatars: the store (`<data>/avatars/<id>/`), face embeddings and likeness scores, and the multi-step avatar jobs (references → Qwen-Image edit → FaceFusion lock → score). See [AVATARS.md](AVATARS.md). |
| `atelier/engines/face_embed.py` | ArcFace face embeddings, run with FaceFusion's own Python (its venv has onnxruntime and the models). Also Face Swap's check before a swap (`GET /api/uploads/{name}/faces`: faces in the Face photo and the Target, the box of the face that gets replaced). |
| `atelier/mcp_server.py` | MCP server for agents (`atelier-mcp`): image and video tools over the REST API. See [API.md](API.md). |
| `atelier/prompt_helper.py` | Prompt helper: rewrites a prompt through an OpenAI-compatible chat server (Strata by default, `urllib`, no proxy), with system prompts for Qwen-Image 2.1 and LTX-2.5, answer cleanup, the safety check and the remote / low-memory warnings. See *Prompt helper* below. |
| `atelier/network.py` | Sharing on the local network (off by default): bind address, first free port from 7860, Bonjour announcement (`_atelier._tcp`). |
| (iPhone app) | Moved to its own private repository, KsiBart/DeNoir-Studio-iOS (with its history). It talks to DeNoir Studio only through the REST API below and bundles a copy of `atelier/prompts.json` (refreshed by its `scripts/update-prompts.sh`). |
| `atelier/updates.py` | App updates from GitHub releases: check, and fast-forward + `uv sync` + restart. |
| `atelier/engines/__init__.py` | Engine registry, lazy loading, `output_path()`. |
| `atelier/engines/*.py` | One file per engine. |
| `atelier/engines/stream.py` | Low-memory mode (docs/LOW_MEMORY.md): reads a model's weights from its safetensors files one block at a time while the job runs (MLX for Qwen-Image's text encoder and transformer, PyTorch for LTX-2.5), with the next block read on a thread while the GPU computes. `memory.low_plan` decides when. |
| `atelier/engines/outpaint.py` | Extend: canvas geometry, the padded canvas and mask, the composite that restores the original's pixels (Pillow/numpy only). |
| `atelier/ui/index.html`, `style.css` | Shell and design tokens (colours, radius, fonts at the top of the CSS). |
| `atelier/ui/js/store.js` | App state, API calls, websocket. |
| `atelier/ui/js/ui.js` | DOM helpers: `h()`, drop zones, sliders, lightbox, toast. |
| `atelier/ui/js/kit.js` | The shared UX kit from the "UX rules" board: `button(kind)` (make / primary / secondary / quiet / danger), the ⋯ `moreMenu` with Move to Trash last, `resultToolbar`, `statusLine`, `pill`, `card`, `emptyState`, `missingModel`, `friendlyError` / `errorCard`, `confirmSheet`, `rovingFocus`, the Mac-style video `player`. Round 2 (the R2 rules): `fmt.duration` / `fmt.date` / `fmt.bytes`, `likeness(score)` in words, `didntFinish` / `failedToast` (a short reason for toasts and the queue, and Open <Screen>), `faceLockNote`, `waitingIndex` / `waitingCount`, `stopButton`, `switchRow`, `savedTick`, `closeEsc`; the pink keep tokens are in `style.css`. Every screen builds these from here; styles in the "UX kit" section of `style.css`. |
| `atelier/ui/js/views/*.js` | One file per screen. `studio.js` is the shared create layout; `image.js` is the Image composer (R2 I1: Generate pinned with its why-line, Model / Shape / Images segmented, one *Start from a photo* well: *Edit it* = `edit_image`, *Redraw it* = `image` with *How much changes*); `extend.js` is *Extend…* on image results, a panel docked under the picture in the result toolbar's place (floating only in the lightbox); `enhance.js` is the prompt helper on Image and Video (the Improve prompt button on the Prompt label row, ⌘E, while Settings › Prompt helper is on, and the compare card over the canvas: yours unchanged beside the helper's version with added words underlined; only *Use improved* writes into the box, with Undo; on Video the card sits above the clip, with Camera (Auto first) / Motion (Auto first) / Sound chips sent as `hint` and a *Kept from yours / Dropped* line); `queue.js` is the Queue drawer (from the sidebar job card's "n waiting ›": Stop the running job, drag or ↑ ↓ to reorder the waiting ones, `GET/PUT /api/queue`, cancel one or all; about how long each waits and when all is done, from this Mac's last runs; today's jobs that didn't finish, with Try again); `avatars.js` is Avatars: the cards (a drawing's status line, a draft's photos and likeness in words, *Used in …* opening the Gallery filtered to the avatar) and the avatar sheet (a card's picture or its zoom button: the large picture, the photos it came from, How alike, Add photos, Keep; ← → step through the avatars); `compare.js` is Compare (a run's images side by side, whole: 1–9 keep (pink), Z zooms every image to the same spot at 100 %, ‹ Run n of m › pages through the screen's runs, "Move the other N to Trash" with Undo, `POST /api/jobs/{id}/trash`; from the Gallery and the Image strip's 28 px "Compare n"); `gallery.js` is the Gallery (a pinned toolbar with the day line, Info with the full action set, Quick Look through `ui.lightbox`'s `walk` / `open` / `favourite` options: ← → the Gallery, ↑ ↓ a run, a filmstrip). Under the picture on Image, Video and Face Swap, `studio.js` shows the result toolbar (`kit.resultToolbar`, with *Face not locked · <reason>* from `kit.faceLockLine` when FaceFusion skipped the lock; an avatar's result gets `studio.lockCard` instead: why, Try again, Show log), the progress card (status line, pill, Queue, Stop) and a failed run's error card ("Didn't finish", the reason, Try again, Open Monitor): every screen shows a run that didn't finish as a *Didn't finish* tile and, selected, its card centred on its own frame. Video (`look` hooks in `studio.js`) shows a run without a clip on its own frame: the progress card on it, a run that didn't finish as a *Didn't finish* tile with its error card on that frame, and a video you are not watching as one slim line above the toolbar; its toolbar has *Continue clip* (`POST /api/jobs/{id}/frame`). |
| `atelier/ui/assets/` | App icon (SVG). |
| `Install DeNoir Studio.command` | Double-click installer: `uv sync`, build, copy to /Applications, open. |
| `atelier/engines/mlx_video/` | **Experiment, not wired into the app** ([MLX_VIDEO.md](MLX_VIDEO.md)): LTX-2.5's denoising transformer on MLX (8-/4-bit/mixed, optional block streaming from pre-quantized per-block files), called by the diffusers pipeline in place of the torch transformer. `transformer.py` maps the installed diffusers weights onto ltx-core-mlx's blocks; `blocks.py` streams; `prequant.py` writes the pre-quantized per-layer files (transformer blocks, text encoder layers) once per model and quantization into `<models>/mlx-video/` (manifest, rebuilt when the model changes, disk check, clean-up on failure); `decode.py` runs the video VAE decoder (diffusers' tiling, streamed as uint8 frames), audio VAE decoder + vocoder and latent upsampler on MLX with torch tensors in and out; `text.py` is the Gemma-4 text encoder (streamed layer by layer) and the text connectors, 8-/4-bit, `encode()` loads, runs and frees both before the transformer. `vendor/` holds the MLX model code it uses, copied from ltx-core-mlx (MIT) and mlx-arsenal (Apache-2.0) with their licence files (no git dependency). Benchmarks: `scripts/mlx_video_bench.py`, `mlx_video_run.sh` (guarded GPU run), `mlx_video_compare.py` (PSNR/SSIM/sheet), `mlx_video_decode_check.py` (decoders vs torch), `mlx_video_text_bench.py` (text vs torch). |
| `scripts/` | Build the macOS `.app` (`build_app.sh`), publish a release (`release.sh`), render icons and marketing images. `build_icons.sh --from-png` skips the Chrome render. |
| `marketing/` | Icon renders, banner, screenshots for the README and releases. |
| `tests/` | API and queue tests that run without any model. |

### Data (outside the repository)

Three places, all shown and changeable in **Settings**:

**`server.json`** (next to the settings file): the running server's address, for agents and scripts.

**Settings file**: always `~/Library/Application Support/Atelier/settings.json` on the internal disk, so it survives a folder change or an unplugged drive. Every key, its default and allowed values are in `DEFAULT_SETTINGS` / `CHOICES` in `config.py`.

**Models folder** (Settings → Storage; default `<auto>/models`):

| Path | Contents |
|---|---|
| `hf/` | Hugging Face cache: all model weights. |
| `<id>.installed` | Marker written when a model finished downloading. |
| `engines/facefusion/` | FaceFusion checkout, its `.venv` and its ONNX models (`.assets/`). |

**Data folder** (Settings → Storage; default `<auto>`):

| Path | Contents |
|---|---|
| `outputs/YYYY-MM-DD/` | Results, named `<job id>[-n].png|mp4`; a video's first frame as `<job id>.poster.jpg` (deleted with it). |
| `uploads/` | Files dropped into the app (renamed to random ids). |
| `avatars/<id>/` | One avatar: `avatar.json` (name, description, state, reference file names, mean face embedding) and its reference pictures. |
| `jobs.jsonl` | Job history, one JSON object per line, written when a job is queued and again when it ends (the last line of a job wins). A job still queued or running when the app quits or restarts ends as an error "Stopped: … quit/restarted", never lost. |
| `logs/` | Tracebacks of failed jobs, FaceFusion run logs. |

`<auto>` is `/Volumes/AI/<name>` when a drive named AI is mounted, else `~/Library/Application Support/<name>`, where `<name>` is the brand name from `brand.json`. When the brand changes, the old name goes into `previous_names`: on start (only when no other copy runs) `config.move_previous_folders` renames those folders to the new name and leaves a link at the old path; the DMG setup app does the same for Application Support. `$ATELIER_HOME` overrides everything (settings included) for tests and development. If a chosen folder is missing at launch (drive unplugged), DeNoir Studio starts on the internal disk and shows a warning in Settings. Folder and port changes apply after **Restart now**; DeNoir Studio does not move existing files.

## Settings

| Group | Keys | Used by |
|---|---|---|
| Storage | `models_dir`, `data_dir` | `config.py` at start |
| Performance | `keep_models_loaded` | `engines.get()` |
| | `image_precision` (bf16 / 8 / 4) | `engines/mlx_image.py` (MLX quantization) |
| | `video_cpu_offload` | `engines/ltx_video.py` (diffusers model CPU offload) |
| | `face_swap_execution`, `face_swap_model` | `engines/facefusion.py` CLI flags |
| | `parallel_jobs` (1–3) | `jobs.py` workers |
| App | `theme`, `start_view` | UI (`store.js`, `app.js`) |
| | `port` | `app.py` at start (0 = first free from 7860) |
| Network | `share_on_network` | `app.py` / `network.py` at start: bind address and Bonjour |
| | `access_key` | `server.LanGuard`, read per request |

UI preferences live in this file, not in browser storage: the window's port changes every launch, and browser storage is per port.

Adding a setting: add the key to `DEFAULT_SETTINGS` (and `CHOICES` if it is a list), add it to `RESTART_KEYS` if it only applies at start, read it with `config.settings()[key]` where it is used, and add a control in `ui/js/views/settings.js`.

## How a job runs

1. The UI uploads any input files (`PUT /api/uploads/<name>`) and gets stored names back.
2. `POST /api/jobs {kind, model, params}`: the server checks the model is installed and the uploads exist, then queues it.
3. The worker thread picks it up and calls `engines.get(model.engine).run(job, model, progress)`.
4. The engine calls `progress(fraction, stage)` as it works. Each call is pushed to the UI over the websocket; if the user pressed Cancel, that call raises `Cancelled`, which unwinds the engine.
5. The engine returns output paths; the job is marked done and appended to `jobs.jsonl`.

By default one job runs at a time: the GPU and unified memory are shared, and other jobs wait in the queue. **Settings → Jobs at once** (`parallel_jobs`, 1–3) lets up to three run together, never two on the same engine (a second image job waits for the first). Settings suggests the most this Mac holds: the largest number of engines whose measured peaks (video ~72 GB, image ~46 GB, face swap ~4 GB; `config.ENGINE_PEAK_GB`) fit in RAM minus the macOS reserve. The image engine appends each finished image to `job.outputs` while the run continues, so the UI can show it at once; a cancelled run keeps the images it finished.

**Live preview.** After each denoising step (at most ~3 a second) the image engine turns the model's current guess of the finished image into a quarter-size JPEG without the VAE: the guess comes from two consecutive Euler steps (`latents − σ_next·v`), and a linear map takes the 64 latent channels at each 1/16-scale position to a 4×4 block of RGB pixels (`engines/qwen_preview.npz`, fitted by `scripts/fit_preview.py`; refit if the model or its VAE changes). It costs ~20 ms and lives in `engines.PREVIEWS` until the job ends; `GET /api/jobs/{id}/preview` serves it, and the canvas shows it as the last slide of a running image run. A video in Best mode leaves one picture there too: after the draft pass, the first latent frame goes through the VAE (`ltx_video.draft_preview`, about a second, never fails the job), and the Video screen shows it while the clip is upscaled and refined.

**Edit a photo.** An image job with `params.edit_image` (an upload: *Start from a photo* → *Edit it* on the Image screen, `edit_path` in the MCP tool) runs mflux's Qwen-Image 2.1 edit pipeline (`QwenImage21Edit`) in `engines/mlx_image.py` instead of text to image: the prompt is an instruction and the rest of the photo is kept. It uses the same installed weights (Qwen-Image 2.1 or Turbo are one model for generation and editing, under the Qwen Research License, see NOTICE.md), so there is no extra download. The edit pipeline is a separate model object with the vision tower, so the engine keeps one of the two loaded and swaps on a mode change (a reload from disk, not twice the memory). Output: the photo's aspect ratio at ~1 MP (`EDIT_RESOLUTION`), `width`/`height` overwritten with the real size; HEIC uploads become PNG at upload (macOS `sips`), so every engine and the Original shape read them. The UI marks these results *Edited* in the strip and the Gallery.

**Original shape.** A video or image to image job with `params.shape: "original"` keeps its start image's aspect ratio: `server._create_job` reads the picture's size (EXIF rotation included) and sets `width`/`height` with `engines.fit` at the model's default pixel count, on the engine's grid (`engines.GRID`, which the engines' `_snap` use too). The UI offers it as the *Original* shape chip when a start image is set and shows the same size before you generate (`fit` in `views/studio.js`, a copy of the rule).

**Avatars.** A job of kind `avatar`, or an image or video job with `params.avatar`, runs several engines in turn: `jobs.Queue._run` hands `avatars.run` a `step(engine, model, params, progress, outputs)` that runs one engine the usual way (memory wait, the engine's own thread, Cancel, the out-of-memory retry). `Queue._using` records which engine a job's current step uses, so the scheduler and `unload_idle` never treat it as idle. Internal step params start with `_` (`_refs`: an avatar's reference paths for the edit pipeline; `_index`: output file numbering); the server refuses such keys from clients. The FaceFusion lock writes the swapped file over the generated one (the raw file is removed), so `job.outputs` only ever lists locked results. Full design and measurements: [AVATARS.md](AVATARS.md).

**Extend (outpaint).** An image job with `params.image` and `params.extend` (`{"shape": "16:9"|…|"margin"}`) runs the same Qwen-Image 2.1 edit pipeline as *Edit a photo*, with mflux's own mask (`mask_image`: white = paint; masked latents follow the source each step and unmasked pixels are composited back). `engines/outpaint.py` computes the canvas around the picture at its own pixel scale, builds a ~1 MP padded canvas (white borders, the instruction asks to fill them; the optional prompt says what goes there) with a mask that fades a little into the original (≥ one 16 px latent tile) so the model blends across the seam, then scales the painted canvas up to full size and pastes the original's own pixels back over the centre, blended only in a band of 2 % of its shorter side. **Up to three tries** (`outpaint.TRIES`), progress "Try 1 of 3": each try is checked (`outpaint.check`, at 512 px) and the first that passes is kept. The check fails a try whose new area stayed white or textureless (more than the original), holds a near or mirrored copy of the original (correlation > 0.85 with any window of the original or its mirror), changes colour across the seam more than the picture changes just inside it (an off-white border), or, when the original has faces, has more faces (FaceFusion's detector, `avatars.embed`, when installed). Try 1 runs unguided (~42 s); tries 2–3 use true guidance 4 with a negative prompt against borders (~84 s), because the edit model often keeps the border of a plain studio backdrop. If no try passes, the best-scoring one is kept and `params.extend_note` says why (shown in the result details); `params.extend_tries` and `seed` record the try used, and each verdict goes to the app log. Cancel works during a try (each step) and between tries. Measured on an M5 Ultra, 40 steps: landscape → 9:16 passed on the first try 6 of 6 (~45 s a job); a studio portrait → 16:9 failed try 1 and passed try 2 in 3 of 3 (~131 s); ~96 % of the original's pixels come back exactly (the rest is the seam band). A faint line can remain at the seam. No second model: FLUX Fill is non-commercial and the Qwen-Image 2.1 inpainting ControlNet (alibaba-pai Fun ControlNet-Union) is under the Qwen Research License (non-commercial). Results carry the badge *Extended*; *Extend…* on any image result picks the shape.

**Upscale.** `engines/mlx_upscale.py` runs SeedVR2 7B through mflux (one diffusion step, tiled decode) on an upload, usually a result copied with `POST /api/jobs/{id}/use`. Jobs have `kind: "upscale"`, params `image` and `scale` (2 or 4); the output's long side is capped at 4096 px (the factor is lowered, `scale_used` records it). The UI files upscale jobs under the Image screen (`screenOf` in `store.js`).

**Remove background.** `engines/birefnet.py` runs BiRefNet (ZhengPeng7/BiRefNet, MIT, 0.44 GB) with PyTorch on MPS. Jobs have `kind: "remove_background"`, param `image` (an upload). The network sees the picture at 1024×1024 (its training size); the mask is scaled back to the picture's own size and becomes the alpha channel of a full-resolution PNG (a 4K picture stays 4K, only the mask edge is interpolated). The network is vendored in `engines/birefnet_arch.py` (trimmed to the released weights' configuration), so no downloaded code runs and no timm/kornia/einops are needed (it loads `model.safetensors` by the installed commit: the installer writes no `refs/main`); the installer fetches only `model.safetensors` and `config.json`. The UI shows these results on a checkerboard (`.cutout` in `style.css`) with the badge *Background removed*, filed under the Image screen. Measured on an M5 Ultra: ~4 s for the first picture (model load), then 0.6 s at 1024², 0.8 s at 2048², 1.0 s at 3840×2160; peak ~9.4 GB.

**Example prompts.** `atelier/prompts.json` lists ready-made prompts per screen (`image`, `video`): each has a `label`, a `prompt`, an optional `negative_prompt` and `params` (any of the screen's settings: `width`, `height`, `count`, `steps`, `seconds`, `fast`, …). Your own file, `<settings folder>/prompts.json` (Settings → Appearance → Example prompts → Show in Finder), has the same shape; its entries come first and survive updates. `GET /api/prompts` merges both, skips invalid entries, and reports a broken file in `error` instead of failing. The Mac shows them as **Try** chips under the prompt (four, then *More…*), the iPhone in its Examples menu (it also ships a copy for offline mode, so a change here reaches it on its next release). `styles` in the same file are the Image screen's **Style** chips (Cinematic, Studio, Film, Illustration): one at a time, the suffix is appended to the prompt sent and `params.style` records the label, so the Recent list and *Reuse* show your own words (`plainPrompt` in `views/studio.js`). Under Generate, **Recent prompts** lists the screen's last three prompts and **Presets ▾** saves and applies named presets, kept under `presets` in your prompts file (`POST`/`DELETE /api/prompts/presets`).

**Prompt helper** (`atelier/prompt_helper.py`, Settings → Prompt helper, off by default). An external language model on an OpenAI-compatible server (the owner's Strata at `http://127.0.0.1:47831/v1`; LM Studio, llama.cpp and Ollama's `/v1` speak the same) rewrites a prompt for a better picture or clip. `POST /api/prompts/enhance {kind, prompt, hint?}` (hint: Video's Camera / Motion / Sound chips, one line added to the system prompt, `prompt_helper.HINTS`) asks the configured model (`prompt_helper_model`, or the first one `GET /v1/models` lists; none listed: asked without a model, so a server that loads on demand still answers) with the system prompt for the kind: Qwen-Image 2.1 (keep subject and intent, add materials, light, lens, and the anatomy and text cues that avoid bad hands, eyes and lettering) or LTX-2.5 (one continuous shot in time order: action, movement, look, camera, light, sound; nothing that can't happen in a few seconds). The answer is cleaned (`<think>` blocks, "Here is…", quotes, markdown), cut at a sentence end at 160 / 150 words, and refused (422) when `safety.blocked` flags it; a blocked prompt is never sent. The answer comes back beside the owner's text, which the server never changes; the UI (`views/enhance.js`, design: canvas, *Proposed v2 · Prompt helper*) shows it in a compare card and writes it into the box only on *Use enhanced*, with Undo. The card is picked from the error's `state`, never the status code. Settings › Prompt helper has the switch, the address (a remote one shows a warning), Test connection (`GET /api/prompts/helper`), the model, the wait and the memory row. Only the prompt goes out, to that address only, never through a system proxy; a non-loopback address is allowed (the owner's choice) and every answer carries a "Remote helper" warning. For a helper on this Mac the answer warns when less than 32 GB is free after the memory reserve (`LOW_MEMORY`, `memory.RESERVE`), since its model shares RAM with the image and video models. The app never loads or unloads a model in the helper: an empty model list is reported as "no model loaded". Both routes run off the event loop and are Mac-only (not in `_lan_allowed`). Live on 2026-12-05 (Strata, model `iq3_s`): 6.5 s for an image prompt (8 → 144 words) and 4.5 s for a video prompt (9 → 104 words) on a LAN Mac, 3.4 s on this Mac.

**Example inputs** live in `atelier/ui/assets/samples/` (listed in `index.json`, each tagged `face`, `target` or `start`), all generated with DeNoir Studio and showing fictional people. `POST /api/samples/<file>` copies one into `uploads/`, so jobs still only read uploads.

## Memory

With `keep_models_loaded` on (the default), an engine keeps its weights after a job so the next one starts at once. Measured on an M5 Ultra: Qwen-Image 2.1 holds ~30 GB in bf16 after a job (~46 GB peak). Turn the setting off on smaller Macs: then a different engine unloads the previous one first. **Memory cap** (`atelier/engines/memory.py`, both engines). Before every model load and every job: budget = what the engine holds + free RAM + reclaimable file cache − a reserve of 10 % of RAM (≥16 GB, ≤ a quarter of RAM: 6 GB on a 24 GB Mac) that always stays with macOS, the display and other apps; never above the GPU working set (`iogpu.wired_limit_mb`). No fixed percentage, so a big Mac can use nearly all of its memory, and an oversized job fails with "Not enough memory" instead of taking the Mac down (it did once, 2026-12-03). PyTorch gets it through `set_per_process_memory_fraction`, MLX through `mx.set_memory_limit`. **Waiting for room** (`jobs.Queue._wait_for_memory`, numbers in `memory.need` / `memory.shortfall`). Before an engine that holds nothing loads its model, the job compares the model's measured peak (`Model.peak_gb`: Qwen-Image 48 plus 13 per output megapixel above the first for text to image (the image engine holds MLX's buffer cache to 4 GB, `mlx_image.CACHE_GB`: uncapped the cache added up to 59 GB at the VAE decode, footprint 92 GB for Extend and 126 GB at 2048², with no speed gain), LTX-2.5 72 at 5 s plus 2.8 per second of clip above that (`Model.gb_per_s`, `engines.clip_seconds`: a long video's clips each by their own length), SeedVR2 46 plus 16 per output megapixel above the first (`Model.gb_per_mp`; the upscaler holds MLX's buffer cache to that need, which uncapped took 74–114 GB at any size), BiRefNet 10, FaceFusion 4; capped at half the RAM minus the reserve on smaller Macs, below 64 GB at the RAM minus twice the reserve; in low-memory mode the plan's own peak from `Model.low_plans`, see [LOW_MEMORY.md](LOW_MEMORY.md)) with what macOS can hand out (`psutil` available minus the reserve). If it does not fit, this copy first unloads its idle models, then the job waits with a stage like "Waiting for memory · 40 GB needed, 22 GB free (another copy of DeNoir Studio is using 75 GB) · swap 24 GB in use" (other copies are `-m atelier.app` processes, `config.other_copies`, measured by physical footprint), re-checks every 3 s, can be cancelled, and fails after 10 minutes with the same numbers. On 2026-12-04 copies loading models side by side (~137 GB with swap at 24 GB) ran macOS out of application memory.

**Video (LTX-2.5).** The repo's default transformer is the distilled model: it runs on fixed sigma schedules, unguided, as the model card says. Quality = two stages (8 sigmas at half size, ×2 latent upsample, 3-sigma refine); Fast = one 8-sigma pass at full size. Do not add the repo's distilled LoRA (it is for the full SFT transformer and wrecks the output). Two diffusers 0.43 traps: load with `dtype=` (not `torch_dtype=`) and call `from_pipe(..., dtype=torch.bfloat16)`, or the weights silently become float32 (66 → 182 GB). The decoder works in tiles. Measured on an M5 Ultra: 66 GB loaded, ~72 GB peak; 5 s at 1280×704 in Quality ≈ 53 s.

Monitor's Memory card has one row per loaded engine (`engines.loaded()`, read from MLX / torch without importing them): the model it holds, its GB, how long it has been idle and **Unload · frees N GB** (disabled with the reason in words while a job uses it). A job whose model cannot load yet (`jobs._wait_for_memory`, stage "Waiting for memory · N GB needed, M GB free") shows as an amber *Waiting for memory* card on top of Monitor with how much more it needs, how long it has waited of the 10 minutes, and Unload for the largest idle engine; the sidebar job card turns amber with *Free memory ›*.

**Model downloads from anywhere.** `views/models.js` follows downloads for the whole window (`downloads()`): while any runs, the sidebar shows a download card (count, %, time left, *Models ›*) above the job card and Models gets a progress ring; the Models drive bar says *Installing N · X of Y GB · time left* with *Pause all*; a model that lands shows *Ready* with *Open <Screen>* on its row for 10 minutes and a *<Model> is ready* toast on whatever screen is open. Installed rows show only *In memory · N GB* (the engine holding it, from the last job that ran on that engine) and *used 2 h ago*; *Remove from Mac…* names the waiting and running jobs that use the model and stops them first (the server refuses a removal while a job uses it).

## Adding an engine

1. Create `atelier/engines/<name>.py` with a class `Engine` that has `run(job, model, progress) -> list[Path]` and `unload()`. Write outputs with `engines.output_path(job, suffix, index)`.
2. Register it in `ENGINES` in `atelier/engines/__init__.py`.
3. Add `Model(...)` entries to `CATALOG` in `atelier/models.py` with `engine="<name>"`, a `kind`, the Hugging Face `repo` and UI `defaults`.
4. If it is a new `kind`, add a view in `atelier/ui/js/views/` and a nav link in `index.html`.

## Security

* The server binds to `127.0.0.1` unless **Share on local network** is on (off by default). Then other devices pass `LanGuard` in `server.py`: generate, watch, list, open and delete results only (`_lan_allowed`), never settings, updates, the Hugging Face sign-in or Finder actions, and only with the access key when one is set (`Authorization: Bearer` or `?key=`, compared in constant time). Requests from this Mac never need the key.
* Upload names are replaced by random ids; job params can only point at files inside `uploads/`.
* Requests carrying another site's `Origin` header are refused (a web page cannot drive the API); agents and scripts send none.
* No telemetry. The only network traffic is model downloads you start from the Models screen.
* FaceFusion runs unmodified, including its content filter.

## Loading models and staying responsive

Before an engine maps a model's weights it reads them once in big sequential chunks (`engines.read_ahead`): from a USB drive that is about 3× faster than memory-mapped page faults (LTX-2.5: ~75 s instead of ~4 min), the job shows "Loading model · N of M GB", and Cancel works during the load. The server never touches the disk on its event loop (`create_job` and uploads use `asyncio.to_thread`), and the Monitor never calls into torch's MPS counters (they wait for the engine's GPU work): engines report their memory in `engines.MEMORY`. Every live connection (/api/events) starts with the full job list, sent after the server starts listening, so a (re)connecting window is current without a GET racing the live events; ten seconds of silence (sleep, Wi-Fi change) makes the window reconnect; a deleted job reaches every window as `{"type": "deleted"}`; a submitted job shows at once from the POST answer.

The engines run on threads of the server's own process, so they share its GIL: an engine call that holds the GIL in one long C call freezes every request and the websocket for that long. Torch's `.to("mps")`, lazy `from_pretrained`, `synchronize()`, `.item()`/`.cpu()` and MLX's `eval`/`load` release it; `torch.mps.empty_cache()` does not, and it waits for all queued GPU work and frees every cached buffer in one go. So engines call `memory.empty_torch_cache()` (synchronize first) and free big models with `memory.free_torch_modules()` (a few GB per call). Measured on a default Quality LTX-2.5 job (2026-12-05): longest GIL hold 0.17 s, unload ≤ 0.04 s per call; `tests/test_gil.py` keeps it under 0.3 s. To find a new stall, run the engine on a thread while another thread times `time.sleep(0.005)`, with `faulthandler.dump_traceback_later` re-armed every tick to dump the stuck stack.

A job that runs out of memory while another engine's model sits idle in memory (`keep_models_loaded`) frees the idle models (`engines.unload_idle`) and runs once more, instead of failing (Qwen-Image kept after an image left LTX-2.5 46 GB short, 2026-12-04).

## Logs and crashes

`atelier/crashlog.py`, started first thing in `app.main`. `logs/app-YYYY-MM-DD.log` (14 days) has runs, jobs (model, size, time, result) and memory every 5 s while a job runs, plus any Python error from any thread; no prompts. `logs/crash.log` gets every thread's stack on a hard crash (faulthandler). `logs/running.json` exists only while the app runs: if it is still there at the next start (and its process is gone), the last run died; the UI shows a banner (`GET /api/crash`, `POST /api/crash/dismiss`) and the job that was running is recorded as failed. A clean quit, SIGTERM and Restart remove the marker.

## Brand

Sexual content involving minors is blocked in every build, whatever the switches say: `atelier/safety.py` checks every job's prompt, avatar name and description, and refuses with 400 (a word-level floor, not a full filter).

Features Apple restricts on the App Store (face swap, face lock, no content filter) have one switch each in `atelier/ui/brand/features.json`, shared with the iPhone build: the Mac hides and refuses a feature that is off (`config.FEATURES`, `/api/info` `features`). All are on until a build goes to App Store review.

The product name, short name, repository, website and logo live only in `atelier/ui/brand/` (`brand.json`, `logo.svg` and `logo-small.svg`, the small-size master with fewer, larger dots used wherever the logo shows at 64 px or less: sidebar, About, favicon, DMG header, the 16 and 32 px app icon sizes). The Python code reads them through `config.BRAND` / `config.DISPLAY_NAME`, the UI through `brand/brand.json`; `tests/test_brand.py` fails if the name is typed anywhere else under `atelier/`. After changing the logo, `scripts/apply_brand.sh` regenerates the app icon (on Apple's macOS grid: an 824 px body with a shadow; the iPhone app keeps the full-bleed tile), the Dock icon, `marketing/icon-{16,32,64,1024}.png` and the DMG background. Folders, log names, the executable and the bundle id (`bundle_id`) follow the brand too. The old name **Atelier** stays only inside: the Python package, `ATELIER_HOME` and Bonjour (`_atelier._tcp`), so the iPhone app keeps finding Macs. The website lives in its own repository, KsiBart/denoir-site.

## Updates

**The app.** `atelier/updates.py` asks GitHub for the latest release of `KsiBart/DeNoir-Studio` on launch and every 6 hours (Settings → Updates; off with `check_updates`). A release is newer when its tag `vX.Y.Z` is above the version in `pyproject.toml`. **Update** runs `git fetch --tags`, `git merge --ff-only <tag>`, `uv sync --frozen`, rebuilds the launcher app (`scripts/build_app.sh`, with `--install` when an app in /Applications runs this checkout, so a new icon or name arrives too), then restarts. Each copy follows its own repository's releases (`REPO` in `updates.py`). It refuses a checkout with local edits or commits the release lacks, so a developer's working copy is never overwritten.

**Models.** `models.check_updates()` runs every 12 hours (`check_model_updates`):
* installed weights: the Hugging Face commit recorded in `<models>/<id>.installed` vs the repo's current commit; **Update** downloads the new commit and deletes the old revision's files;
* new base models: `WATCH` in `models.py` lists each publisher with a name pattern (LoRAs and helper repos don't match); anything newer than the catalog's models is listed under "New from publishers". Running it needs engine support, so it arrives with an app release;
* FaceFusion: its latest GitHub release vs the pinned `VERSION` in `engines/facefusion.py`.
Results are cached in `~/Library/Application Support/Atelier/model-updates.json`.

## Releasing

`scripts/release.sh <patch|minor|major>` is a dry run: it checks main is clean and pushed, runs the tests and lists the commits since the last tag. With `--publish NOTES.md` it bumps `version` in `pyproject.toml`, runs `uv lock`, commits, tags `vX.Y.Z`, pushes and creates the GitHub release with those notes (shown to users in Settings → Updates). patch = fixes, minor = new features, major = breaking change. Every DeNoir Studio that checks for updates offers it within 6 hours. Agents: the `atelier-release` skill (Claude Code and Strata) asks the bump, drafts the notes and publishes only on the owner's yes. If FaceFusion moved, bump `VERSION` in `engines/facefusion.py` first.
