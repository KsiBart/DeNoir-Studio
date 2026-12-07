<p align="center">
  <img src="marketing/icon-1024.png" width="128" alt="DeNoir Studio icon">
</p>

<h1 align="center">DeNoir Studio</h1>

<p align="center">
  <b>The best open image and video models, running natively on your Mac.</b><br>
  Text to image · Text and image to video with sound · Face swap · Live hardware monitor<br>
  100% local. No accounts, no subscriptions, no cloud, no telemetry.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon-black?logo=apple" alt="Apple Silicon">
  <img src="https://img.shields.io/badge/license-PolyForm%20Noncommercial-555" alt="PolyForm Noncommercial">
  <img src="https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13">
  <img src="https://img.shields.io/badge/engine-MLX%20%2B%20Metal-ec4899" alt="MLX + Metal">
</p>

<p align="center">
  <img src="marketing/banner.png" alt="DeNoir Studio screenshot" width="900">
</p>

## Why DeNoir Studio

DeNoir Studio is a simple app for the **current** generation of open image and video models, built for Apple Silicon from the ground up:

* **Tuned for your Mac, from 16 GB up.** DeNoir Studio reads your chip and memory and picks the best quality your Mac can run. On smaller Macs, low-memory mode reads each big model from the drive while it runs, so every model works on 16 and 24 GB Macs, only slower. Change anything in Settings; one click goes back to the recommendation.
* **Native speed.** Images run on [MLX](https://github.com/ml-explore/mlx) through [mflux](https://github.com/filipstrand/mflux), Apple's own ML framework. Video runs on PyTorch Metal, and on Macs with less memory on an MLX port of LTX-2.5 built on [ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx). No node graphs, no Python to touch.
* **Top models.** Qwen-Image 2.1 (sharp text, photoreal, long prompts), LTX-2.5 (realistic video with sound), FaceFusion 3.9 (face swap for photos and video).
* **Your prompt goes straight to the model.** No cloud filter in between. Everything stays on your disk.
* **A real monitor.** GPU load, GPU memory, RAM, CPU and the job queue, live, so you can see what your Mac is doing.
* **Updates itself.** New DeNoir Studio releases install from Settings with one click; the Models screen tells you when a publisher updates weights or releases a new model.
* **Agents welcome.** An MCP server and a small REST API let Claude Code, Codex or your own scripts generate images and video, with every job showing up live in the app ([docs/API.md](docs/API.md)).
* **Made to be changed.** Small, documented codebase: one file per engine, models are data, the UI is plain HTML/JS without a build step.

## Features

| | |
|---|---|
| **Image** | Text to image, image to image, 1–8 images per run, aspect presets up to 2K, seed, steps, guidance, negative prompt |
| **Video** | Text to video and image to video, with generated sound, clips up to 15 s and long videos up to 1 min 30 s joined from clips that keep the same face, look and sound. The prompt is optional with a start image. 16:9 / 9:16 / 1:1 / the photo's own shape. Quality (two-stage) or Fast: 5 s of 1280×704 in about a minute on an M5 Ultra |
| **Upscale** | ×2 or ×4 on any image result with SeedVR2 7B: real added detail, up to 4096 px (in tiles on 16–36 GB Macs) |
| **Remove background** | On any image result with BiRefNet: a transparent PNG at full size, hair included |
| **Face Swap** | Swap a face into a photo or a whole video, optional face enhancer |
| **Example prompts** | An Examples menu above the prompt on Image and Video; add your own in a JSON file (Settings → Appearance → Example prompts) |
| **Gallery** | Every result with its prompt and settings; click one to open it with its prompt and settings filled in, ready to tweak and run again; hover for a Download button (save anywhere, Downloads first) |
| **Models** | One-click install from Hugging Face, progress, licences, stored on the drive you choose |
| **Monitor** | Two layouts: live graphs, or a dashboard with gauges, a unified-memory breakdown, loaded models (with Unload) and a job timeline |
| **iPhone app** | Native SwiftUI app: finds every DeNoir Studio on your Wi-Fi, generates images and video, browses, saves and deletes results, shows the monitor, and can make images on the phone itself (offline mode). Turn on Settings → Network → Share on local network. It lives in its own private repository, KsiBart/DeNoir-Studio-iOS |
| **Agents & API** | MCP tools `generate_image`, `generate_video`, `list_models`; REST API with wait-for-result ([docs/API.md](docs/API.md)) |
| **Settings** | Models and data folders, keep models loaded, image precision (bf16 / 8-bit / 4-bit), low-memory mode (Auto · On · Off), face swap model and device, Hugging Face sign-in, theme, start screen, port |

## Screenshots

| | |
|---|---|
| ![Image: text to image with Qwen-Image 2.1](marketing/screen-image.png) | ![Face Swap: a face moved onto a street photo](marketing/screen-faceswap.png) |
| **Image**: write a prompt, pick a shape, generate | **Face Swap**: drop a face and a photo or video |
| ![Video: text or start image to video with sound](marketing/screen-video.png) | ![Gallery of every result](marketing/screen-gallery.png) |
| **Video**: clips with sound, from text or an image | **Gallery**: every result with its settings |
| ![Monitor dashboard with gauges, memory and jobs](marketing/screen-monitor-dashboard.png) | ![Monitor graphs](marketing/screen-monitor-graphs.png) |
| **Monitor · Dashboard**: memory, loaded models, jobs | **Monitor · Graphs**: three minutes of live history |
| ![Settings with automatic hardware tuning](marketing/screen-settings.png) | ![Models screen with one-click installs](marketing/screen-models.png) |
| **Settings**: tuned for your Mac, all of it changeable | **Models**: install from the publisher in one click |

All people in these screenshots are fictional and were generated with DeNoir Studio.

## Requirements

* Mac with Apple Silicon and **16 GB unified memory or more**. Full speed needs **64 GB** for Qwen-Image 2.1 and **128 GB** for LTX-2.5 video; smaller Macs run every model in low-memory mode, slower ([docs/LOW_MEMORY.md](docs/LOW_MEMORY.md)):
  * 24 GB: everything, including 15 s clips and long videos.
  * 16 GB: images, Edit, Extend and Upscale; video clips up to about 11 s, longer videos joined from short clips.
  * Measured with simulated memory limits on a large Mac; not yet run on a real 16 or 24 GB Mac.
* Face swap runs on any Apple Silicon Mac.
* macOS 14 Sonoma or newer.
* Disk: ~35 GB for the image model, ~62 GB for the video model (plus ~30 GB of prepared files the first time video runs in low-memory mode), ~2 GB for face swap.
* [uv](https://docs.astral.sh/uv/) and git.

## Install

Download **DeNoir-Studio.dmg** from the [latest release](https://github.com/KsiBart/DeNoir-Studio/releases/latest), open it and drag DeNoir Studio to Applications. On first launch it downloads Python and the engines (a few GB, once). The app is signed and notarized by Apple, so it opens without warnings.

From source instead:

```bash
git clone https://github.com/KsiBart/DeNoir-Studio.git ~/DeNoir-Studio
```

Then double-click **`Install DeNoir Studio.command`** in that folder. It sets up Python, puts **DeNoir Studio** in Applications and opens it. Go to **Models** and install what you want.

Updates install from inside the app: **Settings → Updates** shows each new release and installs it with one click (code, packages and the app itself), then restarts.

LTX-2.5 is a gated model: accept its licence on [its Hugging Face page](https://huggingface.co/Lightricks/LTX-2.5-Diffusers), then sign in under **Settings → Hugging Face** with a read token.

### Where your files go

Pick both folders in **Settings → Storage**:

* **Models folder**: weights and engines, tens to hundreds of GB. Put it on your fastest drive.
* **Data folder**: results (`outputs/<date>/`), history and logs.

By default both go to `/Volumes/AI/DeNoir Studio` if a drive named **AI** is mounted, otherwise `~/Library/Application Support/DeNoir Studio`. Nothing is uploaded anywhere. A copy of DeNoir Studio built under another name keeps its own results and settings and shares the models.

## Run from source

```bash
uv sync
uv run atelier                              # native window
uv run python -m atelier.app --server       # or: server only, UI at http://127.0.0.1:7860
uv run pytest                               # tests (no models needed)
```

## How it works

```
Native window (WebKit)  →  local API on 127.0.0.1  →  one job queue  →  engines
  atelier/ui                 atelier/server.py          atelier/jobs.py     mlx_image · ltx_video (+ mlx_video) · facefusion
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for every file and folder, how a job runs, and how to add a model or an engine in a few lines.

## Responsible use

DeNoir Studio gives you uncensored local models. FaceFusion's own content filter stays on, and face swap is meant for your own face, people who agreed, or fictional characters. Do not use it to deceive, harass, or make sexual or defamatory content of real people. You are responsible for what you make and for following each model's licence.

## Roadmap

- [x] Edit your own photo, Extend, and remove the background (Qwen-Image 2.1 edit, BiRefNet)
- [x] SeedVR2 upscaling for images
- [x] Signed and notarized DMG (Python and the engines install on first launch)
- [x] Low-memory mode: every model on 16 and 24 GB Macs (MLX video, tiled upscale)
- [ ] Confirm low-memory mode on a real 16 GB and 24 GB Mac
- [ ] SeedVR2 upscaling for video
- [ ] More image models from mflux: FLUX.2, FLUX.3, Z-Image, Krea 2
- [ ] LoRA library

## Contributing

Pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md); AI agents read [AGENTS.md](AGENTS.md).

## Credits

Built on [mflux](https://github.com/filipstrand/mflux) and [MLX](https://github.com/ml-explore/mlx), [ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx) (MIT, vendored), [🤗 diffusers](https://github.com/huggingface/diffusers), [FaceFusion](https://github.com/facefusion/facefusion), [FastAPI](https://fastapi.tiangolo.com) and [pywebview](https://pywebview.flowrl.com). Models by Qwen (Alibaba) and Lightricks.

## License

DeNoir Studio is **source-available for non-commercial use** under the [PolyForm Noncommercial License 1.0.0](LICENSE.md): free for personal projects, research, education and non-profits; not for commercial use.

This matches the models it runs. Qwen-Image 2.1 is under the Qwen Research License (research and evaluation only). LTX-2.5 and FaceFusion have their own terms. DeNoir Studio ships no weights: you download each model from its publisher and must follow its licence. The strictest licence involved decides what you may do with a result. See [NOTICE.md](NOTICE.md) for every licence and attribution.

DeNoir Studio is an independent project, not affiliated with or endorsed by any model publisher.
