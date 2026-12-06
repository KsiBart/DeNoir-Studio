# Status and handoff

Where DeNoir Studio stands, what is open, and what was learned the hard way. Read this after [AGENTS.md](../AGENTS.md) (rules) and [ARCHITECTURE.md](ARCHITECTURE.md) (every file and folder). Last updated 2026-12-04.

## Build, run, test

```bash
uv sync                                   # Python 3.13 env in .venv (torch, mflux, diffusers, …)
uv run atelier                            # the app in a native window
uv run python -m atelier.app --server     # server only: UI at http://127.0.0.1:7860 (UI work in a browser)
uv run pytest                             # 24 tests, no models needed, ~3 s
./scripts/build_app.sh --install          # dist/DeNoir Studio.app → /Applications (a launcher that runs this checkout)
./scripts/build_icons.sh                  # atelier/ui/brand/logo.svg → marketing/icon-1024.png + build/AppIcon.icns (scripts/apply_brand.sh does all brand files)
./scripts/build_marketing.sh              # needs the --server running and Google Chrome: screenshots + banners
```

The installed app is a launcher pointing at this checkout's `.venv`: after a code change, quit and reopen DeNoir Studio (no rebuild needed unless the icon or Info.plist changed). UI files are served with `Cache-Control: no-cache`, so a reload shows changes.

Data lives outside the repo: Settings → Storage, default `/Volumes/AI/Atelier` when a drive named AI is mounted (models in `models/`, results in `outputs/`). Settings file: `~/Library/Application Support/Atelier/settings.json` (only values the user changed; everything else follows the hardware tier).

## What works (verified on an M5 Ultra, 256 GB)

| Feature | Engine | Measured |
|---|---|---|
| Image, Qwen-Image 2.1 (and Turbo) | mflux / MLX | 1360×768, 40 steps ≈ 34 s warm; ~28 GB loaded |
| Video, LTX-2.5, text and image to video, with sound | diffusers / PyTorch MPS | Quality 5 s at 1280×704 ≈ 53 s; Fast 2 s at 768×512 ≈ 14 s; 66 GB loaded, ~72 GB peak |
| Face swap, FaceFusion 3.9.2 (own venv, content filter on) | subprocess | photo ≈ 20 s; 97 frames at 1280×704 ≈ 5 s on Core ML, ≈ 40 s with Enhance face (CPU) |
| Monitor (graphs + dashboard), Gallery, Models, Settings, tier auto-tuning | | |
| App updates from GitHub releases; model update / new-release checks | | |
| MCP server + REST API for agents (docs/API.md) | | |
| Website (own repo KsiBart/denoir-site, Vercel) | static | live |

## Open items

- **Roadmap** (README): image editing with Qwen-Image 2.1 Edit, SeedVR2 upscaling, more mflux models (FLUX.2/3, Z-Image, Krea 2), LoRA library, signed self-contained DMG.
- **Low-memory mode** ([LOW_MEMORY.md](LOW_MEMORY.md)): every model runs on a 24 GB Mac in simulation (GPU caps and the memory guard set to 24 GB on the M5 Ultra); not yet on a real one.
- **Not exercised end to end:** `video_cpu_offload` (for Macs under 128 GB), image precision 8/4-bit, the Base/Plus tiers on real smaller Macs, the update flow against a real GitHub release (the git fast-forward itself is tested).
- **Warnings to clean up:** FastAPI `on_event` deprecation (move to lifespan), Starlette TestClient httpx deprecation.
- **ComfyUI** is still installed on the author's Mac (`~/ComfyUI-Installs`, models in `~/ComfyUI-Shared`, ~330 GB). DeNoir Studio does not use it. Deleting it is the owner's call.

## Hard-won lessons (read before touching an engine)

1. **Memory can take the whole Mac down.** Apple GPU memory is system RAM and PyTorch's own limit is 1.7× the recommended working set. Every engine calls `engines/memory.py` before loading and before each job (budget = held + free + file cache − 10 % RAM reserve). Keep it that way for any new engine. On 2026-12-03 an uncapped video job caused an out-of-memory crash, and a later kernel panic (display firmware, DCP) followed heavy GPU testing.
2. **Test big GPU jobs with a watchdog.** Run probes as a separate process and kill it if `psutil.virtual_memory().available` falls under ~30 %. Never measure with `memory_pressure`'s "free percentage": it counts reclaimable file cache as used.
3. **diffusers 0.43 float32 traps:** load with `dtype=torch.bfloat16` (the old `torch_dtype=` is ignored when loading from a local folder) and pass `dtype` to `from_pipe`, which otherwise converts the shared weights to float32 in place (66 → 182 GB).
4. **Load models from the local snapshot folder, never the repo id.** Given an id, diffusers downloads the whole repo (LTX: 174 GB). The installer (`models.plan_files`) fetches only what is needed, including only the shards a sharded index references.
5. **LTX-2.5's default transformer is distilled.** Run it unguided on `DISTILLED_SIGMA_VALUES` (two-stage recipe for quality). Do not load the repo's distilled LoRA on it. Metal has no float64: switch the RoPE modules' `double_precision` off after loading.
6. **Metal is asynchronous:** progress callbacks must `torch.mps.synchronize()` or the bar races ahead of the GPU.
7. **Import `atelier` before `huggingface_hub`** in scripts: the package sets `HF_HUB_CACHE` on import; the other order looks in `~/.cache/huggingface` and finds nothing.
8. **Never weaken FaceFusion's content filter** or add features meant for non-consensual imagery of real people (AGENTS.md).

## Licence

PolyForm Noncommercial 1.0.0 for DeNoir Studio's code; each model and FaceFusion under its own licence (NOTICE.md). Qwen-Image 2.1 is research and evaluation only.
