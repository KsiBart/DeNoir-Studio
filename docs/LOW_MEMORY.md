# Low-memory mode

How DeNoir Studio runs its big models on a Mac with little memory (24 GB, also 16 and 32 GB): slower, the way a
local LLM server reads model weights from the drive. Study and implementation of 2026-12-06 (owner approved the
study the same day). Code: `engines/stream.py`, `engines/memory.py` (`low_plan`, `need`, `reserve`), the
`low_plans` / `seconds` / `drive_gb` fields of `models.Model`, and the low-memory branches of `mlx_image.py`,
`ltx_video.py` and `mlx_upscale.py`.

## What the client sees

- **Settings → Performance → Memory → Low-memory mode: Auto · On · Off** (default Auto). The hint names the
  installed models that use it on this Mac right now ("In use now: Qwen-Image 2.1, LTX-2.5").
- **Auto** turns it on per model and job when the full path does not fit: the model's full peak (`Model.peak_gb`
  plus `gb_per_mp` above 1 MP) is more than one job may hold on this Mac (`memory.usable`: the GPU working set, 2/3
  of the RAM up to 36 GB and 3/4 above, or `iogpu.wired_limit_mb`; never more than the RAM minus the reserve).
  On a 256 GB or 128 GB Mac nothing changes. On 64 GB only video uses it; on 48 GB and below every big model does.
- **The time line under Generate** says "about 2 min on this Mac · low-memory mode". Its first guess (before this
  Mac has run the model) comes from the server (`estimate_s` in `/api/models`): the time measured on the reference
  Mac for that mode, scaled by GPU cores, plus the bytes read from the drive at 3 GB/s. After the first run it uses
  this Mac's own runs, counting only runs in the same mode (`params.low_memory`, set by the engine on every
  low-memory job).
- Results are the same pictures and clips: streamed weights give the full-precision result (video frames
  bit-identical, images 44 dB because of the tiled decode); 8-bit gives the same picture with tiny differences.
- **Upscale on 16–36 GB Macs** ([URGENT] for the owner's review, 2026-12-07): ×2 and ×4 of a 1024² picture now
  give the size asked for (badge *Upscaled ×2*, not ×1.43 on 16 GB or ×1.75 on 24 GB), through the `tiled` plan,
  slower (about 1.5× the full path's time on the same Mac; ×4 of a 1024² picture ~4 min on the M5 Ultra). The
  progress line counts tiles ("Encoding the picture · tile 12 of 441", "Upscaling · tile 3 of 25", "Decoding the
  picture · tile 200 of 441") and Cancel stops within a tile (under a second). 48 GB and up: unchanged from main
  for these pictures (64 GB: ×4 still lowered to about ×2.8, fast); there only ×2 of a picture too big for 4-bit at
  ×2 goes tiled (table below).
- **The memory reserve on small Macs** (main function, [URGENT] for the owner's review): `RESERVE` was
  max(16 GB, 10 % of RAM), which left a 24 GB Mac 8 GB for any job. It is now also at most a quarter of the RAM
  (24 GB Mac: 6 GB kept for macOS, 18 GB for jobs; 16 GB Mac: 4 GB). 64 GB and up: unchanged. Below 64 GB the
  memory wait is capped at the RAM minus twice the reserve (was half the RAM minus the reserve, 0 on 24 GB).

## How it works

Three steps, cheapest first, chosen per model by `memory.low_plan` from `Model.low_plans` (best quality first,
the first that fits the Mac wins, else the smallest):

1. **Staged**: a part that runs once per prompt (text encoder) is never resident during the steps.
2. **Quantized**: the denoiser in 8-bit (or 4-bit) where that keeps the picture (MLX `quantize`, on load, no
   download).
3. **Streamed** (`engines/stream.py`): a model built without weights; each transformer block / text-encoder layer
   is read from the model's own safetensors files right before it runs and dropped right after, so one block
   (0.4–0.8 GB) is in memory instead of the whole model. A thread reads the next block while the GPU computes. No
   extra files, no download, no conversion. Reads go through the page cache: a Mac with room keeps the weights in
   RAM, a small one reads them from the drive each step. The text encoder is always streamed in low-memory mode
   (it runs once per prompt, so it costs one read of its weights per new prompt).

Plus a tiled VAE decode for images (the 1 MP decode took ~7 GB more in one piece) and a 1 GB MLX cache.

4. **Tiled** (SeedVR2 only, `mlx_upscale.TiledDiT`): the DiT runs on overlapping tiles of the latent, each the
   size of a 1 MP output (128 latents, 32 shared with each neighbour, blended with a ramp), and the VAE on 256 px
   tiles instead of 512. The peak then barely grows with the picture ("SeedVR2 on 16 GB" below).

| Model | Plans (best first) | Picked on 24 GB | 16 GB |
|---|---|---|---|
| Qwen-Image 2.1, Turbo | `q8` (text encoder streamed, transformer 8-bit) · `stream` (both streamed, bf16) | q8; edits stream | stream |
| LTX-2.5 | `mlx-q8` (since 2026-12-07, [MLX_VIDEO.md](MLX_VIDEO.md): MLX text encoder, 8-bit transformer streamed from files prepared on first use, MLX decode; 7 GB at 5 s + 0.6 GB/s) · `stream` (torch: text encoder, connectors, transformer streamed; only where MLX can't start) | mlx-q8 (15–16.7 GB; one clip up to 15 s, a longer video joins clips of up to 13 s) | mlx-q8 (9.9–10.9 GB at 5 s; one clip up to 11 s, a longer video joins 5 s clips, later clips 11 GB) |
| SeedVR2 7B | `q8` · `q4` (8- / 4-bit, 1 GB cache) · `tiled` (since 2026-12-07: 4-bit, DiT and VAE on tiles; only where q4 would lower the factor below ×2) | q4 up to ~1.5 MP out, tiled above (×2 / ×4 of a 1 MP picture) | tiled (8.0–9.6 GB: ×2 and ×4 at the asked factor) |
| BiRefNet, FaceFusion | none needed (10 GB and 4 GB peaks fit 24 GB) | full | full (BiRefNet at the edge) |

## Measurements

Method. M5 Ultra, 256 GB, 64 GPU cores. Each run a separate process under the study's GPU rules (lock, owner idle,
`mem-ok.sh`, watchdog). Peak = the process's physical footprint (what Activity Monitor shows, GPU buffers
included) sampled every 0.1 s; MLX's own peak and the MPS driver peak are logged too. "On 24 GB" means the peak must
fit the 16 GB a 24 GB Mac's GPU gets (`mx.set_memory_limit` / `set_cache_limit` / the torch MPS fraction were set
to that in the app checks, and the memory guard's maths run with total = 24 GB in the tests). A memory limit in MLX
is a guideline, not a wall, so the numbers below are measured peaks, not "it did not crash under a cap". Same seed
and prompt for every variant; fictional subjects only. Quality = PSNR against the full path plus a look at the
side-by-side sheets (`docs/low-memory/`).

**Drive speed, measured cold**: internal SSD 13.2 GB/s (a 24 GB file written and read back with `F_NOCACHE`,
`mincore` 0 % cached before), the USB SSD with the models (`/Volumes/AI`) 0.98 GB/s (an unread 10 GB weight shard,
`F_NOCACHE`). `F_NOCACHE` keeps reads out of the page cache only for page-aligned reads into page-aligned memory,
and not at all for a file another part of the process has mapped (mflux maps its weight files), so the streamed
runs' per-step reads were partly served from RAM on this 256 GB Mac. Hence the method for drive-bound speed:
**time = the measured run + (GB read from the drive per run) × (1 / drive speed − 1 / measured read speed)**, with
the GB per run counted by the streamer. On this Mac's internal SSD, streamed reads ran at the same speed cold and
cached (12.8–13 GB/s), so the internal-SSD times below are measured, not modelled. The time on a 24 GB Mac's GPU is
not measured here: base M-series chips have 8–10 GPU cores against 64, so expect 6–8× the compute time; the app's
first estimate scales by cores and then learns from real runs.

### Qwen-Image 2.1 Turbo (1024², 8 steps)

| Path | Peak GB | Seconds | Quality vs full |
|---|---|---|---|
| Full (app before) | 41.4 | 8.8 | reference |
| Staged: text encoder freed after the prompt, tiled decode, bf16 | 17.7 | 9.7 | 44.2 dB, same picture |
| Staged + 8-bit transformer | 14.0 (text encoder stage) | 9.9 | 37.4 dB, same picture |
| Staged + 4-bit transformer | 14.1 | 10.2 | 17.4 dB: another picture from the same seed, same quality |
| Text encoder 8-bit + 8-bit transformer | 11.7 | 9.5 | 34.3 dB, same picture |
| **q8 plan**: text encoder streamed + 8-bit transformer | **12.8** | **11.4** | 37.4 dB, same picture |
| Text encoder streamed + 4-bit | 9.3 | 10.6 | 17.4 dB (as 4-bit) |
| **stream plan**: both streamed, bf16 | **5.6–6.6** | **19.8** (internal SSD); ≈ 150 on the 1 GB/s USB SSD | 44.2 dB, same picture |
| 8-bit without the tiled decode | 19.2 | 8.1 | — |
| q8 plan at 2048² | 13.5 | 46 | — |
| stream plan at 2048² | 6.7 | 62 | — |

Streamed: 139.5 GB read per image (text encoder once + 9 transformer passes of 14.2 GB), 1.2 s per step on top of
the compute here; 4.7 s per step at 3 GB/s.

### Qwen-Image 2.1 (1024², 40 steps)

| Path | Peak GB | Seconds | Quality |
|---|---|---|---|
| Full | 40.6 | 33.7 | reference |
| q8 plan | 13.8 | 32.9 | 36.5 dB, same picture |
| stream plan | 6.6 | 74.7 | 44.1 dB, same picture |

Streamed: 586 GB read per image (41 passes); at 3 GB/s that is 195 s of reading per image, at 1 GB/s ten minutes.
The base model streamed from a slow drive is the slowest case in this study.

### LTX-2.5 (text to video, 5 s at 1280×704, 121 frames, Best = two-stage)

| Path | Peak GB | Seconds | Quality |
|---|---|---|---|
| Full (app before) | 80.0 (MPS driver 74.2) | 51.3 (+95 s load from USB) | reference |
| **stream plan**, weights in RAM (page cache) | 16.7 (driver 12.2) | 104.3 | frames bit-identical (PSNR ∞) |
| stream plan, internal SSD cold | 17.6 | 116.7 | — |
| stream plan, USB SSD (modelled) | — | ≈ 520 | — |
| Fast (one stage, 8 steps at full size), full | 80.1 (driver 74.2) | 77.1 | reference |
| Fast, stream plan, weights in RAM | 16.7 (driver 11.2) | 114.9 | frames bit-identical |

Streamed: 469.5 GB read per Best clip (Fast: 328 GB) (text encoder 24 GB, connectors 6 GB, 11 transformer passes of 37 GB) in
91 s: here the copy into GPU memory, not the drive, is the limit (5.1 GB/s). Peak during the refine stage is the
activations at full size (~8 GB) plus one block; the last 2 GB are the decoded frames on the CPU while the MP4 is
written.

### The app's own engines in low-memory mode

`app_check`: the real `Engine.run` of each engine with Settings → Low-memory mode On, `memory.usable` and the
engines' GPU caps (`mx.set_memory_limit`, the torch MPS fraction) set to what the Mac below would give. Weights in
the page cache (RAM speed), the next block read ahead on a thread.

| Job | Mac | Plan | Peak GB | Seconds (model load included) |
|---|---|---|---|---|
| Turbo, 1024² | 24 GB (16 for the job) | q8 | 13.6 | 11.0 (40.1 before the transformer was quantized block by block at load) |
| Turbo, 1024² | 16 GB (10) | stream | 7.1 | 17.3 |
| Turbo edit, 1 MP | 24 GB | q8 | 16.3: over 16, so edits take the next plan (`EDIT_EXTRA_GB`) | 14.3 |
| Turbo edit, 1 MP | 16 GB | stream | 9.0 | 24.4 |
| LTX-2.5 Best, 5 s 1280×704 | 24 GB | stream | 18.2 (19.2 before the MPS cache was emptied at the end of each stage) | 75.9 |
| LTX-2.5 Fast image to video, 2 s | 24 GB | stream | 15.9 | 49.1 |
| SeedVR2 ×2 of a 1024² picture | 24 GB | q4 (the factor lowered to 1.75 to fit) | 13.6 | 31.7 |
| SeedVR2 ×2 of a 1024² picture (since 2026-12-07) | 24 GB / 16 GB | tiled, ×2 as asked | 8.3 | 75 / 68 |

All outputs checked by eye (`docs/low-memory/app-checks.jpg`): the same fox, lighthouse and sign in every image
mode, the edit made it snowy, the clips follow the prompt.

### SeedVR2 7B (×2 to 1024²)

| Path | Peak GB | Seconds | Quality |
|---|---|---|---|
| Full, 16 GB cache | 39.1 | 22.9 (first load from USB included) | reference |
| Full, 1 GB cache | 24.6 | 12.0 | identical |
| **q8 plan** (1 GB cache) | **16.9** | 12.3 | 54.6 dB, no visible change |
| **q4 plan** | **12.9** | 12.4 | 35.4 dB, no visible change |

### SeedVR2 on 16 GB (2026-12-07)

The q4 plan did not fit a 16 GB Mac (10.7 GB for a job): the engine lowered ×2 of a 1024² picture to ×1.43 and still
peaked at 12.2 GB. Per-stage log (`scripts/upscale_check.py`, footprint / MLX's own peak, q4 at the full ×2, 2048²
out): VAE encode 6.1 / 7.2 GB (512 px tiles, before the DiT weights load), DiT 8.8 / 8.9 (4.3 GB of 4-bit weights,
the rest activations, growing with the picture), **VAE decode 12.2 / 14.9: the peak**, colour correction 7.0 (CPU).
A VAE tile's working memory is large and not proportional to its size (decode 128 / 256 / 512 px tiles: 3.0 / 5.1 /
10.1 GB, encode 2.1 / 4.5 / 7.0), so smaller VAE tiles alone cut ~4 GB; at ×4 the DiT's activations (65 k tokens)
would then dominate, hence DiT tiles too. Freeing the text embeddings would gain nothing (precomputed, 0.6 MB);
streaming the 4.3 GB of 4-bit weights was not needed.

The `tiled` plan, simulated Macs (`memory.usable` and the MLX limit at 2/3 of the RAM), same input and seed, M5 Ultra.
Peak = process footprint (MLX's own peak in brackets). Inputs: the app's samples *Lighthouse at dusk* (1024²) and
*Hiker* (896×1184), fictional.

| Job | Mac | Before (q4) | Tiled: peak GB | Seconds | Full path on this Mac (1 GB cache): peak, s |
|---|---|---|---|---|---|
| ×2 of 512² (1 MP out) | 16 GB | 12.9 (over) | 8.05 (10.4) | 12.8 | — (12.0 s in the table above) |
| ×2 of 1024² → 2048² | 16 GB | ×1.43 only, 12.2 (14.9), 25 s | 8.33 (10.4) | 67.6 | 24.5, 43.0 |
| ×2 of 1024² | 24 GB | ×1.75, 13.6, 32 s | 8.28 (10.4) | 75.4 | |
| ×4 of 1024² → 4096² | 16 GB | (×1.43) | 9.60 (10.65) | 248.5 | 30.5, 184.1 |
| ×4 of 1024² | 24 GB | | 9.24 (10.65) | 290.9 | |
| ×2 of 896×1184 → 1792×2368 | 16 GB | | 8.35 (10.4) | 57.1 | 24.0, 46.2 |
| ×2 of 896×1184 | 24 GB | | 8.27 (10.4) | 70.1 | |
| ×4 of 896×1184 → 3088×4080 (×3.46: long side 4096) | 16 GB | | 8.66 (10.6) | 177.8 | 25.3, 148.6 |
| ×4 of 896×1184 | 24 GB | | 8.66 (10.6) | 216.8 | |

Time per stage at ×4 of 1024² (16 GB): encode 74 s, DiT 27 s (25 tiles), decode 137 s, colour 11 s; the smaller VAE
tiles cost most of the extra time (full path: 51 / 28 / 93 / 12 s). 16 and 24 GB give the same picture (∞ dB); the
24 GB runs were slower only by run-to-run noise. On a base M-series chip expect 6–8× these times (×4: ~30 min).

Quality against the full path (bf16, same input and seed; `scripts/upscale_compare.py`, sheet
`docs/low-memory/seedvr2-tiled.jpg`: whole picture, 100 % crop on the most detailed spot where four DiT tiles meet,
difference ×8):

| Pair | PSNR dB | SSIM | Mean error in tile overlaps / elsewhere |
|---|---|---|---|
| ×2 1024², 4-bit in one piece (q4, for scale) | 28.7 | 0.850 | 5.3 / 5.5 |
| ×2 1024², tiled | 26.7 | 0.767 | 6.7 / 7.7 |
| ×2 896×1184, tiled | 31.0 | 0.886 | 4.3 / 2.8 (the hat and face lie in the overlaps) |
| ×4 1024², tiled | 26.1 | 0.718 | 7.2 / 7.7 |
| ×4 896×1184, tiled | 31.9 | 0.876 | 3.6 / 3.0 |

By eye: no seams; the difference maps follow texture (stone, waves, knit, beard), with no tile grid, like the q4
row's. The low PSNR is the generated fine detail differing grain by grain (4-bit alone is 28.7 dB at this size; the
35.4 dB above was at 1 MP), not a different picture: same lighthouse, same hiker, same detail level.

**Verdict.** ×2 and ×4 fit a 16 GB Mac at the asked factor (peak 8.0–9.6 GB footprint, MLX's own peak 10.4–10.65 of
the 10.7 GB working set: at the edge at ×4, under it), about 1.5× the full path's time on this Mac; no cap needed.
The owner's Mac is unchanged (Auto: the full path, and 8-bit for ×4 of 1024² as before).

**Reach (owner's decision, 2026-12-07).** Tiles are slow, so `tiled` runs only where 4-bit in one piece, its factor
lowered to the memory, would give less than ×2 (`memory.low_plan` `least_mp`: q4 does not fit the output at ×2),
and where nothing else fits. Where q4 lowered still gives ×2 or more, the job runs q4 lowered as on main (fast,
smaller than asked). Auto, a 1024² picture (the plan's own estimate of the lowered factor: (working set − 8 GB) /
5 GB per MP; the engine lowers by the memory actually free, e.g. ×1.43 measured on 16 GB, ×1.75 on 24):

| Mac RAM | Working set for a job | ×2 → 2048² | ×4 → 4096² | Change vs main |
|---|---|---|---|---|
| 16 GB | 10.7 GB | tiled | tiled | **yes**: ×2 / ×4 as asked (main: q4 lowered to ~×1.4) |
| 18 GB | 12 GB | tiled | tiled | **yes** (main: q4 lowered, below ×2) |
| 24 GB | 16 GB | tiled | tiled | **yes** (main: ×1.75) |
| 32 GB | 21.3 GB | tiled | tiled | **yes** (main: q4 lowered to ~×1.6) |
| 36 GB | 24 GB | tiled | tiled | **yes** (main: q4 lowered to ~×1.75) |
| 48 GB | 36 GB | q8 | q4 lowered (~×2.3+) | no |
| 64 GB | 48 GB | q8 | q4 lowered (~×2.8) | no |
| 96 GB | 72 GB | q8 | q4 lowered (~×3.5) | no |
| 128 GB | 96 GB | q8 | q8 | no |
| 192 / 256 GB | 144 / 192 GB | full | q8 | no |

Bigger pictures move the line: on 48–96 GB a ×2 whose output is above (working set − 8) / 5 MP (48 GB: 5.6 MP,
64 GB: 8 MP, 96 GB: 12.8 MP; e.g. ×2 of a 2000×1500 photo, 12 MP out, on 64 GB) now runs tiled at ×2 where main
lowered it below ×2. Pinned in `tests/test_low_memory.py` (16 / 24 / 32 / 36 / 48 / 64 / 96 / 256 GB).

**Progress and Cancel.** For a tiled job the engine wraps the VAE's `encode` / `decode` (mflux's tiler calls them
once per 256 px tile; `vae_tiles` mirrors its loop, pinned against it in a test) and passes a ticker into
`TiledDiT`: before every tile the job reports "Encoding the picture · tile i of n", "Upscaling · tile i of n" or
"Decoding the picture · tile i of n" with a share of the job (encode 0.30–0.51, DiT 0.51–0.59, decode 0.59–0.97,
from the measured stage times), and the queue's progress raises `Cancelled` there. The colour correction after
the decode (~11 s at ×4) reports nothing. Afterwards (done, failed or cancelled) the model gets its own transformer,
`tiling_config` and VAE methods back. First-run time estimate (`models.estimate`): tiled is interpolated between
the measured 12.8 s at 1 MP, 68 s at 4.2 MP and 248 s at 16.8 MP out (M5 Ultra), not a flat 13 s.

Checked on the GPU (2026-12-07, `upscale_check.py --cancel-after 20`, ×4 of the 1024² *Lighthouse at dusk* on a
simulated 16 GB Mac): 519 tile ticks (441 encode, 25 DiT, then decode) with rising progress 0.30 → 0.51 → 0.59 →
…; Cancel asked 20 s into the decode (at decode tile 53 of 441) stopped the job **0.22 s** later; the model then had
its own `SeedVR2Transformer`, its own 512 px `tiling_config` and no VAE wrappers left. Peak 8.49 GB (MLX 10.65). The
longest wait between two tile ticks was 17 s (Cancel can take that long there; the place in the run was not logged,
most likely the first DiT tile). Encode took 92 s and the DiT 53 s here against 74 / 27 in the table above, probably because this run
read the weights cold from the USB drive.

### Not changed

BiRefNet (10 GB at 1024², fp32) and FaceFusion (4 GB) fit a 24 GB Mac as they are.

## Not feasible (yet)

- **LTX-2.5 on a 16 GB Mac** with the torch plan: ~12 GB of GPU memory at the refine stage and 18 GB in all.
  Solved by the MLX plan (2026-12-07, [MLX_VIDEO.md](MLX_VIDEO.md) "Step 2 · wiring"): 9.9–10.9 GB at 5 s, clips
  up to 11 s as one clip on 16 GB (10.2 GB at 11 s); above that a video joins ~5 s clips (`memory.clip_cap`: later
  clips carry the previous second, 11 GB: at the edge).
- **The memory wait on 24 GB.** A quiet 24 GB Mac has ~12 GB free after the reserve, so `need` is capped there
  while the plans peak at 13.6–18 GB: the job starts with 12 GB free and macOS gives the rest by dropping file
  cache. Edits' extra 3 GB is used to pick the plan, not in the wait (`low_plan` docstring).
- **Video quantization.** No 8-/4-bit LTX-2.5 weights exist for diffusers on Apple GPUs (bitsandbytes is CUDA only;
  torchao and GGUF loaders were not tried), and the 37 GB transformer would still be 19 GB in 8-bit: streaming is
  the only path below 32 GB.
- **Truly drive-bound numbers on this Mac.** 256 GB of RAM cache the weights whatever the read flags (see Method);
  the drive-bound times are measured on the internal SSD and modelled for slower drives.
- **The first estimate on another chip generation** scales by GPU cores only; the first real run replaces it.

## New downloads

None. Every plan reads the weights already installed (quantization happens on load). The video plan `mlx-q8` also writes
~30 GB of pre-quantized files next to the models on its first run (`<models>/mlx-video/`, counted in the model's size,
deleted with the model).
