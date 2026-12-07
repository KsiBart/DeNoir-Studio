# LTX-2.5 on MLX (feasibility test, 2026-12-06)

Question (owner-approved test): can the video model's denoising transformer run on Apple's MLX with 8-/4-bit weights,
so a video fits a 16 GB Mac (~10 GB for the job) and runs comfortably on 24 GB? Today the full path peaks at 80 GB
for 5 s and the streamed low-memory path at 18.2 GB (docs/LOW_MEMORY.md); diffusers cannot quantize video on Mac.

**Since 2026-12-07 wired into the app** as the low-memory video plan `mlx-q8` (section "Step 2 · wiring" at the
end: what changed, measured table, verdict for 16 and 24 GB).

Code: `atelier/engines/mlx_video/` (`transformer.py`, `blocks.py`,
`prequant.py`, `decode.py`, `text.py`), `engines/ltx_video.py` (the wiring), `scripts/mlx_video_app_check.py`, `scripts/mlx_video_bench.py`, `scripts/mlx_video_decode_check.py`,
`scripts/mlx_video_text_bench.py`, `scripts/mlx_video_run.sh`, `scripts/mlx_video_compare.py`, `tests/test_mlx_video*.py`.
Since step 2 the MLX code is vendored (`atelier/engines/mlx_video/vendor/`), no extra dependency.

## Step 0: existing MLX ports

| Project | Licence | LTX-2.5 | Audio | Quantized | Low RAM | Weights it loads | Verdict |
|---|---|---|---|---|---|---|---|
| [dgrauet/ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx) (`ltx-core-mlx`, `ltx-pipelines-mlx`) | MIT | yes (distilled, two-stage, i2v, a2v, retake, extend, IC-LoRA) | yes, joint audio-video DiT + audio VAE + vocoder | int8 / int4 packs | `--low-ram` block streaming, modality tiling | its own MLX packs (75 GB q8 / 47 GB q4 / 120 GB bf16 for 2.5, converted by mlx-forge), not the diffusers files | **adopted for the transformer blocks** |
| [Blaizzy/mlx-video](https://github.com/Blaizzy/mlx-video) | MIT | LTX-2 (19B) | via fork `mlx-video-with-audio` | community | — | own conversions | last push 2026-05: older, LTX-2.0 era |
| HF conversions (mlx-community/ltx-2.5-mlx, FrankDase, PocketAiHub, MrMofer q8 …) | per model card | 2.5 | — | some | — | converted packs | weights only, need one of the above |

ltx-2-mlx is maintained (last commit 2026-12-03, release 0.18.0), validated against the Lightricks reference, and
covers this model with its audio. Using it whole would mean a 47–75 GB download of its packs (a second copy of a model
the owner already has) and its own sampler, text encoder and VAE, so its clips could not be compared with the app's
frame for frame. So this test **adopts its transformer code** (blocks, attention, RoPE, AdaLN, quantized layers;
`ltx-core-mlx` pinned to commit fb838fb as a git dependency) and **ports by hand only the glue**:

- the key map from the installed diffusers files to the reference names (the inverse of diffusers'
  `convert_ltx2_transformer_to_diffusers`; all 4091 tensors match, no download, no conversion step);
- diffusers' forward semantics (`transformer.forward`): timesteps ×1000, cross-modality timesteps
  (`use_cross_timestep`), patch-boundary coords → RoPE positions, per-token timesteps for image-to-video (kept
  deduplicated with ltx-core's `PerTokenAdaLNParams`, so the 1 GB per-token modulation is never materialised);
- a torch shim (`TorchShim`), so the diffusers pipeline calls it in place of its torch transformer: text encoder,
  connectors, scheduler, upsampler, VAE, audio VAE and vocoder stay on the app's path and the latents cross over
  each step.

`tests/test_mlx_video.py` checks the glue against diffusers on a tiny random model (cosine > 0.999, text and image
timesteps).

### Licences

- ltx-core-mlx: MIT (Copyright (c) 2025 dgrauet). Its dependencies: mlx-arsenal Apache-2.0, mlx-lm MIT. All allow
  use in this app (note: the app itself is PolyForm-Noncommercial, not Apache-2.0; MIT and Apache-2.0 code is fine
  in either; keep the MIT notice in NOTICE.md if it ships).
- Strata (streaming ideas in `blocks.py`): MIT, ideas only, notice in the file.
- The LTX-2.5 weights: unchanged, the same files and licence as today.

## Step 1: the transformer on MLX

### Method

M5 Ultra, 256 GB, 64 GPU cores, the GPU rules of the low-memory study (lock, owner idle, `mem-ok.sh`, watchdog;
`scripts/mlx_video_run.sh`), one process per run. One clip: image to video from a fictional start picture (a man at
a ferry railing, `ferry.png`), the long-video test prompt, seed 7, 1280×704, 121 frames (5 s at 24 fps), **Best**
(8 steps at half size, ×2 latent upsample, 3 refine steps), exactly as `engines/ltx_video.py` runs it. Text encoder,
connectors, upsampler, VAE, audio VAE and vocoder stay on the app's torch path (low-memory: text encoder and
connectors streamed); only the 48-block transformer moves to MLX. Peak = the process's physical footprint (Activity
Monitor's number: GPU buffers of both frameworks and CPU memory) sampled every 0.1 s. Quality = PSNR and SSIM (luma,
11-px Gaussian) of every frame against the torch clip, plus a look at the contact sheets (`docs/mlx-video/`). The
MLX runs encode the prompt once and reuse it in both stages (the app's torch path encodes it twice; same embeddings,
so this changes only time and memory).

"16 GB / 24 GB Mac" = the GPU working set `memory.usable` gives a job there (2/3 of the RAM: 10.7 / 16 GB), set as
`mx.set_memory_limit` + `set_cache_limit(1 GB)` for MLX and the MPS fraction for torch; streamed runs size their
resident blocks from it and wire them (`mx.set_wired_limit`). Both frameworks allocate from the same Metal device,
so torch's cap counts MLX's buffers too (that is what makes a run fail under the cap). Timings are this Mac's; a
16/24 GB Mac's GPU (8–10 cores) is 6–8× slower in compute.

### One denoising step against the torch transformer

The inputs of the first transformer call of each stage, captured from the app's torch path on the clip below (stage 1:
half size, σ = 1; stage 2: full size, 14 080 video tokens, image-to-video per-token timesteps), run through the MLX
transformer (`--onestep`). Cosine similarity of the outputs (1 = identical), mean |difference| relative to the mean
|output| in brackets:

| MLX transformer | weights | video, stage 1 | video, stage 2 | audio, stage 1 | audio, stage 2 | step at full size |
|---|---|---|---|---|---|---|
| bf16 | 35.4 GB | 0.9964 (6.7 %) | 0.99965 (2.3 %) | 0.99994 | 0.99993 | 7.1 s |
| bf16 weights, float32 activations | 35.4 GB | 0.9965 | 0.99980 | 0.99987 | 0.99986 | 10.2 s |
| 8-bit | 18.8 GB | 0.9973 | 0.99957 | 0.99989 | 0.99988 | 6.9 s |
| mixed (4-bit; blocks 0–1, 46–47 8-bit; top level bf16) | 11.3 GB | 0.9839 | 0.9956 | 0.9976 | 0.9988 | 6.9 s |
| 4-bit | 10.0 GB | 0.9786 | 0.9929 | 0.9961 | 0.9963 | 6.9 s |

The port is right: float32 activations land as far from torch as bf16 does, so the remaining 0.4 % at stage 1 is
torch's own bf16 rounding, not a mismatch. 8-bit costs nothing measurable here; 4-bit moves each step about 3× more.
(Torch on MPS: 8.75 s per full-size step resident, 10.4 s streamed.)

### The 5 s clip

`docs/mlx-video/sheet.jpg` (frames 0 / 30 / 60 / 90 / 120), `docs/mlx-video/crops.jpg` (detail). "Generate" =
prompt to decoded frames and sound, model load not included (torch full loads 20.8 s; MLX resident 5.5 s, streamed
0.3 s). Every MLX run on this Mac; the budget rows cap the GPU as a 24 / 16 GB Mac would.

| Path | Budget | Peak GB (process) | of which MLX | Generate s | step half / full s | PSNR / SSIM vs torch | Note |
|---|---|---|---|---|---|---|---|
| torch full (app, enough memory) | 256 GB | 80.7 | — | 54.7 | 1.88 / 8.75 | reference | |
| torch streamed (app, low-memory mode) | 256 GB | 21.8 | — | 89–143 * | 4.6 / 10.4 | ∞ / 1.000 | bit-identical |
| torch streamed | 24 GB | 21.3 | — | 89.3 | 4.9 / 11.4 | ∞ / 1.000 | completes, at the edge |
| MLX bf16 | 256 GB | 54.3 | 37.9 | 53.3 | 1.55 / 7.02 | 23.4 dB / 0.863 | same scene, motion arc, sound; another take of it |
| **MLX 8-bit** | 256 GB | 37.7 | 21.3 | 43.7 | 1.41 / 6.72 | 23.2 dB / 0.870 | as MLX bf16 (26.6 dB between them) |
| MLX mixed 4/8 | 256 GB | 30.2 | 13.8 | 44.2 | 1.38 / 6.68 | 19.6 dB / 0.815 | as 4-bit, a little closer |
| MLX 4-bit | 256 GB | 28.9 | 12.5 | 43.2 | 1.38 / 6.66 | 18.7 dB / 0.801 | same scene and quality; head motion and face differ more, sound +5 dB |
| MLX 4-bit streamed, 0 blocks resident | 256 GB | 19.6 | 3.5 | 43.2 | 1.39 / 6.66 | = 4-bit (bit-identical) | 107 GB read per clip, 0.05 s waiting for it |
| compute ceiling (4-bit streamed, reads skipped) | 256 GB | 20.4 | 2.9 | 48.7 | 1.43 / 6.86 | — | streaming costs ~0 here |
| MLX 4-bit resident | 24 GB | — | — | fails | | | torch's connectors + 10 GB of MLX weights > 16 GB GPU |
| **MLX 8-bit streamed**, 13 blocks resident | 24 GB | 19.2 | 9.3 | 47.4 | 1.45 / 7.73 | = 8-bit (bit-identical) | 147 GB read |
| MLX 4-bit streamed, 28 resident | 24 GB | 18.6 | 9.1 | 44.4 | 1.39 / 7.04 | = 4-bit | 45 GB read |
| **MLX 8-bit streamed**, 0 resident | 16 GB | 19.2 | 4.4 | 45.6 | 1.43 / 7.14 | = 8-bit | 202 GB read; GPU side fits 10.7 GB |
| MLX mixed streamed, 0 resident | 16 GB | 19.5 | 4.7 | 44.9 | 1.40 / 7.15 | = mixed | 115 GB read |
| MLX 4-bit streamed, 2 resident | 16 GB | 18.6 | 3.8 | 45.1 | 1.41 / 7.16 | = 4-bit | 103 GB read |
| torch streamed | 16 GB | — | — | — | | | does not fit (LOW_MEMORY.md) |

\* 143 s with the first pass read cold from the USB drive, 89 s with the weights in the page cache.

What the numbers say:

- **The MLX transformer is faster than torch** at the same quality: 6.7 s per full-size step against 8.75 s
  resident (−23 %) and 10.4 s streamed (−35 %); a whole clip 43–45 s against 55 s (full, 81 GB) and 89 s
  (streamed). 8-bit and 4-bit run at the same speed on this GPU (compute-bound).
- **Quality.** No MLX clip is the torch clip frame for frame, not even bf16 (23 dB): the 11-step sampler amplifies
  bf16 rounding differences between Metal kernels into another take of the same shot. 8-bit is as close to torch
  as MLX bf16 and 26.6 dB from it: the same quality. 4-bit (and mixed) keep the scene, light, sharpness and sound
  quality but drift further: the head turn is timed differently, the face reads slightly different from the
  start picture, the ambient sound is 5 dB louder. Mixed precision (Strata #1) helps only a little (19.6 vs 18.7
  dB; one-step 0.984 vs 0.979): the error is spread over the 4-bit middle blocks.
- **Memory of the transformer: solved.** Streamed from pre-quantized block files it needs 3.5–4.7 GB of GPU memory
  (8-bit or 4-bit), resident 12.5 GB (4-bit) / 21 GB (8-bit), against 35 GB of torch weights resident or one
  0.8 GB block plus ~8 GB of activations streamed (LOW_MEMORY.md). Its activations at 1280×704×121 stay ~2.5 GB
  (memory-efficient attention, per-token modulation kept deduplicated).
- **What does not fit yet is the rest of the torch pipeline.** With the transformer at 2–4 GB, the process peak is
  18.6–19.5 GB in every small-Mac row: torch's VAE decode (+5 GB in the refine stage), the decoded frames held as
  float32 on the CPU while the MP4 is written (+2–3 GB), the streamed text encoder's buffers and torch's runtime
  (~5.6 GB before anything runs). Under the 16 GB working set the GPU side fits (the runs complete; the first
  attempts failed in the torch VAE decode until the MLX buffers and the upsampler were released before it), but a
  16 GB Mac has 16 GB in all: 18.6 GB would swap. On 24 GB (17 GB after Strata's 7 GB reserve) it is at the edge,
  like the torch streamed path (21.3 GB).

### Strata's techniques (coordinator's list)

| # | Technique | Done | Measured |
|---|---|---|---|
| 1 | Mixed precision per layer (`nn.quantize(class_predicate=…)`): 4-bit middle blocks, 8-bit first/last two, bf16 modulation and in/out projections | yes (`transformer.predicate`) | +1.3 GB; one step 0.984 / 0.9956 vs 0.979 / 0.993 (4-bit); clip 19.6 vs 18.7 dB. Small gain; 8-bit is the quality fix |
| 2 | Stream pre-quantized blocks, one safetensors per block, `mx.load`, no numpy copy | yes (`blocks.export`, `Streamer`) | export 20 s per variant (10 / 11 / 19 GB). `mx.load` is lazy: `mx.async_eval` reads into MLX's own buffers on its CPU stream, no staging copy and no Python thread |
| 3 | Fixed resident set from free memory (reserve max(7 GB, 15 % RAM)), wired | yes (`resident_for`, `mx.set_wired_limit`) | 24 GB: 13 (8-bit) / 28 (4-bit) blocks resident; 16 GB: 0–2. Reads per clip 202 → 147 GB (8-bit), 107 → 45 GB (4-bit) |
| 4 | Overlap: `mx.async_eval` block i while i+1, i+2 are read | yes (2 ahead, at most 2 blocks queued on the GPU) | waiting for weights 0.03–0.05 s per clip in total (528 streamed blocks, worst block 17 ms); streamed = compute ceiling within noise |
| 5 | One read per block across 4–6 threads | no | MLX's lazy load reads each tensor itself; with the reads fully hidden here there was nothing to gain, and drive-bound reads cannot be reproduced on this 256 GB Mac without `purge` (sudo). Worth it only if a real small Mac shows I/O waits |
| — | Per-block log: bytes, I/O wait; compute-only ceiling (`--fake`) | yes (`out/*-blocks.json`) | copy time: none (no staging copy); GPU time: the ceiling row |

Drive-bound estimate: 8-bit streams 18.4 GB per step, 4-bit 9.7 GB. A base M-series GPU (8–10 cores) needs ~10 s
per half-size and ~45 s per full-size step, so at 3 GB/s internal SSD (6 s / 3 s per step) the reads stay hidden
behind compute; from a 1 GB/s USB drive 8-bit would make the half-size steps drive-bound (18 s each, +65 s per clip).

## Recommendation

**Go**, in steps. The transformer on MLX works with the installed weights, is verified against torch, runs 23–35 %
faster, and needs 4 GB streamed at 8-bit with the same quality as an unquantized MLX run. Use **8-bit streamed** on
small Macs (resident set sized from free memory) and 8-bit resident where it fits; keep 4-bit/mixed as an opt-in
"fastest download / smallest disk" option only, because it visibly changes the take (face, timing, louder sound).

**No-go for 16 GB with only the transformer ported**: the torch VAE decode, text encoder and frame handling keep the
process at 18.6–19.5 GB. 16 GB needs step 2's VAE and text encoder on MLX; 24 GB becomes comfortable with the same.

## Step 2: what is left to make it the app's video engine

| Part | Work | Days |
|---|---|---|
| Engine integration | `ltx_video.py` gets the MLX transformer behind the plan (`low_plans`: `q8` resident · `q8-stream` · `q4-stream`), real peaks in `models.py`/`memory.py`, progress / cancel / unload, text and image to video, Fast and Best, `last_frame` for long video; tests | 2 |
| Dependency | `ltx-core-mlx` is git-only and pulls `mlx-lm`: vendor the ~10 files used (MIT notice) or keep the pinned git group | 0.5 |
| Block files | write the pre-quantized block files on first use (20 s, 10–19 GB on the models drive, disk check, rebuilt when the model updates) or quantize at load when not streaming | 1 |
| VAE decode, audio VAE, vocoder, upsampler on MLX | **ported and verified** ("Step 2 · decode" below); wiring into `ltx_video.py` left | ~~3–4~~ 1 |
| Text encoder (Gemma) + connectors on MLX | **ported and verified, see "Step 2 · text"**; left: wiring into `ltx_video.py` (below) | ~~3~~ 0.5 |
| Torch out of the video path | follows from the two rows above: −3–5 GB of runtime footprint | 0.5 |
| Long video | 10 / 15 s clips: activations grow ~linearly (measure at the 24 GB budget), per-clip memory numbers for the queue | 1 |
| Quality tuning | decide 8- vs 4-bit per Mac; optional: more 8-bit blocks / 8-bit attention, Hadamard-rotated 4-bit | 1–2 |
| Real small Macs | timings and swap on a 16 / 24 GB Mac, drive-bound streaming (then Strata #5 if reads show up), first-run estimates | 1–2 (needs the hardware) |
| **Total** | | **13–16** |

Long video itself (`long_video.py`) needs no change: it joins clips the engine makes.

## Step 2 · vendor (2026-12-06)

Makes the MLX path shippable: no git-only dependency, and the block files the streamed path reads are written by the
app itself, once, next to the models.

**Vendored code** (`atelier/engines/mlx_video/vendor/`, 43 modules, ~10 k lines, 0.5 MB):

- `ltx_core_mlx/`: ltx-core-mlx 0.18.0 at commit fb838fb, only what the whole video path needs and what it imports:
  transformer, video VAE (encode/decode, tiling), audio VAE + vocoder + BWE, latent upsampler, Gemma text encoder,
  feature extractor and connectors, with the Gemma system-prompt files. MIT, `ltx_core_mlx/LICENSE`.
- `mlx_arsenal/diffusion/timestep.py`: the one file of mlx-arsenal 0.19.0 used (timestep embedding). Apache-2.0,
  `mlx_arsenal/LICENSE`, unmodified.
- The changes to the copied files: the absolute imports `ltx_core_mlx.` / `mlx_arsenal.diffusion` point into
  `vendor/`, and `GemmaLanguageModel.load/.generate` (`base_encoder.py`, mlx-lm's own Gemma loader and prompt
  enhancement) raise a RuntimeError instead of importing mlx-lm, which is not installed; the text step
  (`text.py`) never calls them. NOTICE.md names both. The git source is gone from `pyproject.toml`; `uv.lock`
  drops ltx-core-mlx, mlx-arsenal and mlx-lm. Nothing new from PyPI is needed: `mlx` 0.32.5 already comes with
  mflux.
- `decode.py`, `text.py` and the scripts import from `atelier.engines.mlx_video.vendor.ltx_core_mlx...`; the import
  test fails on any `ltx_core_mlx` / `mlx_arsenal` / `mlx_lm` import in `vendor/`, `engines/mlx_video/*.py` or
  `scripts/mlx_video_*.py`. A module outside the vendored set: copy it from the same commit and rewrite its imports
  the same way.

**Block files on first use** (`prequant.ensure(snapshot, quant="q8"|"q4"|"mixed", progress=…)` → folder for
`blocks.Streamer`): `<models folder>/mlx-video/ltx-2.5-transformer-<quant>/` with `top.safetensors`,
`block00..47.safetensors` and `manifest.json` (format, source hash, quantization, bits of the top level and of every
block, block count, file sizes, seconds). The source hash covers the transformer's files by name, size and Hugging
Face blob id (sha256 of the content), so it is instant and changes when the model updates. A folder is reused only
when the manifest matches and every file has its recorded size; otherwise it is rewritten. Before writing: folders
of this model made from other weights and `.partial` leftovers are removed, then free space is checked (bf16 size ×
0.55 / 0.30 / 0.34 + 2 GB) with a sentence for people if it is short. Writing goes to `.<name>.partial/`, the
manifest last, then one rename; any exception (Cancelled from `progress`, a crash, a full disk) removes the partial
folder. `progress(fraction, "Preparing the video model for this Mac (first time only)")` after every block. Mixed = Strata #1
(`transformer.predicate`: 4-bit middle blocks, 8-bit first/last two, bf16 top level). One writer at a time
(shortcut noted in the code: the app runs one video job at a time).

**Verification**

| Check | How | Result |
|---|---|---|
| Vendored code imports, no old packages | test: imports transformer, video VAE, audio VAE, vocoder, upsampler, Gemma encoders, connectors; `sys.modules` has no `ltx_core_mlx` / `mlx_arsenal` / `mlx_lm`; no file imports them; licence files, prompts, NOTICE line present; pyproject clean | pass |
| Port unchanged by vendoring | `test_tiny_model_matches_diffusers` (cosine > 0.999 vs diffusers, text and image timesteps) on the vendored code | pass |
| Files right | tiny model: `ensure` q8 → streamed from the files (0 resident) = resident q8 model, **bit-identical**; manifest bits/blocks/hash; progress 0 → 1, monotonic | pass |
| Rebuild logic | written once, reused on the second call; each quantization its own folder; a damaged file, a missing file, an older format → rewritten; model updated (new mtime, or a new HF blob behind the link) → rewritten and the other quantizations of the old weights removed | pass |
| Clean-up | exception at block 1, Cancelled from `progress`, a `.partial` left by a crash, unknown quantization → nothing left but complete folders | pass |
| Disk check | 1 GB free → RuntimeError before anything is written | pass |
| Whole suite | `uv run pytest` | 256 passed |
| Real conversion, LTX-2.5 q8 (guarded GPU run) | `mlx_video_run.sh vendor-prequant-q8 10 --prequant ROOT --quant q8` from the installed model (read only) | 44.1 s, 18.8 GB written (48 blocks + top), process peak 2.3 GB (MLX 1.5 GB); second `ensure` 0.0 s, nothing written |

44 s against step 1's 20 s export: this run read the installed weights cold from the models drive (35 GB at
~0.8 GB/s), the step-1 exports ran with them in the page cache. On a small Mac from its internal SSD expect about a
minute (and the write of 19 GB). The temporary files were deleted after the run.

**Left for wiring** (`ltx_video.py`, not touched here): call `prequant.ensure` before a streamed MLX job (its
progress as the job's first stage, Cancelled passes through), then `blocks.Streamer(snapshot, folder, quant,
resident)`; offer "remove prepared files" with the model's removal (Models screen: delete
`<models>/mlx-video/<name>-*` when LTX-2.5 is removed); count the 10–19 GB in the model's disk size / install check.

## Step 2 · decode

Code: `atelier/engines/mlx_video/decode.py` (not wired into the app), `tests/test_mlx_video_decode.py`,
`scripts/mlx_video_decode_check.py` (run through `SCRIPT=mlx_video_decode_check.py scripts/mlx_video_run.sh <phase> <peak_gb> --secs 5|15`, with
`LOG_NAME=` to keep one log per phase and length).

### What it is

ltx-core-mlx's video VAE decoder, audio VAE decoder, vocoder with bandwidth extension and x2 latent upsampler, built
from the installed diffusers `config.json` files (a config the port does not support fails loudly) and loaded from the
installed diffusers weights through a key map (encoders and unused tensors are never read). Torch in, torch out, so
the diffusers pipeline can hand over what it returns with `output_type="latent"`:

| Function | Takes | Gives |
|---|---|---|
| `decode_video(load_video_decoder(snap/"vae"), latents, cache_gb=2)` | denormalized latents `[1, 128, F, h, w]` | an iterator of uint8 frames `[8, 32h, 32w, 3]` (first 9) on the CPU: feed it to `diffusers.utils.encode_video`, which takes an iterator; no float32 copy of the clip |
| `decode_audio(load_audio_decoder(snap/"audio_vae"), load_vocoder(snap/"vocoder"), latents)` | denormalized audio latents `[B, 8, T, 16]` | float32 waveform `[B, 2, samples]` at `vocoder.sample_rate` (48 kHz) |
| `upsample(load_upsampler(snap/"latent_upsampler"), latents)` | denormalized stage-1 latents | stage-2 latents, on the input's device and dtype (as `LTX2LatentUpsamplePipeline(..., output_type="latent")`) |

The video decode uses **diffusers' own tiling** as `ltx_video.py` sets it (`enable_tiling()` + framewise: 3 latent
frames every 1 with 8 frames blended, 512 px tiles every 448 px with 64 px blended), the same tiles and blends, so it
matches torch tile for tile and memory is one 3-latent-frame 512 px tile at any length. Weights: video decoder bf16,
audio VAE and vocoder float32 (below), upsampler bf16 (1 GB, load it for the upsample step only).

Three things differ from ltx-core-mlx as shipped, each found against diffusers on the real weights in float32 on the
CPU and kept as a test:

- its anti-aliased `UpSample1d` pads after inserting the zeros where diffusers pads before: over the vocoder's 108
  chained activations that cost the waveform 21 dB of SNR. `decode.UpSample1d` does diffusers' version: 85 dB (base
  vocoder 93 dB);
- its vocoder always ends the 16 kHz stage in `tanh`; LTX-2.5's config says none (diffusers follows the config, so do we);
- whole decoder stages and the vocoder built as one lazy graph held 2.3× the activations (8.2 GB MLX peak per tile,
  8 GB for 15 s of audio); evaluating after every residual block / upsampling stage: 3.6 / 2.8 GB, same speed.

### Method

Same latents into both: the step-1 torch clip (`t-full.mp4`, fictional ferry scene, 121 frames, 1280×704) encoded by
the installed torch VAE / audio VAE encoders (`prep`); 15 s = the clip forward, back, forward (361 frames, 46 latent
frames, no cut) with its sound three times; stage-1 latents = the clip at 640×352. Torch = the app's path (MPS, bf16,
tiled + framewise, postprocess and rounding as `encode_video`); MLX = `decode.py` with frames written to disk as they
come and the MP4 encoded after (both untimed in torch). One process per engine and length, GPU rules as step 1. Peak =
process physical footprint sampled every 0.1 s; "MLX peak" = `mx.get_peak_memory()` (weights included). Audio
reference: the whole audio path in float32 on the CPU.

### Results (M5 Ultra; small Macs' GPUs are 6–8× slower in compute)

| 1280×704 | torch (app) | MLX |
|---|---|---|
| video decode 5 s (121 frames) | 11.1 s, process peak **14.6 GB** | 43.1 s, process peak **5.7 GB** (MLX peak 5.4) |
| video decode 15 s (361 frames) | 34.0 s, process peak **30.7 GB** | 134.7 s, process peak **5.8 GB** (MLX peak 5.4) |
| audio 5 s / 15 s | 0.3 / 1.1 s | 1.0 / 2.6 s, MLX peak 3.8 / 5.1 GB |
| latent upsample (5 s, stage 1 → 2) | 0.14 s | 0.5 s, MLX peak 3.4 GB (incl. its 1 GB of weights) |
| MP4 encode from the frames | — | 0.55 / 1.4 s |
| after loading the decoders | process 3.6 GB (2.7 without the upsampler) | process 2.0 GB, MLX 1.6 GB (+1 GB upsampler while it runs) |

Torch's peak grows with the clip (it holds the whole clip, then a float32 copy); MLX's does not (frames leave 8 at a
time). The decode fits the ~6 GB target at any length.

| Verification (same latents) | 5 s | 15 s |
|---|---|---|
| video, PSNR per frame, mean (min) | 53.1 dB (52.2) | 53.1 dB (52.2) |
| video, SSIM per frame (luma), mean (min) | 0.9971 (0.9967) | 0.9970 (0.9967) |
| video, largest pixel difference (of 255) | 12 | 12 |
| audio loudness (EBU R128): torch / float32 ref / MLX | −36.8 / −36.8 / −36.8 LUFS | −36.8 / −36.8 / −36.8 LUFS |
| waveform SNR, MLX vs float32 reference | 25.7 dB | 21.1 dB |
| waveform SNR, torch app vs float32 reference | 10.1 dB | 10.4 dB |
| waveform SNR, MLX vs torch app | 10.1 dB | 10.2 dB |
| upsampler output, cosine vs torch | 0.99971 (3.9 % mean abs diff, bf16 both) | — |

- **Video**: the same frames up to bf16 rounding between Metal kernels (53 dB, invisible); float32 on the CPU, one
  tile, MLX against diffusers: 120 dB, so the port itself is exact.
- **Audio**: loudness identical. Waveform SNR is low between any two bf16 runs, torch's own included: the audio VAE's
  bf16 mel is 54 dB from a float32 one, and the vocoder turns that into another phase of the same sound (torch's bf16
  app path is 10 dB from float32). So the MLX audio VAE and vocoder run in float32 (120 + 520 MB of weights): MLX is
  then 21–26 dB from the float32 reference, closer than the app is today.
- **Upsampler**: bf16 rounding (cosine 0.9997, like the transformer's bf16 step); float32 CPU parity 103 dB.

**Speed.** The MLX video decode is 4× slower than torch here, and not because of compute: with MLX's buffer cache at
0, every activation is a fresh Metal allocation; torch's allocator keeps them (that is its 14.6 / 30.7 GB). The
cache trades memory for speed (5 s clip; MLX peak 4.8 GB in every row):

| `cache_gb` | 0 | 1 | **2 (default)** | 3 | 4 | 6 | unbounded |
|---|---|---|---|---|---|---|---|
| decode s | 54.6 | 43.7 | 43.5 | 40.0 | 36.9 | 30.9 | 11.0 |
| process peak GB | 3.4 | 4.3 | 5.2 | 6.0 | 6.9 | 8.9 | 25.3 |

Tried and dropped: compiling the residual blocks (`mx.compile`: slower) and decoding several time steps at once with
tiles of one shape back to back (5 %). Real gains would need fewer, larger tiles (each latent frame is decoded three
times in diffusers' scheme), which no longer matches torch's tiles exactly.

### Left for wiring (not done here: `ltx_video.py` / `long_video.py` belong to another workflow)

- Both stages `output_type="latent"`; `upsample()` in place of `LTX2LatentUpsamplePipeline`; `decode_video()` into
  `encode_video()` (iterator) with `decode_audio()`'s waveform and `vocoder.sample_rate`; `last_frame` = the last
  frame of the last chunk; `draft_preview` = `decode._forward` on the first latent frame.
- Do not load the torch `vocoder`, `audio_vae` decoder or `latent_upsampler`. The torch **VAE encoder is still needed**
  for image-to-video (the start image) and the pipeline reads the VAE's config and latent statistics: keep the VAE
  object or port ltx-core-mlx's `VideoEncoder` the same way (not done).
- `cache_gb` from the job's memory budget (`memory.usable` minus the decoder's ~5.5 GB); progress and `Cancelled`
  between chunks (one chunk = 8 frames, ~3 s here); call `mx.clear_cache()` after the MLX transformer and before the
  decode (the two must not overlap); real peaks into `models.py` / `memory.py`.

### Risks

- Slower decode on small Macs: 43 s per 5 s clip here at the 2 GB cache; with a 6–8× slower GPU the compute part
  (≈11 s) becomes 70–90 s. Cache size and tiling are the levers (above).
- `decode.py` uses ltx-core-mlx internals (`VideoDecoder._upsample_config`, `VocoderWithBWE._resampler`, module
  layouts); a version bump can break them. The vendored copy stays at fb838fb; the tests build every part from a config and
  compare it with diffusers.
- The latents were encoded from a generated clip, not generated: realistic, but not the denoiser's exact
  distribution. A VAE config with other compression ratios (the tile sizes assume 32 / 8) is refused.
- Peaks were sampled every 0.1 s on a 256 GB Mac; a 16 GB Mac has no headroom for the 25 GB unbounded-cache path,
  so never set `cache_gb` from total RAM.

## Step 2 · text: the text encoder and connectors on MLX

Code: `atelier/engines/mlx_video/text.py`, `tests/test_mlx_video_text.py`, `scripts/mlx_video_text_bench.py` (run
through `SCRIPT=mlx_video_text_bench.py scripts/mlx_video_run.sh`). Not wired into the app.

### What LTX-2.5 uses

The installed `text_encoder/` is **Gemma-4 12B** (`Gemma4UnifiedForConditionalGeneration`, `gemma4-12b-ltx-v1`):
48 layers (5 sliding-window : 1 full attention, k = v on the full layers), hidden 3840, 20.3 GB of layers plus a
1.9 GB embedding table, bf16; the vision/audio towers are unused for text. The pipeline stacks all 49 hidden states
(embeddings + 48 layers, the last one through the final norm) into `prompt_embeds` (1, 1024, 188 160), left-padded to
1024 tokens. `connectors/` (5.9 GB) turns that into what the transformer reads: per-token RMS norm, two projections
188 160 → 4096 (video) / 2048 (audio), then two 8-block 1-D transformers with 128 learnable registers in place of the
padding. Gemma-4's tokenizer adds no BOS: an empty prompt is all padding (registers only).

### The port

- **Reused (ltx-core-mlx, MIT, the pinned commit):** `Gemma4DecoderLayer`, its RoPE (default / proportional) and
  causal / sliding-window masks, and `TextEncoderConnector` (projections + connector blocks). mlx-lm 0.32 knows
  `gemma4_unified` too, but its `load()` keeps the whole model resident and its forward returns logits, not the 49
  hidden states; ltx-core-mlx's tower exposes the layers one by one and is already pinned (no new dependency).
- **Added in `text.py`:** key maps from the diffusers files (connectors renamed; all 262 connector tensors and every
  layer's tensors checked one to one), diffusers' semantics (`_get_gemma_prompt_embeds`, `LTX2TextConnectors.forward`:
  rms over each layer's 3840 channels, mask, √(4096/3840) / √(2048/3840) rescale, registers by absolute position, the
  1-D RoPE as the app runs it in float32), q_norm / k_norm eps 1e-6 (MLX's default is 1e-5), connector attention
  through fused SDPA (ltx-core's bf16 matmul + softmax put single tokens down to cos 0.968; SDPA ≥ 0.994).
- **Staged, encode-then-free:** `encode(snapshot, prompts, quant)` runs the encoder, frees it, loads the connectors,
  runs them, frees them, and returns torch tensors exactly as the pipeline hands its transformer (`video` (B, 1024,
  4096), `audio` (B, 1024, 2048) bf16, `mask` (B, 1024) int64). Nothing of either model stays: MLX active and cache
  memory are 0 after it, torch's MPS cache is emptied. `prompt_embeds()` (= `_get_gemma_prompt_embeds`) and
  `ConnectorsShim` (= `LTX2TextConnectors.forward`) cover the pipeline's own two interfaces.
- **Low memory by construction:** the encoder streams layer by layer (each layer read once per encode, every prompt of
  the call through it together; the next layer read on a thread while one computes); only the prompt's embedding
  rows are read (not the 1.9 GB table); the tower runs on the prompt's own columns at their original positions
  (exact: left padding is masked, RoPE is relative, the 1024 window is wider than any prompt), the padding rows come
  back as zeros (the connectors zero them anyway). The connectors load part by part, quantized as each arrives.
- **8-/4-bit:** `quant` = `bf16` · `q8` · `q4` (group 64, every Linear: encoder layers and connectors). The encoder
  quantizes each bf16 layer as it arrives (no extra disk), or reads pre-quantized per-layer files written once by
  `export()` (10.8 GB q8 / 5.7 GB q4; bit-identical results, half / a quarter of the reads). The app writes them
  through `prequant.ensure(snapshot, "q8", part=prequant.TEXT)` into `<models>/mlx-video/ltx-2.5-text-encoder-<quant>/`
  (`layer00..47.safetensors` + manifest): the same manifest, rebuild on a model update, disk check (bf16 size × 0.50 /
  0.27 + 2 GB), `.partial` folder and clean-up as the transformer's block files (tested on the tiny model).

### Verification against torch

Reference: the app's full path on MPS (`LTX2Pipeline.encode_prompt` with the installed text encoder, then
`LTX2TextConnectors`, bf16, connector RoPE in float32 as `ltx_video.py` sets it). Five fictional prompts: empty, the
app's neutral image-to-video prompt (`STILL_MOTION`), the long-video test prompt (ferry), a dialogue with sound, and a
169-token scene. Token ids identical in every case. Each cell: per-token cosine **min / mean**, then max |difference|.
Hidden = `prompt_embeds` over the prompt's tokens (all 49 layers; |values| reach 3000–3400). Video / audio = the
connector outputs over all 1024 rows (registers included; |values| reach 16–23). "Handed across" = real tensors
crossing frameworks: the MLX encoder's `prompt_embeds` through **torch's** connectors, and torch's `prompt_embeds`
through the **MLX** connectors (`ConnectorsShim`).

| quant | prompt (tokens) | hidden | video | audio | MLX encoder → torch connectors, video | torch encoder → MLX connectors, video / audio |
|---|---|---|---|---|---|---|
| bf16 | empty (0) | — | 0.9967 / 0.99999 / 0.50 | 0.9996 / 0.99999 / 0.25 | 1 / 1 / 0 | 0.9967 · 0.9996 |
| bf16 | neutral (16) | 1.0000 / 1.00000 / 16 | 0.9947 / 0.99998 / 1.69 | 0.9858 / 0.99998 / 1.56 | 0.9951 / 0.99999 | 0.9940 · 0.9989 |
| bf16 | ferry (51) | 0.9999 / 0.99999 / 32 | 0.9997 / 0.99999 / 0.50 | 0.9991 / 0.99999 / 0.47 | 0.9999 / 1.00000 | 0.9994 · 0.9999 |
| bf16 | dialogue (53) | 1.0000 / 1.00000 / 16 | 0.9982 / 0.99999 / 0.88 | 0.9902 / 0.99998 / 1.59 | 0.9998 / 0.99999 | 0.9997 · 0.9946 |
| bf16 | long (169) | 0.9954 / 0.99996 / 75 | 0.9973 / 0.99998 / 1.00 | 0.9944 / 0.99997 / 0.90 | 0.9974 / 0.99998 | 0.9997 · 0.9982 |
| **q8** | empty (0) | — | 0.9977 / 0.99998 / 0.58 | 0.9996 / 0.99999 / 0.31 | 1 / 1 / 0 | 0.9977 · 0.9996 |
| **q8** | neutral (16) | 1.0000 / 0.99999 / 16 | 0.9964 / 0.99999 / 0.77 | 0.9873 / 0.99997 / 1.50 | 0.9999 / 1.00000 | 0.9974 · 0.9935 |
| **q8** | ferry (51) | 0.9996 / 0.99998 / 32 | 0.9997 / 0.99999 / 0.53 | 0.9987 / 0.99999 / 0.67 | 0.9999 / 0.99999 | 0.9997 · 0.9995 |
| **q8** | dialogue (53) | 0.9999 / 0.99999 / 16 | 0.9992 / 0.99999 / 0.48 | 0.9964 / 0.99998 / 1.06 | 0.9993 / 0.99999 | 0.9986 · 0.9997 |
| **q8** | long (169) | 1.0000 / 0.99999 / 32 | 0.9956 / 0.99997 / 0.50 | 0.9878 / 0.99996 / 1.25 | 0.9956 / 0.99998 | 0.9995 · 0.9980 |
| q4 | empty (0) | — | 0.9751 / 0.99993 / 1.13 | 0.9692 / 0.99984 / 3.00 | 1 / 1 / 0 | 0.9751 · 0.9692 |
| q4 | neutral (16) | 0.9990 / 0.99957 / 96 | 0.9717 / 0.99982 / 4.63 | 0.8717 / 0.99948 / 3.53 | 0.9754 / 0.99988 | 0.9832 · 0.9631 |
| q4 | ferry (51) | 0.9980 / 0.99955 / 80 | 0.9892 / 0.99985 / 0.94 | 0.9755 / 0.99979 / 2.56 | 0.9939 / 0.99989 | 0.9949 · 0.9807 |
| q4 | dialogue (53) | 0.9990 / 0.99952 / 96 | **0.6778** / 0.99923 / 6.75 | 0.9595 / 0.99966 / 2.65 | **0.6849** / 0.99921 | 0.9914 · 0.9663 |
| q4 | long (169) | 0.9930 / 0.99929 / 112 | **0.3690** / 0.99845 / 14.3 | 0.9181 / 0.99923 / 3.88 | **0.4121** / 0.99853 | 0.9931 · 0.9925 |

q8 from the exported files is bit-identical to q8 quantized on arrival (and q4 likewise). The tiny-model tests
(`tests/test_mlx_video_text.py`, random weights, CPU, both against transformers' `Gemma4UnifiedTextModel` and
diffusers' `LTX2TextConnectors`) pass at cos > 0.999 for bf16.

What it says:

- **The port is right.** bf16 and q8 land within bf16 rounding of torch: mean per-token cosine ≥ 0.99996 everywhere,
  the worst single row ≥ 0.986 (an audio register row), max |difference| ≤ 1.7 on values up to 23. The empty prompt
  through torch's connectors is bit-identical (the encoder's output is all padding there), so the remaining rows are
  the connectors' own bf16 rounding between Metal kernels; the hand-across columns split the error: encoder → 0.9956
  worst row, connectors → 0.9935 worst row at q8.
- **8-bit costs nothing measurable** (q8 is as close to torch as MLX bf16; on two prompts closer).
- **4-bit is not good enough for the encoder:** most tokens are fine (mean 0.9985–0.9999), but single tokens of the
  longer prompts come out far off after the connectors (video cos 0.37 and 0.68), and the error comes from the
  encoder (torch's connectors on q4 hidden states give the same rows; MLX q4 connectors on torch hidden states keep
  every row ≥ 0.96, mean ≥ 0.9998). Use q8 for both; q4 connectors would save 1.4 GB but are not needed for memory.

### Memory and time

Process physical footprint, sampled every 0.1 s, first encode of a fresh process (later encodes in the same process
overlap the previous one's freed Metal memory, which macOS takes back within ~3 s: 3.97 GB right after an encode,
0.37 GB three seconds later). Time per prompt with the files in the page cache (256 GB Mac); the first encode of a
run read cold took 22–32 s from the USB models drive.

| Path | Encoder step peak | of which MLX (peak) | Encode s / prompt | Read per encode | Note |
|---|---|---|---|---|---|
| torch, app full path (MPS, resident) | 34.5 GB | — | 0.56 (+ load 4.1) | 28 GB once (load) | today's full path |
| torch, app low-memory path | not measured alone (whole job 18.2 GB, LOW_MEMORY.md) | — | — | ~28 GB per encode, 2 per Best clip | today's small-Mac path |
| MLX bf16, streamed from the installed files | 7.2 GB | 6.3 GB | 4.4–4.9 | 26.7 GB | exact |
| **MLX q8, installed files, quantized on arrival** | **5.8 GB** | 4.7 GB | 4.4–4.8 | 26.7 GB | no extra disk |
| **MLX q8, exported layer files** | **5.8 GB** | 4.7 GB | **1.9–2.0** | 16.7 GB | +10.8 GB on disk |
| MLX q4, installed files | 4.4 GB | 3.3 GB | 4.6–5.9 | 26.7 GB | encoder too lossy |
| MLX q4, exported layer files | 4.5 GB | 3.3 GB | 1.7–1.9 | 11.6 GB | encoder too lossy |

- **Target met:** the encoder step peaks at **5.8 GB at 8-bit** (< 8 GB), including torch and the tokenizer in the
  process. Split: the streamed encoder stage alone peaks at 2.2 GB (q8); the connectors are the larger part (3.1 GB
  at q8 + one bf16 part, 1.4 GB, while it is quantized). Writing pre-quantized connector files too would take the
  step to ~4.4 GB and save 2.8 GB of reads; not needed for the 8 GB target.
- **Time:** per prompt 2 s (exported q8) / 4.5 s (on the fly) on this Mac, against 0.56 s + 4 s load for torch
  resident (34.5 GB) — and the app's two-stage Best encodes the same prompt twice on torch, once here. The cost is
  reading: 16.7 GB (exported q8) / 26.7 GB per encode; at a 3 GB/s internal SSD that is ~6 / ~9 s, from a 1 GB/s USB
  drive ~17 / ~27 s. A 16 GB Mac's smaller GPU barely matters here (the prompt is ≤ ~200 tokens; reads dominate).
- Exports: 4 s (q8) and 3 s (q4) from the page cache; peak 2.0 / 1.7 GB.

### What is left for wiring (`ltx_video.py`, another workflow's file)

1. Before the transformer loads: `out = text.encode(snapshot, [video_prompt(prompt)], "q8", folder)` once per clip
   (Fast and Best reuse it), then give the freed Metal memory ~3 s or check the footprint before loading the
   transformer.
2. Build the pipeline with `text_encoder=None, connectors=None` (no torch Gemma ever loads), pass
   `prompt_embeds` / `prompt_attention_mask` placeholders and a connectors stand-in that returns `out` (the pipeline
   calls `self.connectors(...)` unconditionally; unguided, so no negative prompt is encoded). Or keep the pipeline's
   own path: `prompt_embeds()` + `ConnectorsShim`.
3. **Image to video: pass `image_crf=18` explicitly.** diffusers picks the start frame's re-compression from
   `self.text_encoder`'s config (Gemma-4 → CRF 18); with `text_encoder=None` it silently falls back to CRF 33.
4. Exported encoder layers (10.8 GB) next to the transformer's block files on the models drive, rebuilt when the
   model updates; or quantize on arrival (no disk, 4.5 s).
5. Memory numbers for `models.py` / `memory.py` (text step 5.8 GB at q8) and progress / cancel between layers.

### Risks

- **Pinned upstream code:** the Gemma-4 tower is ltx-core-mlx's port (commit fb838fb); a transformers or diffusers
  update that changes Gemma-4 / connector semantics would not show up here. The tiny tests catch structure drift
  against the installed transformers 5.24.1 / diffusers 0.43, and the key checks fail loudly on renamed weights.
- **4-bit** encoder is not usable (single tokens off); only q8 / bf16 should ship.
- **Freed Metal memory comes back with a ~3 s lag:** loading the transformer at once after `encode` can briefly add
  up to ~4 GB on top of it.
- **Reads:** 16.7–26.7 GB per clip; on a slow USB models drive this is the dominant cost (17–27 s). Kept in the page
  cache on big Macs only.
- `MLXUnits`' read-ahead wraps to layer 0 after the last layer (one wasted 0.45 GB read per on-the-fly encode; noted
  in the code).
- Not measured: a real 16 / 24 GB Mac (drive-bound reads, swap), and the encode inside a full MLX clip.

## Step 2 · wiring (2026-12-07)

The MLX parts are now the app's low-memory video engine. Code: `engines/ltx_video.py` (`_mlx_start`, `_mlx_pipes`,
`_clip_mlx`, `draft_preview_mlx`), `engines/memory.py` (`plan_gb`, `mlx_video_ok`, `clip_cap`, `CONDITION_S`),
`models.py` (LTX-2.5's `low_plans`, `prepared`), `long_video.py` (clips follow `clip_cap`; `is_long` its unconditioned `clip_cap(later=False)`),
`decode.first_frame`; tests `tests/test_video_plans.py` (+ updated `test_low_memory.py`); measured with
`scripts/mlx_video_app_check.py` (the real `Engine.run` / `long_video.run` on a simulated 16 / 24 GB Mac).

### Which engine runs

| Mac / setting | Before | Now |
|---|---|---|
| Low-memory mode Auto, the torch full path fits (`full_need` ≤ `memory.usable`: 128 GB+ for 5–10 s, 256 GB always) | torch full | **unchanged** (the owner's Mac behaves exactly as before) |
| Auto, it does not fit (64 GB and below; 128 GB for 15 s clips) | torch `stream` plan | **`mlx-q8`** |
| On (any Mac) | torch `stream` | `mlx-q8` (how it is tested on a big Mac; no new UI) |
| MLX can't start (mlx missing, the vendored code fails to import, preparing the files or building the pipelines raises) | — | torch `stream`, with the stage "Loading model · using the slower low-memory engine"; `memory.MLX_VIDEO` turns False, so later clips and the queue's memory wait use the torch plan too. Stop while preparing stops the job (no fallback) |
| The models drive is too full for the prepared files (`prequant.NoSpace`) | — | torch `stream` for this video only, same stage text, the reason in the log; the next video tries MLX again |

`Model.low_plans` entries can now carry a per-second figure: `("mlx-q8", 7, 0, 0.6)` = 7 GB at 5 s plus 0.6 GB per
second above (`memory.plan_gb`, used by `low_plan`, `need` and `clip_cap`). When no plan fits, the smallest one is
taken (it used to be the last one, which was the smallest until now).

### One clip on the MLX plan

1. **Prepared files** (first stage, first time only): `prequant.ensure` for the transformer blocks (18.8 GB) and the
   text encoder layers (10.8 GB) into `<models>/mlx-video/`. Stage: "Preparing the video model for this Mac (first
   time only) · 40%". Cancel removes the half-written folder. Later jobs: a manifest check, no reads. Measured: 68 s
   for both, the installed weights read cold from the USB models drive.
2. **Pipelines without weights** (`_mlx_pipes`): diffusers' LTX2 / image-to-video / condition pipelines built on the
   meta device (`_on_mps` pins their device), with no text encoder, vocoder, upsampler or tokenizer. The VAEs keep
   only their latent statistics; the video VAE's encoder (0.6 GB, torch) loads only when a clip starts from
   pictures (start image, a long video's tail and anchor). `image_crf=18` / `crf=18` passed explicitly (no Gemma
   config for diffusers to read it off; it would use 33).
3. **Prompt once per clip** (`text.encode(..., "q8", folder)`, both stages reuse it; never 4-bit), then the freed
   Metal memory is waited for (`_settle`, ~3 s) before the transformer loads. The connectors' forward returns the
   result; `prompt_embeds` / mask go in as placeholders, `prompt` / `negative_prompt` are not passed (unguided).
4. **Transformer**: `blocks.Streamer` from the 8-bit files; blocks resident = what the job's budget
   (`memory.cap_mlx`) holds beside the process, the activations (`ACTIVATIONS_GB` = 4.5 GB at 5 s of 1280×704 + 0.6
   per second, + `CONDITION_S` = 7 s for a long video's later clip) and 3 blocks in flight; wired. MLX cache 1 GB
   during the steps.
5. **Both stages `output_type="latent"`**; draft preview = the first latent frame through the MLX decoder (loaded
   and freed for it); `decode.upsample` with the upsampler loaded for that step only.
6. **Decode**: streamer and prompt freed and `mx.clear_cache()` first; sound first (audio VAE + vocoder on MLX,
   float32, freed), then `decode_video` chunk by chunk straight into `encode_video`, with progress "Decoding video ·
   40%" and Cancel between chunks, the last 25 frames kept for a long video's tail. The decoder's cache is what the
   budget has left after the decoder's own 5.5 GB (16 GB budget: 2.1–3.6 GB, 24 GB: 6.4–8.9 GB, a big Mac
   unbounded in practice), so big Macs are not 4× slower.
7. **A cancelled or failed encode deletes the partial MP4** (`_removed_on_failure`, also on the torch path).

The text encoder, connectors, transformer, upsampler, VAE decoder, audio VAE and vocoder never load on torch on this
plan. The prepared files count in the model's size (`GET /api/models` `size_gb`, the disk summary) and are deleted
with the model (`models.prepared`, `models.remove`).

### Measured (M5 Ultra, budgets simulated as `memory.usable` / MLX limit / MPS fraction = 2/3 of the RAM)

Baseline (Python, torch, the app's server modules, MLX imported, the weightless pipelines): **0.37 GB**; with the
torch VAE encoder for image to video **0.97 GB**. So the baseline does not decide 16 GB; the refine stage does.

1280×704, 24 fps, Best (two-stage), seed 7, fictional scenes: text to video "a red wooden fishing boat beside an
empty pier at dawn", image to video from the app's example `start-1.jpg` (forest lake, no people). Peak = process
physical footprint (all of Python, torch and MLX), sampled every 0.1 s, per progress stage. Time = whole job with the
prepared files present and the weights in the page cache (first time: + 68 s preparation).

| Clip | Budget (job's GB) | Resident blocks | Prompt | Draft | Refine | Decode (cache) | **Peak** | Time: draft / refine / decode / **total** |
|---|---|---|---|---|---|---|---|---|
| text, 5 s | 16 GB Mac (10.7) | 11 | 5.4 | 8.3 | 9.9 | 6.9 (3.6) | **9.9** | 10.8 / 20.4 / 33.0 / **67 s** |
| image, 5 s | 16 GB Mac (10.7) | 9 | 6.4 | 9.2 | 10.9 | 7.2 (2.2) | **10.9** | 11.6 / 21.1 / 37.5 / **75 s** |
| image, 10 s (one clip since `is_long`'s own cap, final code) | 16 GB Mac (10.7) | 0 | 6.4 | 6.3 | 9.7 | 7.2 (2.1) | **9.7** | 24.0 / 54.8 / 80.7 / **171 s** (+ 68 s first-time preparation) |
| image, 11 s | 16 GB Mac (10.7) | 0 | 6.4 | 6.5 | 10.2 | 7.2 (2.1) | **10.2** | 25.7 / 60.5 / 90.8 / **181 s** |
| text, 15 s | 16 GB Mac (10.7) | 2 | 5.4 | 5.9 | 11.4 | 7.3 (2.6) | **11.4** | 36.9 / 93.8 / 114.0 / **249 s** |
| image, 15 s | 16 GB Mac (10.7) | 0 | 6.2 | 7.0 | **12.2** | 7.3 (2.2) | **12.2: does not fit** | 39.0 / 94.8 / 113.4 / **251 s** |
| text, 5 s (re-run, final code) | 24 GB Mac (16) | 24 | 5.4 | 13.2 | 14.8 | 12.3 (8.9) | **14.8** | 10.8 / 20.8 / 25.4 / **61 s** |
| text, 5 s (first run) | 24 GB Mac (16) | 29 * | 5.7 | 15.2 | 16.7 | 12.4 (8.9) | **16.7** | 10.8 / 20.6 / 24.7 / **60 s** |
| image, 5 s | 24 GB Mac (16) | 23 | 6.0 | 14.6 | 16.1 | 12.3 (7.5) | **16.1** | 11.3 / 20.9 / 25.9 / **62 s** |
| text, 15 s | 24 GB Mac (16) | 12 * | 5.8 | 9.8 | 15.3 | 12.4 (8.0) | **15.3** | 38.8 / 108.0 / 106.2 / **257 s** |
| image, 15 s | 24 GB Mac (16) | 10 * | 6.2 | 10.8 | 16.4 | 12.5 (7.5) | **16.4** | 38.6 / 93.8 / 84.4 / **221 s** |
| torch full (app today), image, 5 s | 256 GB | — | — | 72.6 | 78.6 | 72.6 | **78.6** | 13.0 / 28.1 (+9.7 upsample) / 1.2 / **52 s + 53 s load** |
| torch `stream` (before), text, 5 s (LOW_MEMORY.md) | 24 GB Mac (16) | — | | | | | 18.2 | **76 s** |

\* runs before the activation estimate was raised (2.5 → 4.0 → 4.5 GB at 5 s): those filled the budget with more
resident blocks and overshot it by up to 1.8 GB. The 4.0 runs land 0.1–0.3 GB above the budget; the shipped 4.5
keeps one 0.39 GB block fewer resident. Re-run with it (text 5 s at 24 GB): 24 resident, 14.8 GB, 1.2 GB under the
budget, same time; the 15 s rows were not re-run (each ~4 min). Resident blocks do not change the result: the 16 and 24 GB clips
are **bit-identical** (same MP4 bytes), as streamed = resident in step 1. Per-second cost at the refine stage
(0 resident): text 0.49 GB/s, image 0.58 GB/s → `gb_per_s` 0.6.

Long video (`long_video.run` on the MLX plan, image to video, same start picture and seed). A long video's later
clips carry the previous clip's last second and the anchor picture: they peak ~4 GB above a first clip of the same
length with no block resident, so `memory.CONDITION_S` = 7 s is added for them (resident blocks and `clip_cap`).
Earlier settings (2.5 s) are kept in the table for the record.

| Video | Budget | Clips | Clip 1 refine | Later clips refine | **Peak** | Time |
|---|---|---|---|---|---|---|
| 30 s, `CONDITION_S` 0 (first try) | 24 GB Mac (16) | 3 × 10.7 s | 15.3 (13 resident) | 17.5 / 17.6 (9 resident) | 17.6: 1.6 over | 475 s |
| 30 s, 2.5 | 24 GB Mac (16) | 3 × 10.7 s | 15.2 | 16.8 / 17.0 (7 resident) | 17.0: 1.0 over | 473 s |
| **30 s, 7 (shipped)** | 24 GB Mac (16) | 3 × 10.7 s | 15.0 | 14.1 / 14.3 (0 resident) | **15.0** | **477 s** (clip ~155 s, join 7.5 s) |
| 20 s, 2.5 (cap 8 s) | 16 GB Mac (10.7) | 3 × 7.3 s | 10.2 | 12.6 / 12.7 (0 resident) | 12.7: 2.0 over | 364 s |
| **10 s, 7 (shipped, cap 5 s; since the review fixes a 10 s video is one clip, so this is how a 12 s+ video's clips run)** | 16 GB Mac (10.7) | 3 × 4 s | 10.1 | 11.0 / 11.1 (0 resident) | **11.1: 0.4 over** | **205 s** |

Continuity on the MLX plan holds as on torch (`docs/mlx-video/app-long-30s-joins.jpg`: a frame of each clip, and
frames 255–259 and 487–491 around the two joins): the same lake, trees and mist, the camera keeps pushing in. Mean
absolute change between consecutive frames at the joins 1.2–1.6 (of 255), against a median of 1.5 and a maximum of
2.8 over the whole 30 s: no jump. Joined length 30.04 s (721 frames).

### MLX against the torch path (same seed, image to video 5 s)

`docs/mlx-video/app-mlx-vs-torch.jpg` (frames 0 / 30 / 60 / 90 / 120; torch full, MLX at 24 GB, MLX at 16 GB).

| | PSNR per frame, mean (min) | SSIM luma, mean (min) | audio correlation | loudness |
|---|---|---|---|---|
| MLX q8 vs torch full | 31.7 dB (28.0) | 0.958 (0.938) | 0.72 | +0.2 dB |
| MLX at 16 GB vs at 24 GB | identical (∞) | 1.000 | 1.00 | 0 |

By eye: the same lake, trees, mist and slow push-in in every frame; the MLX clip's mist is a touch lighter in the
far trees. Closer than step 1's ferry clip (23 dB): a calm scene amplifies the kernels' bf16 rounding less than a
turning head.

### Verdict

- **24 GB: yes.** Single clips up to 15 s, text and image to video, stay within the job's 16 GB (15.3–16.7 GB process
  peak; 18 GB is what a 24 GB Mac leaves a job), in 60–62 s for 5 s (the torch stream plan: 76 s at 18.2 GB) and
  221–257 s for 15 s on this GPU. A 30 s long video peaks at 15.0 GB in 8 min. A video up to 15 s is one clip
  (`clip_cap(later=False)`); a longer one joins clips of up to **13 s** (`clip_cap`: a later 15 s clip of a long
  video would need ~16.6 GB), so 60 s is 5 clips (as before: 5).
- **16 GB: yes for 5 s clips, at the edge for longer videos.** A 5 s clip peaks at 9.9 (text) / 10.9 (image) GB
  against the 10.7 GB working set and the 12 GB a 16 GB Mac leaves a job; a single 11 s clip fits (10.2 GB), 15 s
  does not (12.2). So a video up to **11 s** is one clip there (`long_video.is_long` uses `clip_cap(model,
  later=False)`: 7 + 0.6 × 6 = 10.6 GB ≤ 10.7; measured 10 s: 9.7 GB, 171 s, against 205 s for the same 10 s as three
  joined clips before). A long video's later clips peak 11.0–11.1 GB even at 4–5 s (0.4 GB over the working set,
  under 12), so a video longer than 11 s is joined from clips of **5 s** (`memory.clip_cap`, its floor: even a later
  5 s clip counts as 12 s and does not fit): 12 s = 3 clips, 60 s = 15. `GET /api/models` reports both:
  `single_clip_seconds` (one clip up to this: 11) and `clip_seconds` (the clips of a joined video: 5); the Video
  screen and `long_video` follow them. The queue waits for a later clip's memory as for a clip `CONDITION_S` longer
  (`memory.need(later=True)`). 32 GB and up: 15 s for both.
- Not measured: a real 16 / 24 GB Mac (6–8× slower GPU; the streamed blocks read from its SSD every step: ~15 GB
  per step with 9–11 of the 48 0.39 GB blocks resident, 18.7 GB with none, ~180 GB for a 5 s Best clip in all,
  `Model.drive_gb`; swap). The first
  time estimate (`Model.seconds["mlx-q8"]`) scales by GPU cores and is replaced by the Mac's own runs.

### Risks

- The 16 GB peaks sit at the working set (±0.3 GB). macOS treats it as a guide, and other apps share the 16 GB: a
  browser with many tabs may push the Mac into swap. Lowering `ACTIVATIONS_GB` would buy speed on 24 GB, never do it
  for 16.
- Activations are estimated, not measured per job: a shape far from 1280×704 scales by pixels only.
- The decode is the slowest stage on small budgets (2 GB cache: ~7.5 s per second of clip here, 6–8× that on a
  base GPU). 
- diffusers internals: the pipelines are built without their text encoder and with meta modules; `_execution_device`
  is overridden; an update of diffusers' LTX2 pipelines (e.g. a new use of `self.text_encoder` or `self.vocoder`) can
  break this path. Failures while preparing or building the pipelines fall back to the torch plan; one inside the
  steps or the decode still fails the video.
- The prepared files (29.6 GB) need room on the models drive; `prequant` checks first and says so.

## Files and clean-up

Step 2 wrote latents, frames and clips (≈2.5 GB) to the scratchpad and deleted them after the runs. The experiment wrote only to the scratchpad: captured inputs (35 MB), clips and logs. The temporary pre-quantized
block files (10 + 11 + 19 GB on the internal SSD) were deleted after the runs. The installed model was only read.
Step 2 · text likewise: reference and MLX outputs (~1 GB) and the exported encoder layers (10.8 + 5.7 GB) in the
scratchpad, deleted after the runs.
Step 2 · wiring: the runs used a scratch home whose models folder linked to the installed weights (read only); the
prepared files the app wrote there (30 GB) and every clip were deleted after the runs; the same for the two re-runs after the review fixes (10 s image at 16 GB, 5 s text at 24 GB). The owner's models folder got
no `mlx-video/` folder. Kept: the two sheets in `docs/mlx-video/` (`app-mlx-vs-torch.jpg`, `app-long-30s-joins.jpg`).
