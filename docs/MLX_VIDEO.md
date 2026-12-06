# LTX-2.5 on MLX (feasibility test, 2026-12-06)

Question (owner-approved test): can the video model's denoising transformer run on Apple's MLX with 8-/4-bit weights,
so a video fits a 16 GB Mac (~10 GB for the job) and runs comfortably on 24 GB? Today the full path peaks at 80 GB
for 5 s and the streamed low-memory path at 18.2 GB (docs/LOW_MEMORY.md); diffusers cannot quantize video on Mac.

Code (experiment, **not wired into the app**): `atelier/engines/mlx_video/` (`transformer.py`, `blocks.py`),
`scripts/mlx_video_bench.py`, `scripts/mlx_video_run.sh`, `scripts/mlx_video_compare.py`,
`tests/test_mlx_video.py`. Since step 2 the MLX code is vendored (`atelier/engines/mlx_video/vendor/`), no extra dependency.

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
| VAE decode, audio VAE, vocoder, upsampler on MLX | ltx-core-mlx has all four with tiled decode: key maps from the diffusers files, verify against torch, decode straight to uint8 frames into the encoder (no float32 copy of the clip) | 3–4 |
| Text encoder (Gemma) + connectors on MLX | ltx-core-mlx has the Gemma encoder and the connectors: key maps, 8-/4-bit, verify embeddings; removes the 24 GB torch stream per prompt and torch's buffers | 3 |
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
- The only change to the copied files: the absolute imports `ltx_core_mlx.` / `mlx_arsenal.diffusion` point into
  `vendor/`. NOTICE.md names both. The dependency group `mlx-video` and its git source are gone from
  `pyproject.toml`; `uv.lock` drops ltx-core-mlx, mlx-arsenal and mlx-lm. Nothing new from PyPI is needed: `mlx`
  0.32.5 already comes with mflux. mlx-lm is only imported lazily by `GemmaLanguageModel.load/.generate`
  (`base_encoder.py`, mlx-lm's own Gemma loader and prompt enhancement); pin `mlx-lm==0.32.2` only if the text
  step uses those two.
- For the decode / text steps: import from `atelier.engines.mlx_video.vendor.ltx_core_mlx...` instead of
  `ltx_core_mlx...`. A module outside the vendored set: copy it from the same commit and rewrite its imports the
  same way.

**Block files on first use** (`prequant.ensure(snapshot, quant="q8"|"q4"|"mixed", progress=…)` → folder for
`blocks.Streamer`): `<models folder>/mlx-video/ltx-2.5-transformer-<quant>/` with `top.safetensors`,
`block00..47.safetensors` and `manifest.json` (format, source hash, quantization, bits of the top level and of every
block, block count, file sizes, seconds). The source hash covers the transformer's files by name, size and Hugging
Face blob id (sha256 of the content), so it is instant and changes when the model updates. A folder is reused only
when the manifest matches and every file has its recorded size; otherwise it is rewritten. Before writing: folders
of this model made from other weights and `.partial` leftovers are removed, then free space is checked (bf16 size ×
0.55 / 0.30 / 0.34 + 2 GB) with a sentence for people if it is short. Writing goes to `.<name>.partial/`, the
manifest last, then one rename; any exception (Cancelled from `progress`, a crash, a full disk) removes the partial
folder. `progress(fraction, "Preparing the video model for this Mac (once)")` after every block. Mixed = Strata #1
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

## Files and clean-up

The experiment wrote only to the scratchpad: captured inputs (35 MB), clips and logs. The temporary pre-quantized
block files (10 + 11 + 19 GB on the internal SSD) were deleted after the runs. The installed model was only read.
