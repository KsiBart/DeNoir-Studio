# LTX-2.5 on MLX (feasibility test, 2026-12-06)

Question (owner-approved test): can the video model's denoising transformer run on Apple's MLX with 8-/4-bit weights,
so a video fits a 16 GB Mac (~10 GB for the job) and runs comfortably on 24 GB? Today the full path peaks at 80 GB
for 5 s and the streamed low-memory path at 18.2 GB (docs/LOW_MEMORY.md); diffusers cannot quantize video on Mac.

Code (experiment, **not wired into the app**): `atelier/engines/mlx_video/` (`transformer.py`, `blocks.py`),
`scripts/mlx_video_bench.py`, `scripts/mlx_video_run.sh`, `scripts/mlx_video_compare.py`,
`tests/test_mlx_video.py`. Dependency group `mlx-video` (`uv sync --group mlx-video`).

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
