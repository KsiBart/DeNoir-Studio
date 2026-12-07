"""The low-memory video plan mlx-q8 (docs/MLX_VIDEO.md; run by engines/ltx_video.py): LTX-2.5's denoising transformer on MLX, 8-/4-bit, with
optional block streaming, called from the diffusers pipeline in place of the PyTorch transformer.

The MLX model code comes from ltx-core-mlx (dgrauet/ltx-2-mlx, MIT), copied into vendor/ with its licence; no extra
dependency. prequant.py writes the pre-quantized block files that blocks.Streamer reads.
"""
