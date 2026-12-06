"""Experiment (docs/MLX_VIDEO.md), not wired into the app: LTX-2.5's denoising transformer on MLX, 8-/4-bit, with
optional block streaming, called from the diffusers pipeline in place of the PyTorch transformer.

Needs the `mlx-video` dependency group (`uv sync --group mlx-video`): ltx-core-mlx from dgrauet/ltx-2-mlx (MIT),
pinned to one commit.
"""
