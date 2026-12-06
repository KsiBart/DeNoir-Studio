"""Third-party MLX code, copied in so the video engine ships without git-only dependencies.

ltx_core_mlx/  ltx-core-mlx 0.18.0 from github.com/dgrauet/ltx-2-mlx, packages/ltx-core-mlx at commit
               fb838fbdde30b8f93b6bdf27099528946181c524. MIT, Copyright (c) 2025 dgrauet (ltx_core_mlx/LICENSE).
               Only the modules the video path uses: the transformer, video VAE, audio VAE + vocoder, latent
               upsampler and the Gemma text encoder + connectors, with what they import.
mlx_arsenal/   diffusion/timestep.py of mlx-arsenal 0.19.0 (PyPI, github.com/dgrauet/mlx-arsenal). Apache-2.0
               (mlx_arsenal/LICENSE). Unmodified.

The changes to the copied files: absolute imports `ltx_core_mlx.` / `mlx_arsenal.diffusion` point here, and
`GemmaLanguageModel.load` / `.generate` (base_encoder.py), which imported mlx-lm (not a dependency of the app), raise
a RuntimeError saying so instead; the text path is engines/mlx_video/text.py and never calls them.
To update: copy the same modules from a newer commit, redo both changes, run tests/test_mlx_video*.py.
"""
