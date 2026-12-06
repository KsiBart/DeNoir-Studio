"""The MLX transformer (engines/mlx_video) against diffusers' LTX2VideoTransformer3DModel on a tiny random model, both
on the CPU: key map, timestep / cross-timestep semantics, RoPE coords, per-token (image) timesteps. Skipped unless the
mlx-video dependency group is installed."""

import json

import pytest

pytest.importorskip("ltx_core_mlx")


def test_tiny_model_matches_diffusers(tmp_path):
    import mlx.core as mx
    import numpy as np
    import torch
    from diffusers import LTX2VideoTransformer3DModel
    from safetensors.torch import save_file

    from atelier.engines.mlx_video import transformer as T

    mx.set_default_device(mx.cpu)
    torch.manual_seed(0)
    cfg = dict(num_attention_heads=4, attention_head_dim=32, cross_attention_dim=128, audio_num_attention_heads=4,
               audio_attention_head_dim=16, audio_cross_attention_dim=64, num_layers=2, caption_channels=128,
               ff_bias=False, audio_ff_bias=True, gated_attn=True, audio_gated_attn=True, cross_attn_mod=True,
               audio_cross_attn_mod=True, use_prompt_adaln_single=True, use_keyframes_abs_pos_embedding=True, use_prompt_embeddings=False,
               perturbed_attn=True, qk_norm="rms_norm_across_heads", rope_type="split", rope_double_precision=False,
               cross_attn_timestep_scale_multiplier=1000)
    ref = LTX2VideoTransformer3DModel(**cfg).to(torch.bfloat16).eval()
    with torch.no_grad():  # the random init leaves some tables at zero; give every weight a value
        for prm in ref.parameters():
            prm.copy_(torch.randn_like(prm) * 0.05)
    (tmp_path / "transformer").mkdir()
    save_file({k: v.contiguous() for k, v in ref.state_dict().items()}, tmp_path / "transformer" / "model.safetensors")
    (tmp_path / "transformer" / "config.json").write_text(json.dumps(dict(ref.config)))
    model = T.load(tmp_path, "bf16", log=lambda *_: None)

    B, F, H, W, Na, Nt = 1, 3, 4, 6, 10, 7
    n = F * H * W
    kw = dict(hidden_states=torch.randn(B, n, 128, dtype=torch.bfloat16),
              audio_hidden_states=torch.randn(B, Na, 128, dtype=torch.bfloat16),
              encoder_hidden_states=torch.randn(B, Nt, 128, dtype=torch.bfloat16),
              audio_encoder_hidden_states=torch.randn(B, Nt, 64, dtype=torch.bfloat16),
              encoder_attention_mask=torch.ones(B, Nt), audio_encoder_attention_mask=torch.ones(B, Nt),
              video_coords=ref.rope.prepare_video_coords(B, F, H, W, "cpu", fps=24.0),
              audio_coords=ref.audio_rope.prepare_audio_coords(B, Na, "cpu"), use_cross_timestep=True)
    t = torch.tensor([700.0])
    per_token = (t[:, None] * torch.cat([torch.zeros(B, H * W), torch.ones(B, n - H * W)], 1))  # image: frame 0 clean
    for timestep in (t, per_token):
        with torch.no_grad():
            want = ref(timestep=timestep, audio_timestep=t, sigma=t, return_dict=False, **kw)
        got = T.TorchShim(model)(timestep=timestep, audio_timestep=t, sigma=t, return_dict=False, **kw)
        for g, w in zip(got, want):
            g, w = g.float().cpu().numpy().ravel(), w.float().numpy().ravel()
            cos = g @ w / (np.linalg.norm(g) * np.linalg.norm(w))
            assert cos > 0.999, cos
