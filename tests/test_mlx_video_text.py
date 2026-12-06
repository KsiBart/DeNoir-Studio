"""The MLX text encoder and connectors (engines/mlx_video/text.py) against transformers' Gemma-4 text tower and
diffusers' LTX2TextConnectors on tiny random weights, both on the CPU: key maps, left padding cropped to the prompt
(positions kept), sliding / full attention, k=v layers, per-token RMS norm, projections, registers, 8-bit. Skipped
without mlx."""

import json

import pytest

pytest.importorskip("mlx.core")

T, D = 16, 64  # padded length, hidden size
TYPES = ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"]


def _randomize(module, torch):
    with torch.no_grad():  # zero / one inits would hide a missing or misnamed weight
        for prm in module.parameters():
            prm.copy_(torch.randn_like(prm) * 0.1 + (1.0 if prm.ndim == 1 else 0.0))


def _cos(got, want):
    import numpy as np

    g, w = np.asarray(got, np.float64).reshape(len(got), -1), np.asarray(want, np.float64).reshape(len(want), -1)
    return (np.sum(g * w, 1) / (np.linalg.norm(g, axis=1) * np.linalg.norm(w, axis=1))).min()


@pytest.fixture
def tiny(tmp_path):
    import torch
    from diffusers import LTX2TextConnectors
    from safetensors.torch import save_file
    from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedTextModel

    torch.manual_seed(0)
    text = dict(model_type="gemma4_unified_text", vocab_size=300, hidden_size=D, intermediate_size=128,
                num_hidden_layers=len(TYPES), num_attention_heads=2, num_key_value_heads=2, num_global_key_value_heads=1,
                head_dim=32, global_head_dim=64, sliding_window=6, layer_types=TYPES, attention_k_eq_v=True,
                rms_norm_eps=1e-6, pad_token_id=0, rope_parameters={
                    "full_attention": {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.25},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}})
    cfg = Gemma4UnifiedTextConfig(**text)
    cfg._attn_implementation = "eager"
    lm = Gemma4UnifiedTextModel(cfg).to(torch.bfloat16).eval()
    _randomize(lm, torch)
    for layer in lm.layers:
        layer.layer_scalar.fill_(0.9)
    (tmp_path / "text_encoder").mkdir()
    save_file({f"model.language_model.{k}": v.contiguous() for k, v in lm.state_dict().items()},
              tmp_path / "text_encoder" / "model.safetensors")
    (tmp_path / "text_encoder" / "config.json").write_text(json.dumps({"model_type": "gemma4_unified", "text_config": text}))

    co = LTX2TextConnectors(caption_channels=D, text_proj_in_factor=len(TYPES) + 1, video_connector_num_attention_heads=4,
                            video_connector_attention_head_dim=32, video_connector_num_layers=2,
                            video_connector_num_learnable_registers=8, video_gated_attn=True,
                            audio_connector_num_attention_heads=4, audio_connector_attention_head_dim=16,
                            audio_connector_num_layers=2, audio_connector_num_learnable_registers=8, audio_gated_attn=True,
                            connector_rope_base_seq_len=64, rope_double_precision=False, rope_type="split",
                            per_modality_projections=True, video_hidden_dim=128, audio_hidden_dim=64,
                            proj_bias=True).to(torch.bfloat16).eval()
    _randomize(co, torch)
    (tmp_path / "connectors").mkdir()
    save_file({k: v.contiguous() for k, v in co.state_dict().items()}, tmp_path / "connectors" / "model.safetensors")
    (tmp_path / "connectors" / "config.json").write_text(json.dumps(dict(co.config)))

    lengths = (5, 11)  # left padded to T; the batch runs on the last 11 columns
    ids = torch.randint(1, 300, (2, T))
    mask = torch.zeros(2, T, dtype=torch.int64)
    for b, n in enumerate(lengths):
        mask[b, T - n:] = 1
        ids[b, :T - n] = 0
    return tmp_path, lm, co, ids, mask


def test_text_encoder_and_connectors_match_torch(tiny):
    import mlx.core as mx
    import mlx.nn
    import numpy as np
    import torch

    from atelier.engines.mlx_video import text

    mx.set_default_device(mx.cpu)
    snap, lm, co, ids, mask = tiny
    with torch.no_grad():
        hs = lm(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        want = torch.stack(hs, -1).flatten(2, 3)  # LTX2Pipeline._get_gemma_prompt_embeds
        wv, wa, wm = co(want, mask)

    for quant, floor in (("bf16", 0.999), ("q8", 0.97)):  # q8 on random weights: a smoke check (real model: the docs)
        hidden, m = text.Gemma(snap, quant).run(ids.numpy(), mask.numpy())
        got = np.array(text.pack(hidden).astype(mx.float32))
        assert len(hidden) == len(TYPES) + 1 and got.shape[1] == 11
        real = mask.numpy()[:, -11:].astype(bool)
        assert _cos(got[real], want[:, -11:].float().numpy()[real]) > floor, quant

        model = text.connectors(snap, quant)
        assert isinstance(model.text_embedding_projection.video_aggregate_embed, mlx.nn.QuantizedLinear) == (quant == "q8")
        assert isinstance(model.video_embeddings_connector.transformer_1d_blocks[0].ff.net[2], mlx.nn.QuantizedLinear) == (quant == "q8")
        v, a, mm = text.connect(model, text.pack(hidden), m, seq_len=T)
        assert np.array(mm).all() and wm.bool().all()
        assert _cos(np.array(v.astype(mx.float32)).reshape(-1, 128), wv.float().reshape(-1, 128)) > floor, quant
        assert _cos(np.array(a.astype(mx.float32)).reshape(-1, 64), wa.float().reshape(-1, 64)) > floor, quant

    # torch in, torch out: the torch prompt embeds through the MLX connectors
    gv, ga, gm = text.ConnectorsShim(text.connectors(snap, "bf16"), device="cpu")(want, mask)
    assert gv.dtype == torch.bfloat16 and gm.dtype == torch.int64
    assert _cos(gv.float().reshape(-1, 128), wv.float().reshape(-1, 128)) > 0.999
    assert _cos(ga.float().reshape(-1, 64), wa.float().reshape(-1, 64)) > 0.999


def test_export_streams_the_same_layers(tiny, tmp_path):
    import mlx.core as mx
    import numpy as np

    from atelier.engines.mlx_video import prequant as P
    from atelier.engines.mlx_video import text

    mx.set_default_device(mx.cpu)
    snap, _, _, ids, mask = tiny
    seen = []
    folder = P.ensure(snap, "q4", root=tmp_path / "mlx", part=P.TEXT, log=lambda *_: None,
                      progress=lambda f, stage: seen.append(f))  # as the app writes them: manifest, rename, clean-up
    assert folder.name == "ltx-2.5-text-encoder-q4" and seen[0] == 0 and seen[-1] == 1
    assert sorted(p.name for p in folder.glob("*.safetensors")) == [f"layer{i:02d}.safetensors" for i in range(len(TYPES))]
    m = json.loads((folder / "manifest.json").read_text())
    assert m["blocks"] == len(TYPES) and m["bits"] == {"blocks": [4] * len(TYPES)} and m["source"] == P.source_hash(snap, P.TEXT)
    stamp = (folder / "manifest.json").stat().st_mtime_ns
    assert P.ensure(snap, "q4", root=tmp_path / "mlx", part=P.TEXT, export=None) == folder  # current: reused
    assert (folder / "manifest.json").stat().st_mtime_ns == stamp
    (folder / "layer03.safetensors").unlink()  # incomplete: rewritten
    P.ensure(snap, "q4", root=tmp_path / "mlx", part=P.TEXT, log=lambda *_: None)
    assert (folder / "layer03.safetensors").is_file() and not list((tmp_path / "mlx").glob(".*partial"))
    with pytest.raises(ValueError):
        P.ensure(snap, "mixed", root=tmp_path / "mlx", part=P.TEXT)  # the text encoder has no mixed variant
    a, _ = text.Gemma(snap, "q4").run(ids.numpy(), mask.numpy())
    b, _ = text.Gemma(snap, "q4", folder).run(ids.numpy(), mask.numpy())
    assert all(np.array_equal(np.array(x.astype(mx.float32)), np.array(y.astype(mx.float32))) for x, y in zip(a, b))
