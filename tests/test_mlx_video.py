"""The MLX transformer (engines/mlx_video) against diffusers' LTX2VideoTransformer3DModel on a tiny random model, both
on the CPU: key map, timestep / cross-timestep semantics, RoPE coords, per-token (image) timesteps. Then the vendored code
and the pre-quantized block files (engines/mlx_video/prequant.py)."""

import json

import pytest

pytest.importorskip("mlx.core")


def _tiny(tmp_path):
    """A tiny random LTX-2 transformer saved as the app's diffusers snapshot (transformer/ folder), and diffusers' model."""
    import mlx.core as mx
    import torch
    from diffusers import LTX2VideoTransformer3DModel
    from safetensors.torch import save_file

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
    (tmp_path / "transformer").mkdir(parents=True)
    save_file({k: v.contiguous() for k, v in ref.state_dict().items()}, tmp_path / "transformer" / "model.safetensors")
    (tmp_path / "transformer" / "config.json").write_text(json.dumps(dict(ref.config)))
    return ref


def test_tiny_model_matches_diffusers(tmp_path):
    import numpy as np
    import torch

    from atelier.engines.mlx_video import transformer as T

    ref = _tiny(tmp_path)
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


# --- vendored code ----------------------------------------------------------------------------------------------

def test_vendored_code_imports_without_the_git_packages():
    """Every part the video path needs imports from vendor/, nothing reaches for the old packages, licences ship."""
    import importlib
    import sys
    from pathlib import Path

    from atelier.engines.mlx_video import vendor

    v = "atelier.engines.mlx_video.vendor.ltx_core_mlx."
    for m in ("model.transformer.model", "model.video_vae.video_vae", "model.audio_vae.audio_vae",
              "model.audio_vae.vocoder", "model.upsampler.model", "text_encoders.gemma.encoders.gemma4_encoder",
              "text_encoders.gemma.encoders.base_encoder", "text_encoders.gemma.embeddings_connector"):
        importlib.import_module(v + m)
    import atelier.engines.mlx_video.transformer  # noqa: F401

    assert not [m for m in sys.modules if m.split(".")[0] in ("ltx_core_mlx", "mlx_arsenal", "mlx_lm")]
    root = Path(vendor.__file__).parent
    old = ("from ltx_core_mlx", "import ltx_core_mlx", "from mlx_arsenal", "import mlx_arsenal", "from mlx_lm", "import mlx_lm")
    ours = [*root.parent.glob("*.py"), *root.parents[3].glob("scripts/mlx_video_*.py")]  # the port and its scripts
    assert len(ours) >= 8
    for f in [*root.rglob("*.py"), *ours]:
        for line in f.read_text().splitlines():
            assert not line.lstrip().startswith(old), (f, line)
    from atelier.engines.mlx_video.vendor.ltx_core_mlx.text_encoders.gemma import GemmaLanguageModel

    with pytest.raises(RuntimeError, match="mlx-lm"):  # needs mlx-lm, not installed: says so instead
        GemmaLanguageModel("unused").load()
    assert "MIT License" in (root / "ltx_core_mlx" / "LICENSE").read_text()
    assert "Apache License" in (root / "mlx_arsenal" / "LICENSE").read_text()
    assert (root / "ltx_core_mlx/text_encoders/gemma/encoders/prompts/gemma_i2v_system_prompt.txt").is_file()
    repo = root.parents[3]
    assert "engines/mlx_video/vendor" in (repo / "NOTICE.md").read_text()
    assert "ltx-core-mlx" not in (repo / "pyproject.toml").read_text()


# --- pre-quantized block files ----------------------------------------------------------------------------------

def test_prequant_streams_like_the_resident_model(tmp_path):
    """Real export of the tiny model: the files written once, reused the second time, and streaming them gives the
    resident quantized model's output exactly."""
    import numpy as np
    import torch

    from atelier.engines.mlx_video import blocks as B
    from atelier.engines.mlx_video import prequant as P
    from atelier.engines.mlx_video import transformer as T

    snap = tmp_path / "snap"
    ref = _tiny(snap)
    calls, seen = [], []

    def export(*a, **k):
        calls.append(a[1])
        return B.export(*a, **k)

    quiet = lambda *_: None
    out = P.ensure(snap, "q8", root=tmp_path / "mlx", progress=lambda f, s: seen.append(f), log=quiet, export=export)
    assert out == tmp_path / "mlx" / "ltx-2.5-transformer-q8" and calls == ["q8"]
    assert seen[0] == 0 and seen[-1] == 1.0 and seen == sorted(seen)
    m = json.loads((out / "manifest.json").read_text())
    assert m["blocks"] == 2 and m["bits"] == {"top": 8, "blocks": [8, 8]} and m["source"] == P.source_hash(snap)
    assert set(m["files"]) == {"top.safetensors", "block00.safetensors", "block01.safetensors"}
    assert P.ensure(snap, "q8", root=tmp_path / "mlx", log=quiet, export=export) == out and calls == ["q8"]
    assert not list((tmp_path / "mlx").glob(".*partial"))

    B_, F, H, W, Na, Nt = 1, 2, 2, 2, 4, 3
    kw = dict(hidden_states=torch.randn(B_, F * H * W, 128, dtype=torch.bfloat16),
              audio_hidden_states=torch.randn(B_, Na, 128, dtype=torch.bfloat16),
              encoder_hidden_states=torch.randn(B_, Nt, 128, dtype=torch.bfloat16),
              audio_encoder_hidden_states=torch.randn(B_, Nt, 64, dtype=torch.bfloat16),
              encoder_attention_mask=torch.ones(B_, Nt), audio_encoder_attention_mask=torch.ones(B_, Nt),
              video_coords=ref.rope.prepare_video_coords(B_, F, H, W, "cpu", fps=24.0),
              audio_coords=ref.audio_rope.prepare_audio_coords(B_, Na, "cpu"), use_cross_timestep=True,
              timestep=torch.tensor([500.0]), sigma=torch.tensor([500.0]))
    want = T.TorchShim(T.load(snap, "q8", log=quiet))(**kw)
    s = B.Streamer(snap, out, "q8", resident=0)
    got = T.TorchShim(s.model, block_provider=s.provider, after_block=s.after)(**kw)
    assert s.stats["blocks"] == 2
    for g, w in zip(got, want):
        assert np.array_equal(g.float().cpu().numpy(), w.float().cpu().numpy())


def _fake_snapshot(path, layers=3, data=b"x" * 1000):
    (path / "transformer").mkdir(parents=True, exist_ok=True)
    (path / "transformer" / "config.json").write_text(json.dumps({"num_layers": layers}))
    (path / "transformer" / "model.safetensors").write_bytes(data)
    return path


def _fake_export(calls, fail_at=None):
    def export(snapshot, quant, out, log=print, progress=None):
        calls.append(quant)
        out.mkdir(parents=True)
        (out / "top.safetensors").write_bytes(b"t" * 10)
        n = json.loads((snapshot / "transformer" / "config.json").read_text())["num_layers"]
        for i in range(n):
            if i == fail_at:
                raise KeyboardInterrupt("stopped")  # a cancel, a crash, a full disk: anything that is not a return
            (out / f"block{i:02d}.safetensors").write_bytes(b"b" * (100 + i))
            if progress:
                progress(i + 1, n)
        return out
    return export


def test_prequant_rebuilds_only_when_needed(tmp_path):
    import os

    from atelier.engines.mlx_video import prequant as P

    snap, root, calls = _fake_snapshot(tmp_path / "snap"), tmp_path / "mlx", []
    exp = _fake_export(calls)
    q8 = P.ensure(snap, "q8", root=root, export=exp)
    P.ensure(snap, "q8", root=root, export=exp)
    assert calls == ["q8"]
    mixed = P.ensure(snap, "mixed", root=root, export=exp)  # each quantization its own folder, both kept
    assert calls == ["q8", "mixed"] and q8.is_dir() and mixed.is_dir()
    assert json.loads((mixed / "manifest.json").read_text())["bits"] == {"top": 16, "blocks": [8, 8, 8]}

    (q8 / "block01.safetensors").write_bytes(b"short")  # a damaged file
    P.ensure(snap, "q8", root=root, export=exp)
    assert calls == ["q8", "mixed", "q8"]
    (q8 / "block02.safetensors").unlink()  # a missing file
    P.ensure(snap, "q8", root=root, export=exp)
    assert calls[-1] == "q8" and len(calls) == 4
    m = json.loads((q8 / "manifest.json").read_text())
    (q8 / "manifest.json").write_text(json.dumps(m | {"format": P.FORMAT - 1}))  # written by an older app
    P.ensure(snap, "q8", root=root, export=exp)
    assert len(calls) == 5

    old = P.source_hash(snap)
    f = snap / "transformer" / "model.safetensors"
    f.write_bytes(b"y" * 1000)  # the model updated: same size, new file
    os.utime(f, ns=(f.stat().st_atime_ns, f.stat().st_mtime_ns + 10**9))
    assert P.source_hash(snap) != old
    P.ensure(snap, "q8", root=root, export=exp)
    assert len(calls) == 6 and json.loads((q8 / "manifest.json").read_text())["source"] == P.source_hash(snap)
    assert not mixed.exists()  # made from the old weights: removed, not left taking space


def test_prequant_follows_hugging_face_blobs(tmp_path):
    """In the HF cache the files are links to blobs named by their sha256: a new blob is a new model."""
    from atelier.engines.mlx_video import prequant as P

    snap = _fake_snapshot(tmp_path / "snap")
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    for name in ("aaa", "bbb"):
        (blobs / name).write_bytes(b"z" * 1000)
    link = snap / "transformer" / "model.safetensors"
    link.unlink()
    link.symlink_to(blobs / "aaa")
    first = P.source_hash(snap)
    link.unlink()
    link.symlink_to(blobs / "bbb")
    assert P.source_hash(snap) != first


def test_prequant_cleans_up_after_a_failure(tmp_path):
    from atelier.engines.mlx_video import prequant as P

    snap, root, calls = _fake_snapshot(tmp_path / "snap"), tmp_path / "mlx", []
    with pytest.raises(KeyboardInterrupt):
        P.ensure(snap, "q8", root=root, export=_fake_export(calls, fail_at=1))
    assert list(root.iterdir()) == []

    class Cancelled(Exception):
        pass

    def cancel(fraction, stage):
        assert stage == P.STAGE
        if fraction > 0.5:
            raise Cancelled
    with pytest.raises(Cancelled):
        P.ensure(snap, "q4", root=root, progress=cancel, export=_fake_export(calls))
    assert list(root.iterdir()) == []

    (root / ".ltx-2.5-transformer-q8.partial").mkdir()  # left by a crash
    (root / ".ltx-2.5-transformer-q8.partial" / "block00.safetensors").write_bytes(b"x")
    P.ensure(snap, "q8", root=root, export=_fake_export(calls))
    assert sorted(p.name for p in root.iterdir()) == ["ltx-2.5-transformer-q8"]
    with pytest.raises(ValueError):
        P.ensure(snap, "q3", root=root, export=_fake_export(calls))


def test_prequant_checks_free_disk_first(tmp_path, monkeypatch):
    import shutil
    from collections import namedtuple

    from atelier.engines.mlx_video import prequant as P

    snap, root, calls = _fake_snapshot(tmp_path / "snap"), tmp_path / "mlx", []
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(100 * P.GB, 99 * P.GB, P.GB))
    with pytest.raises(RuntimeError, match="needs 2 GB free"):
        P.ensure(snap, "q8", root=root, export=_fake_export(calls))
    assert calls == [] and list(root.iterdir()) == []
