"""The MLX decoders (engines/mlx_video/decode.py) against diffusers on tiny random models, both on the CPU in float32:
config-driven construction, key maps, conv layouts, diffusers' framewise + spatial tiling, the vocoder's BWE path and
the latent upsampler. Skipped without mlx."""

import json

import pytest

pytest.importorskip("mlx.core")

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from atelier.engines.mlx_video import decode as D  # noqa: E402


@pytest.fixture(autouse=True)
def cpu():
    mx.set_default_device(mx.cpu)
    torch.manual_seed(0)


def _save(model, folder, randomize=True):
    """Every weight a random value (the init leaves some at zero), the module's buffers as they are, then the
    diffusers folder layout: config.json + a safetensors file."""
    with torch.no_grad():
        if randomize:
            for p in model.parameters():
                p.copy_(torch.randn_like(p) * 0.1)
    folder.mkdir()
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(dict(model.config)))
    return folder


def _cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


def _snr(ref, x):
    ref, x = np.asarray(ref, np.float64), np.asarray(x, np.float64)
    return 10 * np.log10((ref**2).sum() / ((ref - x) ** 2).sum())


def test_video_decoder_tiled_matches_diffusers(tmp_path):
    from diffusers import AutoencoderKLLTX2Video

    vae = AutoencoderKLLTX2Video(
        latent_channels=8, block_out_channels=(8, 16, 32, 32), decoder_block_out_channels=(8, 16, 16, 32),
        layers_per_block=(1, 1, 1, 1, 1), decoder_layers_per_block=(1, 1, 1, 2, 1),
        decoder_inject_noise=(False,) * 5, spatio_temporal_scaling=(True,) * 4, decoder_spatio_temporal_scaling=(True,) * 4,
        upsample_residual=(False,) * 4, upsample_factor=(2, 2, 1, 2),
        upsample_type=("spatiotemporal", "spatiotemporal", "temporal", "spatial"),
        downsample_type=("spatial", "temporal", "spatiotemporal", "spatiotemporal"),
        spatial_compression_ratio=32, temporal_compression_ratio=8, decoder_causal=False, decoder_spatial_padding_mode="zeros",
        timestep_conditioning=False).eval()
    dec = D.load_video_decoder(_save(vae, tmp_path / "vae"), mx.float32)

    vae.enable_tiling()  # as engines/ltx_video.py
    vae.use_framewise_decoding = True
    z = torch.randn(1, 8, 4, 6, 20)  # 25 frames; 640 px wide: three 512 px tiles per row, so both blends run
    with torch.no_grad():
        want = vae.decode(z, return_dict=False)[0]
    want = ((want[0] / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 3, 0).numpy()
    chunks = list(D.decode_video(dec, z))
    got = torch.cat(chunks).numpy()
    assert [len(c) for c in chunks] == [9, 8, 8] and got.shape == want.shape == (25, 192, 640, 3)
    diff = np.abs(got.astype(int) - want.astype(int))
    assert diff.max() <= 1 and diff.mean() < 0.01, (diff.max(), diff.mean())
    small = torch.randn(1, 8, 2, 3, 4)  # one decoder call per time step, no spatial tiles
    with torch.no_grad():
        want = vae.decode(small, return_dict=False)[0]
    want = ((want[0] / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 3, 0).numpy()
    got = torch.cat(list(D.decode_video(dec, small))).numpy()
    assert got.shape == want.shape == (9, 96, 128, 3) and np.abs(got.astype(int) - want.astype(int)).max() <= 1
    vae.disable_tiling()  # the draft preview: the first latent frame alone, in one piece (tiles blend 512 px seams)
    with torch.no_grad():
        want = vae.decode(z[:, :, :1], return_dict=False)[0]
    want = ((want[0, :, 0] / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    got = D.first_frame(dec, z)
    assert got.dtype == np.uint8 and got.shape == want.shape == (192, 640, 3)
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 1


def test_audio_decoder_and_vocoder_match_diffusers(tmp_path):
    from diffusers import AutoencoderKLLTX2Audio
    from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE

    avae = AutoencoderKLLTX2Audio(base_channels=32, num_res_blocks=1).eval()
    voc = LTX2VocoderWithBWE(hidden_channels=128, bwe_hidden_channels=64, upsample_factors=[5, 2, 2, 2, 2, 2],
                             upsample_kernel_sizes=[11, 4, 4, 4, 4, 4], bwe_upsample_factors=[6, 5, 2, 2, 2],
                             bwe_upsample_kernel_sizes=[12, 11, 4, 4, 4], act_fn="snakebeta", bwe_act_fn="snakebeta",
                             antialias=True, bwe_antialias=True, final_act_fn=None, final_bias=False,
                             bwe_final_act_fn=None, bwe_final_bias=False, num_mel_channels=64).eval()
    with torch.no_grad():  # the STFT and mel bases are zero buffers until the checkpoint fills them
        voc.mel_stft.mel_basis.copy_(torch.rand_like(voc.mel_stft.mel_basis) * 0.1)
        for b in (voc.mel_stft.stft_fn.forward_basis, voc.mel_stft.stft_fn.inverse_basis):
            b.copy_(torch.randn_like(b) * 0.05)
        for name, p in voc.named_parameters():
            p.copy_(torch.randn_like(p) * (0.3 if "alpha" in name or "beta" in name else 0.05))
    aud = D.load_audio_decoder(_save(avae, tmp_path / "audio_vae"), mx.float32)
    vocoder = D.load_vocoder(_save(voc, tmp_path / "vocoder", randomize=False))

    z = torch.randn(1, 8, 12, 16)
    with torch.no_grad():
        mel = avae.decode(z, return_dict=False)[0]
        want = voc(mel)
    got_mel = np.array(aud.decode(D.to_mx(z)))
    assert got_mel.shape == tuple(mel.shape) == (1, 2, 45, 64)
    assert _cos(got_mel, mel.numpy()) > 0.9999
    got = D.decode_audio(aud, vocoder, z)
    assert got.dtype == torch.float32 and got.shape == want.shape and vocoder.sample_rate == 48000
    assert _snr(want.numpy(), got.numpy()) > 90  # dB: 125 here; ltx-core-mlx's own UpSample1d gave 47 (21 on the real model)


def test_upsampler_matches_diffusers(tmp_path):
    from diffusers import LTX2LatentUpsamplerModel

    ref = LTX2LatentUpsamplerModel(in_channels=16, mid_channels=64, num_blocks_per_stage=1, use_rational_resampler=False).eval()
    up = D.load_upsampler(_save(ref, tmp_path / "latent_upsampler"), mx.float32)
    z = torch.randn(1, 16, 3, 4, 6)
    with torch.no_grad():
        want = ref(z)
    got = D.upsample(up, z)
    assert got.shape == want.shape == (1, 16, 3, 8, 12) and got.dtype == z.dtype
    assert _cos(got.numpy(), want.numpy()) > 0.9999


def test_bfloat16_round_trip():
    t = torch.randn(3, 5).to(torch.bfloat16)
    assert torch.equal(D.to_torch(D.to_mx(t)), t)


def test_config_drift_fails_loudly(tmp_path):
    from diffusers import LTX2LatentUpsamplerModel

    ref = LTX2LatentUpsamplerModel(in_channels=16, mid_channels=64, num_blocks_per_stage=1, use_rational_resampler=False)
    folder = _save(ref, tmp_path / "up")
    c = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps(c | {"num_blocks_per_stage": 2}))
    with pytest.raises(RuntimeError, match="no weights"):
        D.load_upsampler(folder)
