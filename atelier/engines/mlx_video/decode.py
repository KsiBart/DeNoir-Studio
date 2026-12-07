"""LTX-2.5's decoders on MLX (docs/MLX_VIDEO.md, step 2): the video VAE decoder, the audio VAE decoder with the
vocoder (bandwidth extension to 48 kHz), and the x2 latent upsampler of the two-stage mode.

The modules are ltx-core-mlx's (dgrauet/ltx-2-mlx, MIT). This file builds them from the installed diffusers
config.json files (so a config change fails loudly instead of loading into the wrong shapes), maps the diffusers
weight names onto them, and gives each a torch-in / torch-out function, so the diffusers pipeline can hand over the
latents it returns with output_type="latent":

  decode_video(dec, latents)  -> uint8 frames [n, H, W, 3], a temporal tile at a time (diffusers' tiling, streamed)
  decode_audio(aud, latents)  -> float32 waveform [B, 2, samples] at sample_rate(aud)
  upsample(up, latents)       -> the stage-2 latents
"""

import contextlib
import json
from collections.abc import Iterator
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from .vendor.ltx_core_mlx.model.audio_vae.audio_vae import AudioMidBlock, AudioUpBlock, AudioVAEDecoder, PerChannelStatistics, WrappedConv2d
from .vendor.ltx_core_mlx.model.audio_vae.bwe import HannSincResampler, MelSTFT, VocoderWithBWE
from .vendor.ltx_core_mlx.model.audio_vae.vocoder import Activation1d, BigVGANVocoder
from .vendor.ltx_core_mlx.model.upsampler.model import LatentUpsampler
from .vendor.ltx_core_mlx.model.video_vae.convolution import Conv3dBlock
from .vendor.ltx_core_mlx.model.video_vae.normalization import pixel_norm
from .vendor.ltx_core_mlx.model.video_vae.resnet import ResBlockStage
from .vendor.ltx_core_mlx.model.video_vae.sampling import DepthToSpaceUpsample, pixel_shuffle_3d, unpatchify_spatial
from .vendor.ltx_core_mlx.model.video_vae.video_vae import VideoDecoder
from mlx.utils import tree_flatten, tree_unflatten

CACHE_GB = 2.0  # see decode_video
STRIDE = {"spatiotemporal": (2, 2), "temporal": (1, 2), "spatial": (2, 1)}  # (spatial, temporal) factor


# --- torch <-> MLX ------------------------------------------------------------------------------------------------

def to_mx(t: torch.Tensor) -> mx.array:
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:  # numpy has no bfloat16: move the bits
        return mx.array(t.view(torch.int16).numpy()).view(mx.bfloat16)
    return mx.array(t.numpy())


def to_torch(a: mx.array) -> torch.Tensor:
    if a.dtype == mx.bfloat16:
        return torch.from_numpy(np.array(a.view(mx.int16))).view(torch.bfloat16)
    return torch.from_numpy(np.array(a))


@contextlib.contextmanager
def _cache(limit: int = 0):
    """MLX's buffer cache capped at `limit` bytes while a decoder runs, emptied after. Freed buffers parked there
    count in the process's memory (ltx-core-mlx #142: 44 -> 26 GB on one decode; here 10 -> 2.4 GB on audio), but
    with none at all every activation is a fresh Metal allocation, which made the video decode 5x slower."""
    previous = mx.set_cache_limit(limit)
    try:
        yield
    finally:
        mx.set_cache_limit(previous)
        mx.clear_cache()


# --- loading ------------------------------------------------------------------------------------------------------

def _config(folder: Path) -> dict:
    return json.loads((Path(folder) / "config.json").read_text())


def _layout(name: str, v: mx.array) -> mx.array:
    """PyTorch conv weights (out, in, *kernel) -> MLX (out, *kernel, in); ConvTranspose1d (in, out, k) -> (out, k, in)."""
    if v.ndim == 3 and ".ups." in f".{name}":
        v = v.transpose(1, 2, 0)
    elif v.ndim >= 3:
        v = v.transpose(0, *range(2, v.ndim), 1)
    return v


def _load(model: nn.Module, folder: Path, rename, dtype, keep=()) -> nn.Module:
    """Read the diffusers tensors `rename` maps (None: skip) into `model`. Every MLX parameter must be filled, except
    those under `keep` (left at their identity defaults), and every shape must fit. mx.load is lazy: skipped tensors
    (the encoders) are never read."""
    have = dict(tree_flatten(model.parameters()))
    weights = {}
    for f in sorted(Path(folder).glob("*.safetensors")):
        for k, v in mx.load(str(f)).items():
            if (n := rename(k)) is None:
                continue
            v = _layout(n, v)
            if n not in have or have[n].shape != v.shape:
                raise RuntimeError(f"{Path(folder).name}: {k} {v.shape} has no place in the MLX model ({n})")
            weights[n] = v
    if missing := sorted(k for k in set(have) - set(weights) if not k.startswith(keep or "\0")):
        raise RuntimeError(f"{Path(folder).name}: no weights for {missing[:6]}")
    model.update(tree_unflatten(list(weights.items())))
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model.eval()


# --- video VAE decoder --------------------------------------------------------------------------------------------

def load_video_decoder(folder: Path, dtype=mx.bfloat16) -> VideoDecoder:
    """snapshot/vae -> the MLX decoder, built from the diffusers config (diffusers' AutoencoderKLLTX2Video decoder)."""
    c = _config(folder)
    if any(c["decoder_inject_noise"]) or any(c["upsample_residual"]) or c["timestep_conditioning"] \
            or c["patch_size_t"] != 1 or not all(c["decoder_spatio_temporal_scaling"]) \
            or (c["spatial_compression_ratio"], c["temporal_compression_ratio"]) != (32, 8):  # the tiles below assume 32 / 8
        raise RuntimeError("this LTX VAE uses decoder features the MLX port lacks (noise, residual upsample, timestep)")
    causal, pad = c["decoder_causal"], c["decoder_spatial_padding_mode"]
    ch = c["decoder_block_out_channels"][::-1]
    layers = c["decoder_layers_per_block"][::-1]
    factor = c["upsample_factor"][::-1]  # diffusers reverses these two but not upsample_type
    dec = VideoDecoder(causal=causal, spatial_padding_mode=pad)  # lazy init: the parts replaced below never allocate
    dec.conv_in = Conv3dBlock(c["latent_channels"], ch[0], 3, padding=1, causal=causal, spatial_padding_mode=pad)
    dec.up_blocks, dec._upsample_config, cur = [ResBlockStage(ch[0], layers[0], causal=causal, spatial_padding_mode=pad)], [], ch[0]
    for i, kind in enumerate(c["upsample_type"]):
        sf, tf = STRIDE[kind]
        dec.up_blocks.append(DepthToSpaceUpsample(cur, cur * sf * sf * tf // factor[i], causal=causal, spatial_padding_mode=pad))
        dec._upsample_config.append((sf, tf))
        cur //= factor[i]
        dec.up_blocks.append(ResBlockStage(cur, layers[i + 1], causal=causal, spatial_padding_mode=pad))
    dec.conv_out = Conv3dBlock(cur, c["out_channels"] * c["patch_size"] ** 2, 3, padding=1, causal=causal, spatial_padding_mode=pad)

    def rename(k):
        if not k.startswith("decoder."):
            return None  # encoder, latents_mean/std: the pipeline denormalizes before it decodes
        k = k.removeprefix("decoder.").replace(".resnets.", ".res_blocks.")
        if k.startswith("mid_block."):
            return "up_blocks.0." + k.removeprefix("mid_block.")
        if k.startswith("up_blocks."):
            _, i, rest = k.split(".", 2)
            if rest.startswith("upsamplers.0."):
                return f"up_blocks.{2 * int(i) + 1}.{rest.removeprefix('upsamplers.0.')}"
            return f"up_blocks.{2 * int(i) + 2}.{rest}"
        return k
    return _load(dec, folder, rename, dtype, keep="per_channel_statistics")  # unused: _forward gets denormalized latents


def _blend(a: mx.array, b: mx.array, axis: int, n: int) -> mx.array:
    """diffusers' blend_v / blend_h / blend_t: b's first n entries along `axis` fade in from a's last n."""
    n = min(a.shape[axis], b.shape[axis], n)
    if n == 0:
        return b
    shape = [1] * b.ndim
    shape[axis] = n
    w = (mx.arange(n, dtype=mx.float32) / n).reshape(shape)
    head = mx.take(a, mx.arange(a.shape[axis] - n, a.shape[axis]), axis) * (1 - w) + mx.take(b, mx.arange(n), axis) * w
    return mx.concatenate([head.astype(b.dtype), mx.take(b, mx.arange(n, b.shape[axis]), axis)], axis)


def _forward(dec: VideoDecoder, z: mx.array) -> mx.array:
    """VideoDecoder.decode (ltx-core-mlx), evaluated after every residual block: a stage built as one lazy graph held
    2.3x the activations (8.2 GB vs 3.6 GB MLX peak on a 512 px tile), at the same speed."""
    x = dec.conv_in(z.transpose(0, 2, 3, 4, 1).astype(dec.conv_in.conv.weight.dtype))
    shuffles = iter(dec._upsample_config)
    for i, block in enumerate(dec.up_blocks):
        if i % 2 == 0:
            for res in block.res_blocks:
                x = res(x)
                mx.eval(x)
        else:
            sf, tf = next(shuffles)
            x = pixel_shuffle_3d(block(x), spatial_factor=sf, temporal_factor=tf)[:, tf - 1:]  # tf 2: drop frame 0
    x = unpatchify_spatial(dec.conv_out(nn.silu(pixel_norm(x))), patch_size=4)
    x = x.transpose(0, 4, 1, 2, 3)
    mx.eval(x)
    return x


TILE, STRIDE_LAT, PX = 16, 14, 32  # diffusers' tiled_decode: 512 px tiles every 448 px, 64 px blended (latent units)


def _grid(h: int, w: int) -> list[tuple[int, int]]:
    return [(0, 0)] if h <= TILE and w <= TILE else [(i, j) for i in range(0, h, STRIDE_LAT) for j in range(0, w, STRIDE_LAT)]


def _assemble(tiles: dict, h: int, w: int) -> mx.array:
    """diffusers' tiled_decode after its decoder calls: blend each tile into the one above and to the left, crop, join."""
    if len(tiles) == 1:  # small enough for one decoder call
        return tiles[0, 0]
    rows = [[tiles[i, j] for j in range(0, w, STRIDE_LAT)] for i in range(0, h, STRIDE_LAT)]
    blend, keep = (TILE - STRIDE_LAT) * PX, STRIDE_LAT * PX
    for i, row in enumerate(rows):
        for j in range(len(row)):
            if i:
                row[j] = _blend(rows[i - 1][j], row[j], 3, blend)
            if j:
                row[j] = _blend(row[j - 1], row[j], 4, blend)
    out = mx.concatenate([mx.concatenate([t[:, :, :, :keep, :keep] for t in row], 4) for row in rows], 3)
    return out[:, :, :, :h * PX, :w * PX]


def _frames(x: mx.array) -> torch.Tensor:
    """[1, 3, n, H, W] in -1..1 -> uint8 [n, H, W, 3], rounded as diffusers' postprocess + encode_video do."""
    x = mx.clip(x[0] / 2 + 0.5, 0, 1).astype(mx.float32) * 255
    x = mx.round(x).astype(mx.uint8).transpose(1, 2, 3, 0)
    return torch.from_numpy(np.array(x))


def decode_video(dec: VideoDecoder, latents: torch.Tensor, cache_gb: float = CACHE_GB) -> Iterator[torch.Tensor]:
    """latents [1, 128, F, h, w], denormalized (what the pipeline returns with output_type="latent") -> uint8 frames
    [n, 32h, 32w, 3] in order, 8 at a time: diffusers' framewise + tiled decode (vae.enable_tiling(),
    use_framewise_decoding, as engines/ltx_video.py sets them), the same tiles and blends, so memory is one
    3-latent-frame 512 px tile at any length. Feed it to diffusers.utils.encode_video (it takes an iterator of chunks).

    cache_gb caps MLX's buffer cache meanwhile. With none every activation is a fresh Metal allocation; the cache
    trades memory for speed (5 s at 1280x704 on an M5 Ultra: 0 GB 55 s / 3.4 GB peak, 2 GB 43 s / 5.2 GB,
    4 GB 34 s / 7.2 GB, unbounded 11 s / 25 GB, as fast as torch)."""
    if latents.shape[0] != 1:
        raise ValueError("one clip at a time")
    z = to_mx(latents)
    n_frames, h, w = z.shape[2:]
    n_out, sent, prev = 8 * (n_frames - 1) + 1, 0, None
    with _cache(int(cache_gb * 2**30)):
        for i in range(n_frames):  # diffusers' _temporal_tiled_decode: 3 latent frames every 1, 8 frames blended
            if sent == n_out:
                break  # diffusers decodes one more 1-frame tile here and drops all of it
            t = _assemble({(a, b): _forward(dec, z[:, :, i:i + 3, a:a + TILE, b:b + TILE]) for a, b in _grid(h, w)}, h, w)
            if i:
                t = _blend(prev, t[:, :, :-1], 2, 8)
            prev = t
            t = t[:, :, :9 if i == 0 else 8][:, :, :n_out - sent]
            sent += t.shape[2]
            yield _frames(t)


def first_frame(dec: VideoDecoder, latents: torch.Tensor) -> np.ndarray:
    """The first latent frame alone, decoded in one piece (no tiles): a uint8 [H, W, 3] picture, the draft preview."""
    with _cache():
        return _frames(_forward(dec, to_mx(latents[:1, :, :1])))[0].numpy()


# --- audio VAE decoder + vocoder ----------------------------------------------------------------------------------

def load_audio_decoder(folder: Path, dtype=mx.float32) -> AudioVAEDecoder:
    """snapshot/audio_vae -> latents [B, 8, T, 16] to mel [B, 2, 4T-3, 64] (diffusers' AutoencoderKLLTX2Audio decoder).
    float32 by default (120 MB of weights): the vocoder turns the mel's bf16 rounding (54 dB) into another phase of the
    same sound, 10 dB waveform SNR against a float32 decode, with torch's bf16 path as with MLX's."""
    c = _config(folder)
    if c["causality_axis"] != "height" or not c["is_causal"] or c["norm_type"] != "pixel" or c["attn_resolutions"]:
        raise RuntimeError("this LTX audio VAE differs from the one the MLX port supports")
    chs = [c["base_channels"] * m for m in c["ch_mult"]]
    n = len(chs)
    d = AudioVAEDecoder()  # lazy init, rebuilt from the config below
    d.conv_in = WrappedConv2d(c["latent_channels"], chs[-1], 3, padding=1, causal=True)
    d.mid = AudioMidBlock(chs[-1], causal=True, add_attention=c["mid_block_add_attention"])
    d.up = [AudioUpBlock(chs[min(i + 1, n - 1)], chs[i], num_blocks=c["num_res_blocks"] + 1, add_upsample=i > 0, causal=True)
            for i in range(n)]
    d.conv_out = WrappedConv2d(chs[0], c["output_channels"], 3, padding=1, causal=True)
    d.per_channel_statistics = PerChannelStatistics(c["latent_channels"] * c["mel_bins"] // 4)  # identity: input is denormalized
    return _load(d, folder, lambda k: k.removeprefix("decoder.") if k.startswith("decoder.") else None, dtype,
                 keep="per_channel_statistics")


class BigVGAN(BigVGANVocoder):
    """ltx-core-mlx's BigVGAN, evaluated after every upsampling stage: as one lazy graph a 15 s clip's vocoder held
    up to 8 GB of activations."""

    def __call__(self, mel: mx.array) -> mx.array:
        x = self.conv_pre(mel)
        for i, up in enumerate(self.ups):
            x = up(x)
            x = sum(self.resblocks[i * self.num_kernels + j](x) for j in range(self.num_kernels)) / self.num_kernels
            mx.eval(x)
        x = self.conv_post(self.act_post(x))
        return mx.tanh(x) if self._apply_final_activation else x


class Vocoder(VocoderWithBWE):
    """ltx-core-mlx's vocoder + bandwidth extension, built from diffusers' LTX2VocoderWithBWE config. The base vocoder
    is a sub-module here (`base`), so its final activation follows the config: none for LTX-2.5, as diffusers runs it."""

    def __init__(self, c: dict):
        nn.Module.__init__(self)
        if c["act_fn"] != "snakebeta" or c["bwe_act_fn"] != "snakebeta" or not c["antialias"] or c["final_bias"] or c["bwe_final_bias"] \
                or c["window_length"] != c["filter_length"] or c["antialias_ratio"] != 2 or c["antialias_kernel_size"] != 12:
            raise RuntimeError("this LTX vocoder differs from the one the MLX port supports")
        self.base = self._bigvgan(c, "")
        self.bwe_generator = self._bigvgan(c, "bwe_")
        for _, m in self.named_modules():
            if isinstance(m, Activation1d):
                m.upsample = UpSample1d()
        self.mel_stft = MelSTFT(c["filter_length"], c["hop_length"], c["num_mel_channels"])
        self._resampler = HannSincResampler(c["output_sampling_rate"] // c["input_sampling_rate"])

    @staticmethod
    def _bigvgan(c: dict, p: str) -> "BigVGAN":
        act = c[f"{p}final_act_fn"]
        if act not in (None, "tanh"):
            raise RuntimeError(f"vocoder final activation {act} is not supported")
        return BigVGAN(c[f"{p}in_channels"], c[f"{p}hidden_channels"], tuple(c[f"{p}upsample_factors"]),
                              tuple(c[f"{p}upsample_kernel_sizes"]), tuple(c[f"{p}resnet_kernel_sizes"]),
                              tuple(map(tuple, c[f"{p}resnet_dilations"])), c[f"{p}out_channels"], apply_final_activation=act == "tanh")

    def _run_base_vocoder(self, mel: mx.array) -> mx.array:
        return self.base(mel)


class UpSample1d(nn.Module):
    """diffusers' anti-aliased x2 upsample: the input replicate-padded by 5, a transposed convolution with the Kaiser
    filter, cropped. ltx-core-mlx's pads after inserting the zeros, which differs at the edges, and over the 108
    chained activations that cost the waveform 21 dB of SNR against diffusers (fp32 both); this one: 85 dB."""

    def __init__(self, kernel_size: int = 12, ratio: int = 2):
        super().__init__()
        self.filter = mx.ones((1, kernel_size, 1))  # loaded: diffusers' (1, 1, K) as (1, K, 1)
        self.ratio, self.pad = ratio, kernel_size // ratio - 1
        self.left = self.pad * ratio + (kernel_size - ratio) // 2  # diffusers' pad_left / pad_right
        self.right = self.pad * ratio + (kernel_size - ratio + 1) // 2

    def __call__(self, x: mx.array) -> mx.array:
        """x: (B, T, C) -> (B, 2T, C). The transposed convolution as zeros between the samples and a plain one: same
        result, 2.4x faster and half the memory of mx.conv_transpose1d here."""
        B, T, C = x.shape
        x = x.transpose(0, 2, 1).reshape(B * C, T, 1)
        x = mx.concatenate([mx.repeat(x[:, :1], self.pad, 1), x, mx.repeat(x[:, -1:], self.pad, 1)], 1)
        up = mx.zeros((B * C, (x.shape[1] - 1) * self.ratio + 1, 1), x.dtype)
        up[:, ::self.ratio] = x  # assignment, not .at[].add: see ltx-core-mlx's note on mlx#3477
        k = self.filter.shape[1]
        y = self.ratio * mx.conv1d(mx.pad(up, [(0, 0), (k - 1, k - 1), (0, 0)]), self.filter[:, ::-1].astype(x.dtype))
        y = y[:, self.left:y.shape[1] - self.right]
        return y.reshape(B, C, -1).transpose(0, 2, 1)


VOCODER_NAMES = [(".conv_in.", ".conv_pre."), (".upsamplers.", ".ups."), (".resnets.", ".resblocks."),
                 (".act_out.", ".act_post."), (".conv_out.", ".conv_post."), (".downsample.filter", ".downsample.lowpass.filter")]


def load_vocoder(folder: Path, dtype=mx.float32) -> Vocoder:
    """snapshot/vocoder -> mel [B, 2, T, 64] to a 48 kHz waveform. float32 by default: ltx-core-mlx measured bf16 to
    degrade the 108 chained convolutions' spectra by 40-90 % (the app's torch path runs it in bf16)."""
    def rename(k):
        k = "base." + k.removeprefix("vocoder.") if k.startswith("vocoder.") else k
        for a, b in VOCODER_NAMES:
            k = k.replace(a, b)
        return k
    v = _load(Vocoder(_config(folder)), folder, rename, dtype)
    v.sample_rate = _config(folder)["output_sampling_rate"]
    return v


def decode_audio(audio_decoder: AudioVAEDecoder, vocoder: Vocoder, latents: torch.Tensor) -> torch.Tensor:
    """Audio latents [B, 8, T, 16], denormalized (output_type="latent") -> float32 waveform [B, 2, samples] on the CPU,
    at vocoder.sample_rate. Small: a 15 s clip is 4 s of compute and well under 1 GB, so no tiling."""
    with _cache():
        mel = audio_decoder.decode(to_mx(latents).astype(audio_decoder.conv_in.conv.weight.dtype))
        wave = vocoder(mel.astype(vocoder.base.conv_pre.weight.dtype)).astype(mx.float32)
        mx.eval(wave)
    return to_torch(wave)


# --- latent upsampler ---------------------------------------------------------------------------------------------

def load_upsampler(folder: Path, dtype=mx.bfloat16) -> LatentUpsampler:
    """snapshot/latent_upsampler -> the x2 spatial upsampler (diffusers' LTX2LatentUpsamplerModel, same names)."""
    c = _config(folder)
    if c["dims"] != 3 or c["temporal_upsample"] or not c["spatial_upsample"] or c["use_rational_resampler"]:
        raise RuntimeError("only the x2 spatial latent upsampler is ported")
    up = LatentUpsampler(c["in_channels"], c["mid_channels"], c["num_blocks_per_stage"], spatial_scale=c["rational_spatial_scale"])
    return _load(up, folder, lambda k: k, dtype)


def upsample(up: LatentUpsampler, latents: torch.Tensor) -> torch.Tensor:
    """Denormalized latents [B, 128, F, h, w] -> [B, 128, F, 2h, 2w], as LTX2LatentUpsamplePipeline(latents=..., output_type="latent")
    returns them (no AdaIN, no tone map: the app's defaults), on the input's device and dtype."""
    with _cache():
        out = up(to_mx(latents).astype(up.initial_conv.weight.dtype))
        mx.eval(out)
    return to_torch(out).to(latents.device, latents.dtype)
