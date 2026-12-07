"""Upscale engine: SeedVR2 7B (ByteDance, Apache 2.0) through mflux on MLX. One diffusion step, tiled VAE decode.

A job's params: image (an upload: usually a result copied with POST /api/jobs/<id>/use), scale (2 or 4). The factor
asked for is lowered when the output would not fit: in UPSCALE_MAX_SIDE, or in the memory free right now (GB_PER_MP per output
megapixel). Too little memory for even MIN_FACTOR: the job fails with a clear message instead of pushing the Mac into swap.

Memory (2026-12-05, M5 Ultra): weights and working buffers peak at 26 GB at any size up to 9.5 MP; the rest of the
footprint is buffers MLX keeps cached for reuse. Uncapped, that cache took 74-114 GB at every output size, more than
memory.need had waited for. So the cache is held to the job's need minus WORKING_GB, and the footprint stays within it.
"""

import random

import mlx.core as mx
from mflux.models.common.config import ModelConfig
from mflux.models.common.vae.tiling_config import TilingConfig
from mflux.models.seedvr2.variants.upscale.seedvr2 import SeedVR2
from mflux.utils.scale_factor import ScaleFactor
from mlx import nn
from PIL import Image

from .. import config
from . import output_path, upscale_factor
from .memory import GB, cap_mlx, low_plan, need, release_mlx

WORKING_GB = 30  # footprint besides the cache: 24 GB measured, plus a margin
GB_PER_MP = 5.0  # measured ~4.6, plus a margin
MIN_FACTOR = 1.25  # less than this is not worth a job
QUANTIZE = {"q8": 8, "q4": 4, "tiled": 4}  # low-memory plans (docs/LOW_MEMORY.md): 1 MP out peaked at 16.9 / 12.9 GB, 24.6 in bf16
LOW_CACHE_GB = 1  # and the cache held to 1 GB: as fast (12.0-12.4 s for 1 MP out, 2026-12-06)
# The tiled plan (16 GB Macs, 2026-12-07): the 4-bit DiT runs on overlapping tiles of the latent, each the size of a
# 1 MP output, and the VAE on 256 px tiles instead of 512: the VAE tiles' working memory, not the weights, set the peak
DIT_TILE = 128  # latents per side (8 px each): a 1024² output
DIT_OVERLAP = 32  # latents shared by neighbouring tiles, blended with a ramp
TILED_VAE = TilingConfig(vae_decode_tile_size=256, vae_encode_tile_size=256)


def factor(width: int, height: int, scale: float, free_bytes: int | None = None) -> float:
    """The scale actually used: what was asked, lowered so the long side stays within UPSCALE_MAX_SIDE and the output's
    pixels fit in `free_bytes` of working memory."""
    f = upscale_factor(width, height, scale)
    if free_bytes is not None:
        max_pixels = free_bytes / 2**30 / GB_PER_MP * 1e6
        f = min(f, (max_pixels / (width * height)) ** 0.5)
    return f


def tile_starts(size: int, tile: int = DIT_TILE, overlap: int = DIT_OVERLAP) -> list[int]:
    """Even start offsets of tiles `tile` long covering 0..size, neighbours sharing at least `overlap` (even: the DiT
    works on 2×2 latent patches). One tile when it covers everything."""
    if size <= tile:
        return [0]
    n = -(-(size - overlap) // (tile - overlap))
    return [i * (size - tile) // (n - 1) // 2 * 2 for i in range(n - 1)] + [size - tile]


def ramp(length: int, first: bool, last: bool, overlap: int = DIT_OVERLAP) -> mx.array:
    """A tile's blend weight along one side: rising over its first `overlap` latents unless it starts the picture,
    falling over its last unless it ends it; never 0, so every latent is covered."""
    w = mx.ones((length,))
    edge = (mx.arange(min(overlap, length)) + 0.5) / overlap
    if not first:
        w[: edge.size] = edge
    if not last:
        w[length - edge.size:] = mx.minimum(w[length - edge.size:], edge[::-1])
    return w


class TiledDiT(nn.Module):
    """The DiT on overlapping latent tiles (one DiT pass each, blended), in place of the model's transformer: its
    activations grow with the tile, not the picture."""

    def __init__(self, dit):
        super().__init__()
        self.dit = dit

    def __call__(self, txt, vid, timestep):
        h, w = vid.shape[-2:]
        out, total = 0, 0
        for y in (ys := tile_starts(h)):
            for x in (xs := tile_starts(w)):
                th, tw = min(DIT_TILE, h), min(DIT_TILE, w)
                part = self.dit(txt=txt, vid=vid[..., y:y + th, x:x + tw], timestep=timestep).astype(mx.float32)
                weight = ramp(th, y == 0, y == ys[-1])[:, None] * ramp(tw, x == 0, x == xs[-1])[None, :]
                pad = [(0, 0)] * (part.ndim - 2) + [(y, h - y - th), (x, w - x - tw)]
                out, total = out + mx.pad(part * weight, pad), total + mx.pad(weight, pad[-2:])
                mx.eval(out, total)  # one tile's activations at a time
        return (out / total).astype(vid.dtype)


class Engine:
    def __init__(self):
        self._model = None
        self._bits = None  # the loaded model's quantization (None = bf16)

    def run(self, job, model, progress):
        try:
            return self._upscale(job, model, progress)
        finally:  # the working buffers (GBs per output megapixel) leave MLX's cache, as in mlx_image
            release_mlx()

    def _upscale(self, job, model, progress):
        p = job.params
        src = config.UPLOADS / p["image"]
        with Image.open(src) as im:
            w, h = im.size
            transparent = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
            alpha = im.convert("RGBA").getchannel("A") if transparent else None  # SeedVR2 works on RGB: put it back after
        progress(0.05, "Loading the upscaler")
        cap_mlx()  # before loading and before every job (engines/memory.py)
        plan = low_plan(model, w * h * upscale_factor(w, h, p.get("scale", 2)) ** 2 / 1e6)  # as engines.output_megapixels
        bits = QUANTIZE.get(plan)
        if plan:
            job.params["low_memory"] = True
        if self._model is None or bits != self._bits:
            self.unload()
            self._model, self._bits = SeedVR2(quantize=bits, model_config=ModelConfig.seedvr2_7b()), bits
        limit = cap_mlx()
        free = limit - mx.get_active_memory() - mx.get_cache_memory() if limit else None
        f = factor(w, h, p.get("scale", 2), None if plan == "tiled" else free)  # tiled: the size barely matters
        if f < MIN_FACTOR:
            raise RuntimeError(f"Not enough free memory to upscale {w}×{h} right now ({(free or 0) / 2**30:.0f} GB free). "
                               "Unload models or close other apps, then try again.")
        progress(0.3, f"Upscaling ×{round(f, 2):g} to about {int(w * f)}×{int(h * f)}")  # the model rounds the size a little
        previous = mx.set_cache_limit(LOW_CACHE_GB * GB if plan else max(0, need(model, w * h * f * f / 1e6) - WORKING_GB * GB))
        if plan == "tiled":
            dit, self._model.tiling_config = self._model.transformer, TILED_VAE
            self._model.transformer = TiledDiT(dit)
        try:
            result = self._model.generate_image(seed=random.randrange(2**31), image_path=str(src), resolution=ScaleFactor(f))
        finally:
            mx.set_cache_limit(previous)
            if plan == "tiled":
                self._model.transformer, self._model.tiling_config = dit, TilingConfig()
        out = output_path(job, "png")
        image = result.image
        if alpha is not None:  # a Remove background result: without this its removed background comes back
            image = image.convert("RGB")
            image.putalpha(alpha.resize(image.size, Image.LANCZOS))
        image.save(out)
        job.params["scale_used"] = round(f, 2)
        progress(1.0, "Done")
        return [out]

    def unload(self):
        self._model = None
        release_mlx()
