"""Block streaming for the MLX transformer: pre-quantized blocks, one safetensors file each, read per step.

Ideas from Strata (github.com/Niko1221/Strata, MIT, Copyright (c) its authors; ideas only, no code copied):
blocks stored already quantized (fewer bytes per step), a fixed resident set sized from free memory with a
max(7 GB, 15 % RAM) reserve and wired with mx.set_wired_limit, reads issued two blocks ahead so they overlap the
GPU, per-block counters, and a "fake" mode that skips reads to measure the compute ceiling.

mx.load of a safetensors file is lazy: mx.async_eval on its arrays runs the read on MLX's own CPU stream straight
into MLX buffers (no numpy copy, no Python thread), so the read of block i+2 overlaps the GPU work of block i.
"""

import time
from collections import deque
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from . import transformer as T

GB = 2**30


def export(snapshot: Path, quant: str, out: Path, log=print, progress=None) -> Path:
    """Write the transformer as top.safetensors + one pre-quantized file per block (a conversion of the installed
    diffusers weights; no download). Peak: one bf16 block. progress(done, total) after each file; it may raise to stop.
    The app goes through prequant.ensure (manifest, disk check, clean-up); this writes into `out` as it is."""
    out.mkdir(parents=True, exist_ok=True)
    model, idx = T.skeleton(snapshot)
    files = T.stream._Files()
    try:
        T.load_part(model, idx, files, None)
        T.quantize_top(model, quant)
        top = {k: v for k, v in tree_flatten(model.parameters()) if not k.startswith("transformer_blocks.")}
        mx.save_safetensors(str(out / "top.safetensors"), top)
        n = len(model.transformer_blocks)
        if progress:
            progress(0, n)
        for i, block in enumerate(model.transformer_blocks):
            T.load_part(model, idx, files, f"transformer_blocks.{i}.")
            T.quantize_block(model, i, quant)
            mx.save_safetensors(str(out / f"block{i:02d}.safetensors"), dict(tree_flatten(block.parameters())))
            block.update(tree_unflatten([(k, mx.zeros((1,), v.dtype)) for k, v in tree_flatten(block.parameters())]))
            mx.clear_cache()
            if i % 8 == 0:
                log(f"export {quant}: block {i}")
            if progress:
                progress(i + 1, n)
    finally:
        files.close()
    return out


def reserve(total_ram: int) -> int:
    """What macOS keeps (Strata: max(7 GB, 15 % of RAM); 5 GB swapped in their soak, 7 GB none)."""
    return max(7 * GB, int(total_ram * 0.15))


class Streamer:
    """The model from an export folder: blocks [0, resident) stay loaded (wired), the rest are read per step.
    `provider` / `after` plug into transformer.forward. fake=True reuses the first streamed block's weights for every
    streamed block (no reads): the compute ceiling, output meaningless."""

    def __init__(self, snapshot: Path, folder: Path, quant: str, resident: int, ahead: int = 2, fake: bool = False):
        self.model, _ = T.skeleton(snapshot)  # lazy init weights: never evaluated, never allocated
        self.folder, self.ahead, self.fake = Path(folder), ahead, fake
        n = self.model.config.num_layers
        self.resident = max(0, min(resident, n))
        T.quantize_top(self.model, quant)
        for i in range(n):
            T.quantize_block(self.model, i, quant)  # module structure only; real weights come from the files
        self.model.update(tree_unflatten(list(mx.load(str(self.folder / "top.safetensors")).items())))
        for i in range(self.resident):
            self.model.transformer_blocks[i].update(tree_unflatten(list(self._load(i).items())))
        for i in range(self.resident, n):
            self._drop(i)
        mx.eval(self.model.parameters())
        self.streamed = [i for i in range(self.resident, n)]
        self.pending: dict[int, dict] = {}
        self.inflight: deque = deque()
        self.stats = {"bytes": 0, "io_wait_s": 0.0, "blocks": 0}
        self.per_block: list[dict] = []
        self._fake_w = self._load(self.streamed[0]) if fake and self.streamed else None
        if self._fake_w:
            mx.eval(list(self._fake_w.values()))

    def resident_bytes(self) -> int:
        return T.nbytes(self.model)

    def block_bytes(self, i: int) -> int:
        return (self.folder / f"block{i:02d}.safetensors").stat().st_size

    def _load(self, i):
        return mx.load(str(self.folder / f"block{i:02d}.safetensors"))

    def _drop(self, i):
        b = self.model.transformer_blocks[i]
        b.update(tree_unflatten([(k, mx.zeros((1,), v.dtype)) for k, v in tree_flatten(b.parameters())]))

    def _issue(self, i):
        if i in self.pending or i < self.resident or self.fake:
            return
        w = self._load(i)
        mx.async_eval(list(w.values()))  # the read runs on MLX's CPU stream while the GPU works
        self.pending[i] = w

    def provider(self, i):
        block = self.model.transformer_blocks[i]
        if i < self.resident:
            return block
        if self.fake:
            w = self._fake_w
            wait = 0.0
        else:
            self._issue(i)
            w = self.pending.pop(i)
            t = time.perf_counter()
            mx.eval(list(w.values()))
            wait = time.perf_counter() - t
            size = self.block_bytes(i)
            self.stats["bytes"] += size
            self.stats["io_wait_s"] += wait
            self.per_block.append({"block": i, "bytes": size, "io_wait_ms": round(wait * 1e3, 2)})
        self.stats["blocks"] += 1
        block.update(tree_unflatten(list(w.items())))
        k = self.streamed.index(i)  # the order is fixed: read the next `ahead` streamed blocks, wrapping to the next step
        for j in range(1, self.ahead + 1):
            self._issue(self.streamed[(k + j) % len(self.streamed)])
        return block

    def after(self, i, vh, ah):
        """Keep at most two blocks queued on the GPU; a streamed block's weights go once its output is done."""
        if i < self.resident:
            return
        mx.async_eval(vh, ah)
        self.inflight.append((i, vh))
        if len(self.inflight) > 1:
            j, out = self.inflight.popleft()
            mx.eval(out)
            self._drop(j)
        if i == self.model.config.num_layers - 1:
            while self.inflight:
                j, out = self.inflight.popleft()
                mx.eval(out)
                self._drop(j)


def resident_for(budget: int, other: int, activations: int, block: int, layers: int) -> int:
    """How many blocks stay loaded: what is left of the budget after everything else and two blocks in flight."""
    room = budget - other - activations - 3 * block
    return max(0, min(layers, room // max(block, 1)))
