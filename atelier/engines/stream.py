"""Low-memory mode: model weights read from the drive block by block while a job runs (docs/LOW_MEMORY.md).

A big model (Qwen-Image's text encoder, LTX-2.5's transformer) is split into units, one transformer block or text
encoder layer each. A unit's tensors are read from the model's safetensors files right before the unit runs and
dropped right after, so only a block or two are in memory instead of the whole model. Everything else stays loaded.
Reads go through the page cache: a Mac with room keeps the weights there (RAM speed), a small one reads the drive.
While the GPU computes one unit, a thread reads the next (`_Prefetch`), so the drive and the GPU work at once.

Used by mlx_image (MLX) and ltx_video (PyTorch). Neither framework is imported at the top: each helper imports
the one it needs.
"""

import json
import mmap
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PAGE = 16384


def index(folder) -> dict:
    """tensor name -> (file, offset, length, dtype, shape) for every *.safetensors file in `folder`."""
    out = {}
    for f in sorted(Path(folder).glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            head = json.loads(fh.read(n))
        for k, v in head.items():
            if k != "__metadata__":
                out[k] = (str(f), 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["dtype"], v["shape"])
    return out


class _Files:
    """Open files, one descriptor each, reused for every read."""

    def __init__(self):
        self.fds: dict[str, int] = {}
        self.lock = threading.Lock()
        self.pools: list[ThreadPoolExecutor] = []  # the read-ahead threads of the models using these files

    def read(self, entry) -> memoryview:
        """One tensor's bytes, read at page-aligned offsets into page-aligned memory (fast, and lets macOS skip copies)."""
        f, off, ln = entry[:3]
        with self.lock:
            fd = self.fds.get(f)
            if fd is None:
                fd = self.fds[f] = os.open(f, os.O_RDONLY)
        start, end = off // PAGE * PAGE, -(-(off + ln) // PAGE) * PAGE
        buf = mmap.mmap(-1, end - start)
        view, got = memoryview(buf), 0
        while got < end - start:
            n = os.preadv(fd, [view[got:]], start + got)
            if n == 0:
                break
            got += n
        return view[off - start: off - start + ln]

    def close(self):
        for pool in self.pools:
            pool.shutdown(wait=True, cancel_futures=True)  # a read in flight finishes before its file closes
        with self.lock:
            for fd in self.fds.values():
                os.close(fd)
            self.fds.clear()


class _Prefetch:
    """Reads unit i+1 on a thread while unit i computes. `fetch(i)` returns unit i's raw bytes {name: (entry, bytes)}."""

    def __init__(self, files: _Files, units: list[dict]):
        self.files, self.units = files, units
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="weights-prefetch")
        files.pools.append(self.pool)
        self.next: tuple[int, object] | None = None

    def _read(self, i):
        return {name: (entry, self.files.read(entry)) for name, entry in self.units[i].items()}

    def fetch(self, i):
        if self.next and self.next[0] == i:
            raw = self.next[1].result()
        else:
            raw = self._read(i)
        j = (i + 1) % len(self.units)  # the last block of a step is followed by the first of the next step
        self.next = (j, self.pool.submit(self._read, j))
        return raw


# --- MLX (mflux) ------------------------------------------------------------------------------------------

class MLXUnits:
    """Units of one mflux component: unit i = the tensors under prefix.format(i) in `folder`."""

    def __init__(self, folder, prefix: str, count: int, files: _Files):
        idx = index(folder)
        self.units = []
        for i in range(count):
            p = prefix.format(i)
            self.units.append({k[len(p):]: v for k, v in idx.items() if k.startswith(p)})
        self.fetcher = _Prefetch(files, self.units)

    def check(self, module, i):
        """The unit's file tensors are exactly the module's parameters (a new mflux release would fail here, loudly)."""
        from mlx.utils import tree_flatten

        have = {k for k, _ in tree_flatten(module.parameters())}
        if have != set(self.units[i]):
            raise RuntimeError(f"Low-memory mode: weights do not match the model ({sorted(have ^ set(self.units[i]))[:3]})")

    def load(self, module, i):
        import mlx.core as mx
        import numpy as np
        from mlx.utils import tree_unflatten

        arrays = []
        for name, ((_, _, _, dt, shape), raw) in self.fetcher.fetch(i).items():
            if dt == "BF16":
                a = mx.array(np.frombuffer(raw, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
            else:
                a = mx.array(np.frombuffer(raw, dtype={"F16": np.float16, "F32": np.float32}[dt]).reshape(shape))
            arrays.append((name, a))
        module.update(tree_unflatten(arrays))

    @staticmethod
    def drop(module):
        """Tiny placeholders instead of the weights: their buffers go back to MLX (and its small cache)."""
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_unflatten

        module.update(tree_unflatten([(k, mx.zeros((1,), v.dtype)) for k, v in tree_flatten(module.parameters())]))


def _evaluated(out):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    mx.eval([v for _, v in tree_flatten(out) if isinstance(v, mx.array)])
    return out


def mlx_text_encoder(text_encoder, snapshot: Path, files: _Files) -> None:
    """Stream the Qwen3-VL text encoder of Qwen-Image 2.1 (txt2img or edit) layer by layer: 14 GB -> one 0.4 GB layer."""
    from mlx import nn

    lm = getattr(text_encoder, "language_model", text_encoder)  # the edit encoder wraps it next to the vision tower
    units = MLXUnits(snapshot / "text_encoder", "model.language_model.layers.{}.", len(lm.layers), files)

    class Layer(nn.Module):
        def __init__(self, inner, i):
            super().__init__()
            self.inner, self.i = inner, i

        def __call__(self, *args, **kwargs):
            units.load(self.inner, self.i)
            out = _evaluated(self.inner(*args, **kwargs))
            MLXUnits.drop(self.inner)
            return out

    for i, layer in enumerate(lm.layers):
        units.check(layer, i)
        MLXUnits.drop(layer)  # before its lazy weights are ever read
        lm.layers[i] = Layer(layer, i)


def mlx_transformer(transformer, snapshot: Path, files: _Files) -> None:
    """Stream the Qwen-Image 2.1 transformer block by block (14.2 GB bf16 -> one 0.44 GB block), every step."""
    blocks = transformer.transformer_blocks
    units = MLXUnits(snapshot / "transformer", "transformer_blocks.{}.", len(blocks), files)
    transformer.use_packed_projections = False  # packing evaluates every block's weights at once
    for i, block in enumerate(blocks):
        units.check(block, i)
        MLXUnits.drop(block)
        for name in ("text_forward", "image_forward", "forward_reference"):  # txt2img (text cache, steps) and edit
            fn = getattr(block, name)

            def run(*args, _fn=fn, _block=block, _i=i, **kwargs):
                units.load(_block, _i)
                out = _evaluated(_fn(*args, **kwargs))
                MLXUnits.drop(_block)
                return out

            object.__setattr__(block, name, run)
    clear = transformer._clear_inference_projections

    def no_compile():  # mx.compile traces a whole step and cannot evaluate block by block
        clear()
        transformer._image_step_fn, transformer._step_fn = transformer._image_forward, transformer._forward

    object.__setattr__(transformer, "_clear_inference_projections", no_compile)


# --- PyTorch (diffusers, transformers) -----------------------------------------------------------------------

_TORCH_DT = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}


def _set(module, name: str, tensor) -> None:
    import torch

    *path, leaf = name.split(".")
    for p in path:
        module = getattr(module, p)
    if leaf in module._parameters:
        module._parameters[leaf] = torch.nn.Parameter(tensor, requires_grad=False)
    else:
        module._buffers[leaf] = tensor


class TorchModel:
    """A torch model built on the meta device (accelerate.init_empty_weights): `units` [(module, key prefix)] are read
    per forward through hooks, every other tensor is loaded to `device` once. rename maps file keys to model keys."""

    def __init__(self, model, folder, units, files: _Files, device="mps", rename=lambda k: k):
        import torch

        self.device, self.dtype = device, torch.bfloat16
        self.idx = {rename(k): v for k, v in index(folder).items()}
        streamed, unit_files = set(), []
        for module, prefix in units:
            names = [n for n, _ in module.named_parameters()]
            if missing := [prefix + n for n in names if prefix + n not in self.idx]:
                raise RuntimeError(f"Low-memory mode: weights missing from {folder} ({missing[:3]})")
            streamed |= {prefix + n for n in names}
            unit_files.append({n: self.idx[prefix + n] for n in names})
        self.fetcher = _Prefetch(files, unit_files)
        for i, (module, _) in enumerate(units):
            module._denoir_unit = i
            module.register_forward_pre_hook(self._load)
            module.register_forward_hook(self._free)
            self._free(module)
        # everything else in the files, buffers too: Gemma's per-layer layer_scalar is a buffer, and keeping its
        # init value instead made the text encoder's output meaningless (videos ignored the prompt, 2026-12-06)
        for n in [n for n, _ in model.named_parameters()] + [n for n, _ in model.named_buffers()]:
            if n not in streamed and n in self.idx:
                _set(model, n, self._tensor(self.idx[n], files.read(self.idx[n])))
        for n, b in list(model.named_buffers()):  # computed buffers (rotary tables) are made on the CPU
            if b.device.type == "cpu":
                _set(model, n, b.to(device))

    def _tensor(self, entry, raw):
        import torch

        t = torch.frombuffer(raw, dtype=getattr(torch, _TORCH_DT[entry[3]])).reshape(entry[4])
        return t.to(self.device, dtype=self.dtype if t.is_floating_point() else None)  # as from_pretrained(dtype=bfloat16)

    def _load(self, module, args):
        for name, (entry, raw) in self.fetcher.fetch(module._denoir_unit).items():
            _set(module, name, self._tensor(entry, raw))

    def _free(self, module, *_):
        import torch

        for name, p in list(module.named_parameters()):
            _set(module, name, torch.empty(p.shape, dtype=p.dtype, device="meta"))
