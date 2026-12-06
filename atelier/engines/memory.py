"""Dynamic GPU memory cap shared by the engines (PyTorch for video, MLX for images).

On Apple Silicon the GPU uses the same RAM as everything else. Nothing in PyTorch or MLX stops an overrun before
macOS runs out of memory: PyTorch's own limit is 1.7x the recommended GPU memory (408 GB on a 256 GB Mac). On
2026-12-03 an overrun took the whole Mac down. So before every model load and every job each engine sets a cap:

    budget = what this engine holds now + free RAM + reclaimable file cache - RESERVE

RESERVE (10% of RAM, at least 16 GB, at most a quarter of RAM) always stays with macOS, the display and other apps.
Everything else can be used: no fixed percentage. The cap never exceeds the GPU's recommended working set (iogpu.wired_limit_mb). If a job
needs more than the budget, the engine raises its normal out-of-memory error and the Mac keeps running.
Lessons from the ComfyUI mps_fixes work (2026-11-09/12).

Before a model loads, the job also waits for room (`need`, `shortfall`, used by jobs.Queue): on 2026-12-04 the
owner's copy held 75 GB while test copies loaded models next to it, and macOS ran out of application memory.
"""

import ctypes
import math
import re
import subprocess

import psutil

from .. import config

def reserve(total: int) -> int:
    """A quarter of the RAM at most: 16 GB would leave a 24 GB Mac 8 GB, too little for any model even in low-memory
    mode, while macOS with a browser open runs in about 6 (docs/LOW_MEMORY.md). 64 GB and up: unchanged."""
    return min(max(16 * 2**30, int(total * 0.10)), total // 4)


RESERVE = reserve(psutil.virtual_memory().total)
MINIMUM = 8 * 2**30  # below this nothing runs anyway; the job will fail cleanly with out-of-memory


def free_and_file_cache() -> tuple[int, int]:
    """Free pages and file-backed pages from vm_stat. macOS gives file cache up before it compresses anything, so
    both are memory a job can take without hurting other apps."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    page = int(re.search(r"page size of (\d+) bytes", out).group(1))
    return tuple(int(re.search(name + r":\s+(\d+)", out).group(1)) * page for name in ("Pages free", "File-backed pages"))


def budget(own: int, ceiling: int) -> int:
    """Bytes the engine may hold for the next job. `own` = what it holds now, `ceiling` = GPU recommended working set."""
    free, file_cache = free_and_file_cache()
    # never below what shortfall() let the job start with: on 2026-12-05 a video waited for 72 GB by `available`, then
    # vm_stat's count capped it at 62 GB and it failed with out-of-memory while the room was there
    room = max(free + file_cache, psutil.virtual_memory().available)
    return max(MINIMUM, min(ceiling, own + room - RESERVE))


def cap_torch() -> int | None:
    try:
        import torch

        ceiling = torch.mps.recommended_max_memory()
        limit = budget(torch.mps.driver_allocated_memory(), ceiling)
        torch.mps.set_per_process_memory_fraction(limit / ceiling)
        return limit
    except Exception:  # a guard must never stop a job
        return None


def empty_torch_cache() -> None:
    """torch.mps.empty_cache(), without freezing the app: empty_cache waits for every queued GPU command while it holds
    the GIL, so the server and the window's websocket stopped for as long as the GPU had work queued (5.4 s measured,
    2026-12-05). synchronize() waits without the GIL; empty_cache then only frees."""
    import torch

    torch.mps.synchronize()
    torch.mps.empty_cache()


def free_torch_modules(modules, chunk: int = 2 * 2**30) -> None:
    """Give the GPU memory of these modules back a few GB at a time. Emptying the cache frees every cached buffer in
    one call that holds the GIL: 0.6 s for LTX-2.5's 66 GB, during which the app does not answer. The modules are
    unusable afterwards (their weights become meta tensors)."""
    import torch

    freed = 0
    for module in modules:
        for m in module.modules():
            own = [*m.parameters(recurse=False), *m.buffers(recurse=False)]
            if any(t.device.type != "meta" for t in own):
                freed += sum(t.nbytes for t in own)
                m._apply(lambda t: t.to("meta"), recurse=False)
                if freed >= chunk:
                    empty_torch_cache()
                    freed = 0
    empty_torch_cache()


def release_mlx() -> None:
    """Give memory of dropped MLX models back to macOS: MLX keeps freed buffers in its own cache otherwise, so an
    "unloaded" model still held its tens of GB."""
    import gc

    import mlx.core as mx

    gc.collect()
    mx.clear_cache()


def cap_mlx() -> int | None:
    try:
        import mlx.core as mx

        ceiling = mx.device_info()["max_recommended_working_set_size"]
        limit = budget(mx.get_active_memory() + mx.get_cache_memory(), ceiling)
        mx.set_memory_limit(limit)
        return limit
    except Exception:
        return None


GB = 2**30
SWAP_WARN = 8 * GB


def _wired_limit() -> int:
    try:
        return int(subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True, timeout=2).stdout or 0) * 2**20
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0


WIRED = _wired_limit()  # 0 = macOS's default; read once: the Models screen asks for low_plan every second


def usable() -> int:
    """Bytes one job can hold on this Mac: the GPU's working set (macOS's default is 2/3 of the RAM up to 36 GB, 3/4
    above; iogpu.wired_limit_mb when the owner raised it), never more than the RAM minus RESERVE."""
    total = psutil.virtual_memory().total
    return min(WIRED or int(total * (2 / 3 if total <= 36 * GB else 3 / 4)), total - RESERVE)


def full_need(model, megapixels: float = 0, seconds: float = 0) -> float:
    """GB the full path (all weights on the GPU) takes at its peak: the measured peak plus gb_per_mp above 1 MP, and
    for a video gb_per_s for each second of clip above the model's default length (what peak_gb was measured at)."""
    d = model.defaults
    longer = max(0.0, seconds - (d["frames"] - 1) / d["fps"]) if seconds and "frames" in d else 0.0
    return model.peak_gb + model.gb_per_mp * max(0.0, megapixels - 1) + model.gb_per_s * longer


def low_plan(model, megapixels: float = 0, extra_gb: float = 0, seconds: float = 0) -> str | None:
    """The low-memory plan a job of `model` runs with (docs/LOW_MEMORY.md), None for the full path. Settings →
    Low-memory mode Off: never; On: always; Auto: when the full path does not fit this Mac. The plan is the first of
    model.low_plans (best quality first) that fits, else the smallest. extra_gb: what this kind of job takes above
    the plan's peak (an image edit: mlx_image.EDIT_EXTRA_GB).
    seconds: a video clip's length (engines.clip_seconds): a long clip may not fit the full path where a short one does.
    shortcut: need() leaves extra_gb out (the queue does not tell edits apart); a small Mac caps the wait below it.
    shortcut: a plan's own peak does not grow with the clip's length (only 5 s was measured streamed); measure it if a long streamed clip runs out"""
    if not model.low_plans or (choice := config.settings()["low_memory"]) == "off":
        return None
    room = usable()
    if choice == "auto" and full_need(model, megapixels, seconds) * GB <= room:
        return None
    sizes = [(name, peak + extra_gb + per * max(0.0, megapixels - 1)) for name, peak, per in model.low_plans]
    return next((name for name, gb in sizes if gb * GB <= room), sizes[-1][0])


def need(model, megapixels: float = 0, seconds: float = 0) -> int:
    """Bytes a job of `model` needs free before its model loads: its measured peak, plus model.gb_per_mp for each
    output megapixel above the first (upscale, text to image), or the same for its low-memory plan; rounded up to
    whole GB and capped at what a quiet Mac has (half the RAM minus the reserve; below 64 GB, the RAM minus twice the
    reserve, else a 24 GB Mac could never wait for its 13 GB)."""
    total = psutil.virtual_memory().total
    gb = full_need(model, megapixels, seconds)
    if plan := low_plan(model, megapixels, seconds=seconds):
        peak, per = next((p, q) for name, p, q in model.low_plans if name == plan)
        gb = peak + per * max(0.0, megapixels - 1)
    cap = total // 2 - RESERVE if total >= 64 * GB else total - 2 * RESERVE
    return max(0, min(math.ceil(gb) * GB, cap))


def _footprint(proc) -> int:
    """A process's physical footprint (what Activity Monitor shows, GPU buffers included; RSS misses those)."""
    buf = (ctypes.c_uint64 * 64)()  # rusage_info_v2; ri_phys_footprint is field 9
    try:
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(proc.pid, 2, buf) == 0:
            return buf[9]
        return proc.memory_info().rss
    except (OSError, psutil.Error):
        return 0


OWN_CAP = int(psutil.virtual_memory().total * 0.5)  # this app's own footprint: idle models are unloaded above this


def over_own_cap(need_bytes: int) -> bool:
    """Loading `need_bytes` more would put this app over half the Mac's memory (kept-loaded models stack up:
    SeedVR2 + LTX + Qwen reached 138 GB and, with other apps, ran macOS out of memory on 2026-12-05)."""
    return _footprint(psutil.Process()) + need_bytes > OWN_CAP


def shortfall(need_bytes: int) -> str | None:
    """None when `need_bytes` fits in what macOS can hand out now (free + reclaimable, minus RESERVE); else the stage
    text a waiting job shows, naming other copies of the app and heavy swap."""
    room = psutil.virtual_memory().available - RESERVE
    if need_bytes <= room:
        return None
    text = f"Waiting for memory · {need_bytes / GB:.0f} GB needed, {max(0, room) / GB:.0f} GB free"
    if copies := [f for p in config.other_copies() if (f := _footprint(p)) >= GB]:  # an idle copy holds <1 GB
        who = "another copy" if len(copies) == 1 else f"{len(copies)} other copies"
        text += f" ({who} of {config.DISPLAY_NAME} {'is' if len(copies) == 1 else 'are'} using {sum(copies) / GB:.0f} GB)"
    if (swap := psutil.swap_memory().used) > SWAP_WARN:
        text += f" · swap {swap / GB:.0f} GB in use"
    return text
