"""The video engine's low-memory plans (docs/MLX_VIDEO.md, "Step 2 · wiring"): which plan a clip runs with, the
fallback when MLX can't start, the clip length a small Mac allows, the prepared files on disk, and no half MP4 after
a cancel. No model weights, no GPU."""

import os
import tempfile

os.environ.setdefault("ATELIER_HOME", tempfile.mkdtemp(prefix="denoir-test-"))  # before atelier: remove() deletes files

import importlib.util  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from test_api import client, real_need  # noqa: E402  (one app and temporary home for every API test)
from test_low_memory import GB, mac  # noqa: E402

from atelier import config, jobs, long_video, models  # noqa: E402
from atelier.engines import ltx_video, memory  # noqa: E402

LTX = models.BY_ID["ltx-2.5"]


@pytest.fixture(autouse=True)
def mlx_state(monkeypatch):
    monkeypatch.setattr(memory, "MLX_VIDEO", True)  # as on a Mac with mlx installed; tests that break it restore it


def test_the_full_path_stays_where_it_fits_and_mlx_streams_where_it_does_not(monkeypatch):
    mac(monkeypatch, 256)
    assert memory.low_plan(LTX) is None and memory.low_plan(LTX, seconds=15) is None  # the owner's Mac: as before
    assert real_need(LTX) == 72 * GB
    mac(monkeypatch, 128)  # 96 GB for a job: 10 s full, 15 s (every clip of a long video) on the MLX plan
    assert memory.low_plan(LTX, seconds=10) is None and memory.low_plan(LTX, seconds=15) == "mlx-q8"
    for ram in (64, 32, 24, 16):
        mac(monkeypatch, ram)
        assert memory.low_plan(LTX) == "mlx-q8"
    mac(monkeypatch, 256, "on")  # Settings → Low-memory mode On: the MLX plan on any Mac (how it is tested on a big one)
    assert memory.low_plan(LTX) == "mlx-q8"
    mac(monkeypatch, 24, "off")
    assert memory.low_plan(LTX) is None


def test_the_torch_stream_plan_takes_over_when_mlx_is_missing(monkeypatch):
    mac(monkeypatch, 64)
    monkeypatch.setattr(memory, "MLX_VIDEO", False)
    assert memory.low_plan(LTX) == "stream"
    assert real_need(LTX) == 16 * GB  # the torch plan's 18 GB, capped at what a quiet 64 GB Mac has
    monkeypatch.setattr(memory, "MLX_VIDEO", None)  # not checked yet, and mlx not installed
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert memory.low_plan(LTX) == "stream"


def test_the_engine_falls_back_with_a_message_when_mlx_cannot_start(monkeypatch):
    monkeypatch.setitem(sys.modules, "atelier.engines.mlx_video.blocks", None)  # importing it raises ImportError
    if package := sys.modules.get("atelier.engines.mlx_video"):  # imported by an earlier test: `from . import` reads this first
        monkeypatch.delattr(package, "blocks", raising=False)
    shown = []
    assert ltx_video.Engine()._mlx_start(LTX, lambda f, stage="": shown.append(stage)) is None
    assert shown == [ltx_video.FALLBACK] and memory.MLX_VIDEO is False
    mac(monkeypatch, 24)
    assert memory.low_plan(LTX) == "stream"  # every later clip, and the queue's wait, use the torch plan


def _start_failing(monkeypatch, error):
    """_mlx_start on a Mac where mlx imports but preparing the files raises `error`."""
    from atelier.engines.mlx_video import prequant

    monkeypatch.setattr(ltx_video, "_snapshot", lambda repo: config.MODELS)
    monkeypatch.setattr(prequant, "ensure", lambda *a, **k: (_ for _ in ()).throw(error))
    shown = []
    got = ltx_video.Engine()._mlx_start(LTX, lambda f, stage="": shown.append(stage))
    return got, shown


def test_a_full_drive_falls_back_for_this_video_only(monkeypatch):
    pytest.importorskip("mlx.core")
    from atelier.engines.mlx_video import prequant

    assert _start_failing(monkeypatch, prequant.NoSpace("Preparing the video model needs 31 GB free")) == (None, [ltx_video.FALLBACK])
    assert memory.MLX_VIDEO is True  # the next video tries MLX again


def test_any_other_start_failure_falls_back_for_good(monkeypatch):
    pytest.importorskip("mlx.core")
    assert _start_failing(monkeypatch, AttributeError("diffusers changed")) == (None, [ltx_video.FALLBACK])
    assert memory.MLX_VIDEO is False
    with pytest.raises(jobs.Cancelled):  # Stop while preparing: the job stops, no fallback
        _start_failing(monkeypatch, jobs.Cancelled())


def test_the_last_frames_of_a_decode_keep_only_the_chunks_they_are_in():
    import collections

    for sizes, keep in (([9, 8, 8, 8], 25), ([9, 8, 8, 8], 24), ([9, 8, 8, 8], 8), ([9, 8, 8, 8, 5], 13), ([9], 5), ([9, 8], 30)):
        chunks = [torch.arange(sum(sizes[:i]), sum(sizes[:i + 1])) for i in range(len(sizes))]
        tail: collections.deque = collections.deque()
        for c in chunks:
            ltx_video._keep_last(tail, c, keep)
            assert sum(map(len, tail)) - len(tail[0]) < keep  # never a chunk more than the last frames need
        assert torch.cat(list(tail))[-keep:].tolist() == torch.cat(chunks)[-keep:].tolist(), (sizes, keep)


def test_a_plan_needs_more_memory_for_a_longer_clip(monkeypatch):
    peak, per_s = next((e[1], e[3]) for e in LTX.low_plans if e[0] == "mlx-q8")
    assert memory.plan_gb(LTX, "mlx-q8") == memory.plan_gb(LTX, "mlx-q8", seconds=5) == peak
    assert memory.plan_gb(LTX, "mlx-q8", seconds=15) == pytest.approx(peak + 10 * per_s)
    assert memory.plan_gb(LTX, "stream", seconds=15) == 18  # no per-second figure: as measured at 5 s
    mac(monkeypatch, 256, "on")  # the wait is capped on small Macs; a big one waits for the whole peak
    assert real_need(LTX, 0, 15) == int(np.ceil(peak + 10 * per_s)) * GB


def test_partial_mp4_is_deleted_when_the_encode_is_cancelled(tmp_path):
    from diffusers.utils import encode_video

    out = tmp_path / "clip.mp4"

    def chunks():
        yield torch.zeros(8, 64, 64, 3, dtype=torch.uint8)
        raise jobs.Cancelled()  # progress() raises this between decoded chunks

    with pytest.raises(jobs.Cancelled), ltx_video._removed_on_failure(out):
        encode_video(chunks(), fps=24, output_path=str(out), audio=torch.zeros(2, 4800), audio_sample_rate=48000)
    assert not out.exists()
    with ltx_video._removed_on_failure(out):  # a finished clip stays
        encode_video(iter([torch.zeros(9, 64, 64, 3, dtype=torch.uint8)]), fps=24, output_path=str(out))
    assert out.stat().st_size > 0


def test_prepared_files_count_in_the_model_size_and_go_with_the_model(monkeypatch):
    root = config.MODELS / "mlx-video"
    assert config.MODELS.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve()), config.MODELS  # never the real models
    for name in ("ltx-2.5-transformer-q8", "ltx-2.5-text-encoder-q8", ".ltx-2.5-transformer-q4.partial"):
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "block00.safetensors").write_bytes(b"0" * 10**8)
    (root / "other-model-q8").mkdir(exist_ok=True)
    (root / "ltx-2.5-other-q8").mkdir(exist_ok=True)  # a name that only starts like this model's: not its files
    try:
        listed = next(m for m in client.get("/api/models").json() if m["id"] == LTX.id)
        assert listed["size_gb"] == round(LTX.size_gb + 0.3, 1)
        assert client.get("/api/models/disk").json()["installed_gb"] == pytest.approx(
            sum(m.size_gb for m in models.CATALOG if models.is_installed(m)) + 0.3, abs=0.01)
        monkeypatch.setattr(models, "_marker", lambda m: config.MODELS / f"{m.id}.removed-test")  # keep the test install
        assert models.remove(LTX) == 3 * 10**8
        assert sorted(p.name for p in root.iterdir()) == ["ltx-2.5-other-q8", "other-model-q8"]  # other files stay
        assert models.prepared(LTX) == []
    finally:
        import shutil

        shutil.rmtree(root, ignore_errors=True)


def test_a_small_mac_makes_shorter_clips_and_says_so(monkeypatch):
    mac(monkeypatch, 16)  # 10.7 GB for a job: even a long video's later 5 s clip (counted as 12 s) is over; 5 s is the floor
    assert memory.clip_cap(LTX) == 5
    listed = next(m for m in client.get("/api/models").json() if m["id"] == LTX.id)
    assert listed["clip_seconds"] == 5
    # a video on its own carries no tail: one clip up to 11 s (7 + 0.6 x 6 = 10.6 GB), joined 5 s clips above
    assert memory.clip_cap(LTX, later=False) == listed["single_clip_seconds"] == 11
    assert not long_video.is_long(LTX, {"frames": 10 * 24 + 1, "fps": 24}) and not long_video.is_long(LTX, {"frames": 11 * 24 + 1, "fps": 24})
    assert long_video.is_long(LTX, {"frames": 12 * 24 + 1, "fps": 24})
    assert len(long_video.plan(12 * 24 + 1, 24, memory.clip_cap(LTX))) == 3  # 12 s: three ~5 s clips
    assert len(long_video.plan(60 * 24 + 1, 24, memory.clip_cap(LTX))) == 15  # 60 s: 15 clips of ~5 s, not 5 of ~13
    assert real_need(LTX, 0, 5, later=True) == 8 * GB  # 11.2 GB, capped at what a quiet 16 GB Mac has
    mac(monkeypatch, 24)  # 16 GB: a later clip of 13 s (counted as 20 s) takes 16 GB; a single 15 s clip 13 GB
    assert memory.clip_cap(LTX) == 13 and memory.clip_cap(LTX, later=False) == 15
    assert not long_video.is_long(LTX, {"frames": 15 * 24 + 1, "fps": 24}) and long_video.is_long(LTX, {"frames": 16 * 24 + 1, "fps": 24})
    for ram in (32, 64, 256):  # where 15 s fits, nothing changes
        mac(monkeypatch, ram)
        assert memory.clip_cap(LTX) == 15
        assert not long_video.is_long(LTX, {"frames": 15 * 24 + 1, "fps": 24})
    mac(monkeypatch, 32)  # 21 GB for a job: a later clip waits for the memory of one 7 s longer
    assert real_need(LTX, 0, 5, later=True) == 12 * GB and real_need(LTX, 0, 5) == 7 * GB
    mac(monkeypatch, 16, "off")  # the full path's length on any Mac when low-memory mode is off
    assert memory.clip_cap(LTX) == 15
    monkeypatch.setattr(memory, "MLX_VIDEO", False)  # the torch plan has no per-second figure: no cap from it
    mac(monkeypatch, 16)
    assert memory.clip_cap(LTX) == 15
