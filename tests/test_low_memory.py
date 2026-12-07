"""Low-memory mode (docs/LOW_MEMORY.md): which plan a job runs with, what it waits for, and what the Models list says."""

import types

import pytest

from test_api import client, real_need  # one app and temporary home for every API test

from atelier import config, models
from atelier.engines import memory

GB = 2**30


def mac(monkeypatch, ram_gb: int, choice: str = "auto"):
    """This Mac pretends to have `ram_gb` with macOS's default GPU limit, and Settings → Low-memory mode `choice`."""
    monkeypatch.setattr(memory.psutil, "virtual_memory", lambda: types.SimpleNamespace(total=ram_gb * GB))
    monkeypatch.setattr(memory, "RESERVE", memory.reserve(ram_gb * GB))
    monkeypatch.setattr(memory, "WIRED", 0)
    monkeypatch.setattr(config, "settings", lambda: config.DEFAULT_SETTINGS | {"low_memory": choice})


def test_the_reserve_is_a_quarter_of_a_small_mac_and_unchanged_from_64_gb():
    assert memory.reserve(16 * GB) == 4 * GB and memory.reserve(24 * GB) == 6 * GB and memory.reserve(32 * GB) == 8 * GB
    assert memory.reserve(64 * GB) == 16 * GB and memory.reserve(256 * GB) == int(25.6 * GB)


def test_auto_keeps_the_full_path_where_it_fits_and_picks_the_best_plan_that_fits(monkeypatch):
    qwen, ltx = models.BY_ID["qwen-image-2.1"], models.BY_ID["ltx-2.5"]
    mac(monkeypatch, 256)
    assert memory.low_plan(qwen) is None and memory.low_plan(ltx) is None
    mac(monkeypatch, 64)  # 48 GB for a job: the image's 48 GB fits, the video's 72 does not
    assert memory.low_plan(qwen) is None and memory.low_plan(ltx) == "mlx-q8"
    mac(monkeypatch, 24)  # 16 GB: 8-bit transformer (14 GB)
    assert memory.low_plan(qwen) == "q8" and memory.low_plan(qwen, 4.2) == "q8"
    mac(monkeypatch, 16)  # 10.7 GB: the transformer is streamed too
    assert memory.low_plan(qwen) == "stream"
    mac(monkeypatch, 8)  # nothing fits: the smallest plan, the guard decides
    assert memory.low_plan(qwen) == "stream"
    assert memory.low_plan(models.BY_ID["facefusion"]) is None  # no low-memory path


def test_on_and_off_override_auto(monkeypatch):
    qwen = models.BY_ID["qwen-image-2.1-turbo"]
    mac(monkeypatch, 256, "on")
    assert memory.low_plan(qwen) == "q8"
    mac(monkeypatch, 24, "off")
    assert memory.low_plan(qwen) is None


def test_a_small_mac_waits_for_the_low_memory_peak(monkeypatch):
    qwen, ltx = models.BY_ID["qwen-image-2.1"], models.BY_ID["ltx-2.5"]
    mac(monkeypatch, 32)  # 21 GB for a job: q8 for images, the MLX plan for video
    assert real_need(qwen) == 14 * GB
    assert real_need(qwen, 2048 * 2048 / 1e6) == 15 * GB  # 14 + 0.3 x 3.2, rounded up
    assert real_need(ltx) == 7 * GB  # the MLX plan at 5 s
    mac(monkeypatch, 24)  # a quiet 24 GB Mac has 12 GB: a job waits for that much, not for more than it can ever get
    assert real_need(qwen) == 12 * GB and real_need(ltx) == 7 * GB
    mac(monkeypatch, 16)
    assert real_need(qwen) == 8 * GB  # the stream plan's 7.5, rounded up


def test_models_list_says_which_models_run_in_low_memory_mode_and_how_long_they_take(monkeypatch):
    mac(monkeypatch, 24)
    monkeypatch.setitem(config.TIER, "gpu_cores", 16)
    listed = {m["id"]: m for m in client.get("/api/models").json()}
    turbo = models.BY_ID["qwen-image-2.1-turbo"]
    assert listed["qwen-image-2.1-turbo"]["low_memory"] and not listed["facefusion"]["low_memory"]
    # the reference time x 64/16 cores, plus the text encoder read from the drive
    assert listed["qwen-image-2.1-turbo"]["estimate_s"] == round(turbo.seconds["q8"] * 4 + turbo.drive_gb["q8"] / models.DRIVE_GBPS)
    assert set(listed["ltx-2.5"]["estimate_s"]) == {"best", "fast"}


def test_an_edit_takes_the_smaller_plan_when_its_extra_memory_does_not_fit(monkeypatch):
    mac(monkeypatch, 24)  # 16 GB: text to image 14 GB fits in 8-bit, an edit's 17 does not
    qwen = models.BY_ID["qwen-image-2.1-turbo"]
    assert memory.low_plan(qwen) == "q8" and memory.low_plan(qwen, 0, 3) == "stream"
    mac(monkeypatch, 32)
    assert memory.low_plan(qwen, 0, 3) == "q8"


def test_a_longer_clip_needs_more_memory(monkeypatch):
    ltx, qwen = models.BY_ID["ltx-2.5"], models.BY_ID["qwen-image-2.1"]
    assert memory.full_need(ltx) == memory.full_need(ltx, 0, 5) == 72  # a 5 s clip (the default) waits exactly as before
    assert memory.full_need(ltx, 0, 10) == 86 and memory.full_need(ltx, 0, 15) == 100  # measured 84.8 and 99.7 GB
    assert memory.full_need(qwen, 0, 15) == memory.full_need(qwen)  # images have no length
    mac(monkeypatch, 256)
    assert real_need(ltx, 0, 15) == 100 * GB and real_need(ltx, 0, 3) == 72 * GB
    mac(monkeypatch, 128)  # 96 GB for a job: a 10 s clip runs on the full path, a 15 s clip on the MLX plan
    assert memory.low_plan(ltx, seconds=10) is None and memory.low_plan(ltx, seconds=15) == "mlx-q8"
    assert real_need(ltx, 0, 15) == 13 * GB  # the plan's 7 GB at 5 s + 0.6 GB per second above


def test_the_queue_waits_for_each_clip_of_a_long_video_by_its_own_length(monkeypatch):
    from test_api import FakeEngine, long_clip_engine, orig_run, wait
    from atelier import engines, jobs

    asked = []
    monkeypatch.setattr(jobs.memory, "need", lambda model, mp=0, seconds=0, later=False: asked.append(round(seconds, 2)) or 0)
    engines._loaded.pop("ltx_video", None)  # not loaded: each first run checks before it loads
    FakeEngine.run = long_clip_engine([])
    try:
        j = wait(client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "w", "frames": 45 * 24 + 1, "width": 64, "height": 64}}).json()["id"])
    finally:
        FakeEngine.run = orig_run
    assert j["state"] == "done" and asked and set(asked) == {12.0}  # 4 clips of 12 s (each repeats a second), never 45 s
    assert engines.clip_seconds(types.SimpleNamespace(kind="video", params={"frames": 121, "fps": 24})) == 5
    assert engines.clip_seconds(types.SimpleNamespace(kind="image", params={"frames": 121})) == 0


def test_upscale_runs_tiled_only_where_nothing_else_fits(monkeypatch):
    seedvr2 = models.BY_ID["seedvr2-7b"]
    x2, x4 = 2048 * 2048 / 1e6, 4096 * 4096 / 1e6  # a 1024² picture ×2 and ×4
    mac(monkeypatch, 256)  # the owner's Mac, as before: the full path; ×4 of 1024² (299 GB in full) 8-bit
    assert memory.low_plan(seedvr2, x2) is None and memory.low_plan(seedvr2, x4) == "q8"
    mac(monkeypatch, 256, "on")
    assert memory.low_plan(seedvr2, 1) == "q8" and memory.low_plan(seedvr2, x4) == "q8"
    mac(monkeypatch, 24)  # 16 GB: 4-bit in one piece up to ~1.5 MP out, tiled above
    assert memory.low_plan(seedvr2, 1) == "q4" and memory.low_plan(seedvr2, x2) == "tiled"
    mac(monkeypatch, 16)  # 10.7 GB: always tiled, ×4 included
    assert memory.low_plan(seedvr2, 1) == memory.low_plan(seedvr2, x4) == "tiled"
    assert memory.plan_gb(seedvr2, "tiled", x4) * GB <= memory.usable()
    assert real_need(seedvr2, x2) == 8 * GB  # 9.3, capped at what a quiet 16 GB Mac has


def test_dit_tiles_cover_the_latent_with_overlap_and_blend_to_the_untiled_result():
    pytest.importorskip("mflux")
    import mlx.core as mx

    from atelier.engines.mlx_upscale import DIT_OVERLAP, DIT_TILE, TiledDiT, ramp, tile_starts

    assert tile_starts(100) == [0] and tile_starts(DIT_TILE) == [0]
    for size in (130, 256, 300, 512, 592):
        starts = tile_starts(size)
        assert starts[0] == 0 and starts[-1] + DIT_TILE == size and all(s % 2 == 0 for s in starts)
        assert all(DIT_OVERLAP - 2 <= a + DIT_TILE - b < DIT_TILE for a, b in zip(starts, starts[1:]))
    w = ramp(DIT_TILE, first=False, last=False)
    assert float(w.min()) > 0 and float(w[DIT_TILE // 2]) == 1 and float(w[0]) == float(w[-1]) < 0.05
    assert float(ramp(DIT_TILE, first=True, last=True).min()) == 1

    per_latent = lambda txt, vid, timestep: vid[:, :16] * 2 + 1  # noqa: E731  (anything per latent comes out unchanged)
    vid = mx.random.normal((1, 33, 1, 300, 212))
    assert float(mx.abs(TiledDiT(per_latent)(None, vid, None) - per_latent(None, vid, None)).max()) < 1e-5


def test_the_tiled_upscale_swaps_the_transformer_only_for_its_job_and_never_lowers_the_factor(monkeypatch):
    pytest.importorskip("mflux")
    from PIL import Image

    from atelier.engines import mlx_upscale

    seen = []

    class Fake:
        def __init__(self, **kw):
            self.transformer, self.tiling_config = "dit", mlx_upscale.TilingConfig()

        def generate_image(self, seed, image_path, resolution):
            seen.append((type(self.transformer).__name__, self.tiling_config, resolution.value))
            return types.SimpleNamespace(image=Image.new("RGB", (8, 8)))

    monkeypatch.setattr(mlx_upscale, "SeedVR2", Fake)
    monkeypatch.setattr(mlx_upscale, "cap_mlx", lambda: GB)  # 1 GB free: the one-piece paths would lower the factor
    monkeypatch.setattr(mlx_upscale, "release_mlx", lambda: None)
    Image.new("RGB", (2000, 1500)).save(config.UPLOADS / "tile.png")  # 12 MP out: 60 GB at GB_PER_MP
    engine, model = mlx_upscale.Engine(), models.BY_ID["seedvr2-7b"]
    for plan in ("tiled", "q4"):
        monkeypatch.setattr(mlx_upscale, "low_plan", lambda *_, plan=plan: plan)
        job = types.SimpleNamespace(id="tile" + plan, params={"image": "tile.png", "scale": 2}, outputs=[])
        try:
            engine.run(job, model, lambda f, s="": None)
        except RuntimeError as e:
            seen.append(str(e)[:20])
    assert seen[0] == ("TiledDiT", mlx_upscale.TILED_VAE, 2.0) and engine._model.transformer == "dit"
    assert seen[1] == "Not enough free memo"  # 4-bit in one piece: as before
