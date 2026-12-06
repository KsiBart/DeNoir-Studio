"""Low-memory mode (docs/LOW_MEMORY.md): which plan a job runs with, what it waits for, and what the Models list says."""

import types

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
    assert memory.low_plan(qwen) is None and memory.low_plan(ltx) == "stream"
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
    mac(monkeypatch, 32)  # 21 GB for a job: q8 for images, streaming for video
    assert real_need(qwen) == 14 * GB
    assert real_need(qwen, 2048 * 2048 / 1e6) == 15 * GB  # 14 + 0.3 x 3.2, rounded up
    assert real_need(ltx) == 16 * GB  # its 18 GB capped at what a quiet 32 GB Mac has (32 - 2 x 8)
    mac(monkeypatch, 24)  # a quiet 24 GB Mac has 12 GB: a job waits for that much, not for more than it can ever get
    assert real_need(qwen) == real_need(ltx) == 12 * GB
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
