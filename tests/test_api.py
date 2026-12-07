"""API + queue tests with a fake engine and a temporary home folder. No models, runs in seconds."""

import json
import os
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

os.environ["ATELIER_HOME"] = tempfile.mkdtemp(prefix="atelier-test-")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from atelier import config, engines, models  # noqa: E402


class FakeEngine:
    def run(self, job, model, progress):
        if job.params.get("count"):  # like mlx_image: each image shows up in job.outputs as soon as it is saved
            outs = []
            for i in range(job.params["count"]):
                time.sleep(0.3)
                out = engines.output_path(job, "png", i + job.params.get("_index", 0))
                out.write_bytes(b"png")
                outs.append(out)
                job.outputs.append(str(out.relative_to(config.OUTPUTS)))
                progress((i + 1) / job.params["count"], f"Image {i + 1}")
            return outs
        if job.params.get("fake_mp4"):  # a real one-second video, for the poster frame
            out = engines.output_path(job, "mp4")
            write_mp4(out)
            return [out]
        for i in range(5):
            progress((i + 1) / 5, f"step {i + 1}")
            time.sleep(0.02 if not job.params.get("slow") else 0.2)
        out = engines.output_path(job, "png")
        out.write_bytes(b"png")
        return [out]

    def unload(self):
        pass


def write_mp4(path, seconds=1, fps=8):
    import av
    import numpy as np

    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        for i in range(seconds * fps):
            frame = np.full((48, 64, 3), (200, 40, 40) if i == 0 else (20, 20, 200), np.uint8)  # the first frame is red
            for p in s.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


fake = types.ModuleType("fake_engine")
fake.Engine = FakeEngine
sys.modules["fake_engine"] = fake
engines.ENGINES["mlx_image"] = "fake_engine"
engines.ENGINES["ltx_video"] = "fake_engine"
engines.ENGINES["mlx_upscale"] = "fake_engine"
engines.ENGINES["birefnet"] = "fake_engine"
(config.MODELS / "qwen-image-2.1.installed").write_text("test")
(config.MODELS / "ltx-2.5.installed").write_text("test")
(config.MODELS / "seedvr2-7b.installed").write_text("test")
(config.MODELS / "birefnet.installed").write_text("test")

from atelier.engines import memory  # noqa: E402

real_need = memory.need
memory.need = lambda model, megapixels=0, seconds=0, later=False, least_mp=0: 0  # this Mac's real free memory must not hold up the tests; the memory tests set their own

from atelier.server import app  # noqa: E402

client = TestClient(app)


def wait(job_id, states=("done", "error", "cancelled"), timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        job = next(j for j in client.get("/api/jobs").json() if j["id"] == job_id)
        if job["state"] in states:
            return job
        time.sleep(0.02)
    raise AssertionError(f"job stuck in {job['state']}")


def test_models_list_reports_install_state():
    states = {m["id"]: m["status"]["state"] for m in client.get("/api/models").json()}
    assert states["qwen-image-2.1"] == "installed"
    assert states["qwen-image-2.1-turbo"] == "available"


def test_image_job_runs_and_writes_output():
    job = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "a cat"}}).json()
    done = wait(job["id"])
    assert done["state"] == "done" and done["progress"] == 1
    assert (config.OUTPUTS / done["outputs"][0]).read_bytes() == b"png"
    assert client.get(f"/outputs/{done['outputs'][0]}").status_code == 200


def test_cancel_running_job():
    job = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "x", "slow": True}}).json()
    wait(job["id"], states=("running",))
    client.post(f"/api/jobs/{job['id']}/cancel")
    assert wait(job["id"])["state"] == "cancelled"


def test_delete_removes_files():
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "y"}}).json()["id"])
    client.delete(f"/api/jobs/{job['id']}")
    assert not (config.OUTPUTS / job["outputs"][0]).exists()
    assert job["id"] not in [j["id"] for j in client.get("/api/jobs").json()]


@pytest.mark.parametrize(
    "body, status",
    [
        ({"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "  "}}, 400),
        ({"kind": "image", "model": "nope", "params": {"prompt": "a"}}, 404),
        ({"kind": "image", "model": "qwen-image-2.1-turbo", "params": {"prompt": "a"}}, 409),
        ({"kind": "video", "model": "qwen-image-2.1", "params": {"prompt": "a"}}, 400),
        ({"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "a", "image": "../../etc/passwd"}}, 400),
        ({"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "a", "image": "missing.png"}}, 400),
        ({"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "a scene", "scene_prompts": 5}}, 400),
        ({"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "a scene", "scene_prompts": "nude child"}}, 400),
    ],
)
def test_rejects_bad_jobs(body, status):
    assert client.post("/api/jobs", json=body).status_code == status


def test_an_uploaded_page_is_served_inert():
    name = client.put("/api/uploads/a.html", content=b"<script>fetch('/api/jobs')</script>").json()["name"]
    r = client.get(f"/uploads/{name}")
    assert r.headers["content-security-policy"] == "sandbox" and r.headers["x-content-type-options"] == "nosniff"


def test_upload_gets_random_name():
    r = client.put("/api/uploads/my face.JPG", content=b"jpeg")
    name = r.json()["name"]
    assert name.endswith(".jpg") and "face" not in name
    assert (config.UPLOADS / name).read_bytes() == b"jpeg"
    assert client.put("/api/uploads/noextension", content=b"x").status_code == 400


def test_plan_files_keeps_only_indexed_shards(monkeypatch, tmp_path):
    index = tmp_path / "index.json"
    index.write_text('{"weight_map": {"a": "m-1-of-2.safetensors", "b": "m-2-of-2.safetensors"}}')
    siblings = [types.SimpleNamespace(rfilename=f, size=1) for f in [
        "t/m.safetensors.index.json", "t/m-1-of-2.safetensors", "t/m-2-of-2.safetensors",
        "t/m-1-of-4.safetensors", "full/x.safetensors", "vae/v.safetensors"]]
    monkeypatch.setattr(models, "HfApi", lambda: types.SimpleNamespace(model_info=lambda *a, **k: types.SimpleNamespace(siblings=siblings, sha="abc")))
    monkeypatch.setattr(models, "hf_hub_download", lambda repo, f, revision=None: str(index))
    planned, sha = models.plan_files("r", ("full/*",))
    files = [f for f, _ in planned]
    assert sha == "abc"
    assert files == ["t/m-1-of-2.safetensors", "t/m-2-of-2.safetensors", "t/m.safetensors.index.json", "vae/v.safetensors"]


def test_settings_validate_and_flag_restart(tmp_path):
    body = client.get("/api/settings").json()
    assert body["values"]["theme"] == "system" and not body["restart_needed"]
    assert client.put("/api/settings", json={"theme": "purple"}).status_code == 400
    assert client.put("/api/settings", json={"port": 80}).status_code == 400
    assert client.put("/api/settings", json={"models_dir": "relative/path"}).status_code == 400
    for raw in ("null", "[]", "1", '"x"', '{"port":[]}', '{"port":{}}', '{"port":1e400}', '{"parallel_jobs":[]}',
                '{"prompt_helper_timeout":{}}', '{"models_dir":true}', '{"data_dir":1.5}', '{"data_dir":[1]}',
                '{"share_on_network":"false"}', '{"keep_models_loaded":"no"}', '{"port":7904.5}', '{"parallel_jobs":2.7}'):
        assert client.put("/api/settings", content=raw).status_code == 400, raw  # a client's mistake, never a 500
    assert client.put("/api/settings", json={"port": "abc"}).json()["detail"] == "port: a whole number"  # not int()'s own text
    assert not client.get("/api/settings").json()["values"]["share_on_network"]
    (tmp_path / "file").write_text("")  # a folder can't be made inside a file: plain words, no "[Errno 20]"
    bad = client.put("/api/settings", json={"data_dir": str(tmp_path / "file" / "d")}).json()["detail"]
    assert bad.startswith("Can't create a folder at") and "Errno" not in bad
    r = client.put("/api/settings", json={"theme": "dark", "models_dir": str(tmp_path / "m"), "unknown": 1}).json()
    assert r["values"]["theme"] == "dark" and r["restart_needed"] and "unknown" not in r["values"]
    assert (tmp_path / "m").is_dir()
    client.put("/api/settings", json={"models_dir": ""})
    assert not client.get("/api/settings").json()["restart_needed"]


def test_settings_restart_pending_names_each_key(tmp_path):
    r = client.put("/api/settings", json={"port": 7999, "models_dir": str(tmp_path / "m")}).json()
    assert r["restart_pending"] == ["models_dir", "port"]
    r = client.put("/api/settings", json={"port": None, "models_dir": None}).json()
    assert r["restart_pending"] == [] and not r["restart_needed"]


def test_settings_report_the_port_in_use(monkeypatch):
    from atelier import server

    monkeypatch.setattr(server, "listen_port", 7881)
    monkeypatch.setattr(server.network, "local_url", lambda port: f"http://studio-mac.local:{port}")
    net = client.get("/api/settings").json()["network"]
    assert net["port"] == 7881 and net["url"] == "http://studio-mac.local:7881"


def test_storage_shows_drive_space_and_results_size(monkeypatch):
    from atelier import server

    (config.OUTPUTS / "storage-probe.bin").write_bytes(b"x" * 5000)
    (config.MODELS / "hf" / "not-results.bin").write_bytes(b"x" * 9000)  # models live inside the data folder here
    server._used.clear()
    body = client.get("/api/storage").json()
    for k in ("models", "data"):
        f = body[k]
        assert f["drive"] and f["free"] > 0 and f["total"] >= f["free"] and not f["custom"] and f["missing"] is None
        assert Path(f["path"]).parts[-len(f["folders"]):] == tuple(f["folders"])
    assert body["data"]["used"] >= 5000 and body["data"]["used"] < 9000 + 5000 + 10_000_000
    server._used.clear()
    used = client.get("/api/storage").json()["data"]["used"]
    (config.MODELS / "hf" / "bigger.bin").write_bytes(b"x" * 100_000)
    server._used.clear()
    assert client.get("/api/storage").json()["data"]["used"] == used  # the models folder is not counted as results
    # a chosen folder on an unplugged drive is reported by the drive's name
    monkeypatch.setattr(config, "settings", lambda: config.DEFAULT_SETTINGS | {"data_dir": "/Volumes/No Such SSD/DeNoir/data"})
    assert client.get("/api/storage").json()["data"]["missing"] == "No Such SSD"


def test_drive_names_follow_finder():
    from atelier import server

    assert server._drive(Path("/Volumes/Studio SSD/a/b")) == ("Studio SSD", Path("/Volumes/Studio SSD"))
    name, mount = server._drive(Path("/Users/x/Library"))
    assert mount == Path("/") and name


def test_open_settings_file_reveals_it(monkeypatch):
    from atelier import server

    calls = []
    monkeypatch.setattr(server.subprocess, "run", lambda args, **k: calls.append(args))
    client.put("/api/settings", json={"theme": "dark"})
    assert client.post("/api/open/settings").status_code == 200 and calls[-1] == ["open", "-R", str(config.SETTINGS_FILE)]
    client.put("/api/settings", json={"theme": None})
    assert client.post("/api/open/nope").status_code == 404


def test_unload_refused_while_running():
    job = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "x", "slow": True}}).json()
    wait(job["id"], states=("running",))
    assert client.post("/api/engines/unload").status_code == 409
    wait(job["id"])
    assert client.post("/api/engines/unload").status_code == 200


def test_tier_defaults_follow_hardware_and_only_overrides_are_stored(monkeypatch):
    from atelier import config as c

    monkeypatch.setitem(c.TIER, "recommended", {"image_precision": "8", "keep_models_loaded": False, "video_cpu_offload": True})
    client.put("/api/settings", json={"image_precision": None, "keep_models_loaded": None, "video_cpu_offload": None})
    body = client.get("/api/settings").json()
    assert body["values"]["image_precision"] == "8" and "image_precision" not in body["overridden"]
    body = client.put("/api/settings", json={"image_precision": "bf16"}).json()
    assert body["values"]["image_precision"] == "bf16" and "image_precision" in body["overridden"]
    assert "keep_models_loaded" not in __import__("json").loads(c.SETTINGS_FILE.read_text())  # automatic values are never frozen
    body = client.put("/api/settings", json={"image_precision": None}).json()
    assert body["values"]["image_precision"] == "8" and "image_precision" not in body["overridden"]


def test_version_compare():
    from atelier.updates import newer

    assert newer("v0.2.0", "0.1.9") and newer("1.0.0", "0.10.0") and not newer("0.1.0", "0.1.0") and not newer("v0.1.0", "0.2.0")


def test_model_update_detects_new_revision(monkeypatch):
    m = models.BY_ID["qwen-image-2.1"]
    (config.MODELS / "qwen-image-2.1.installed").write_text('{"revision": "old"}')
    fake = types.SimpleNamespace(
        model_info=lambda repo, **k: types.SimpleNamespace(sha="new", created_at=__import__("datetime").datetime(2026, 9, 1)),
        list_models=lambda **k: [],
    )
    monkeypatch.setattr(models, "HfApi", lambda: fake)
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    found = models.check_updates()
    assert found["models"][m.id]["revision"] == "new"
    assert models.status(m)["update"]["revision"] == "new"
    (config.MODELS / "qwen-image-2.1.installed").write_text("test")  # legacy marker: becomes the baseline, no update
    assert m.id not in models.check_updates()["models"]
    assert models.installed_revision(m) == "new"


def test_publisher_watch_matches_only_base_models():
    import re

    pattern = {w[3]: w[2] for w in models.WATCH}
    assert re.fullmatch(pattern["Qwen-Image"], "Qwen-Image-2.2") and re.fullmatch(pattern["Qwen-Image"], "Qwen-Image-3-Turbo")
    assert not re.fullmatch(pattern["Qwen-Image"], "Qwen-Image-Edit-2511")
    assert re.fullmatch(pattern["LTX"], "LTX-3-Diffusers") and not re.fullmatch(pattern["LTX"], "LTX-2.5-22b-IC-LoRA-Restore")


def test_app_update_fast_forwards_to_release_and_refuses_local_edits(monkeypatch, tmp_path):
    import subprocess as sp

    from atelier import updates

    git = lambda cwd, *a: sp.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd, check=True, capture_output=True)
    origin, clone = tmp_path / "origin", tmp_path / "clone"
    origin.mkdir()
    git(origin, "init", "-q", "-b", "main")
    (origin / "app.txt").write_text("0.1.0")
    git(origin, "add", "-A"); git(origin, "commit", "-qm", "v0.1.0")
    git(tmp_path, "clone", "-q", str(origin), str(clone))
    (origin / "app.txt").write_text("0.2.0")
    git(origin, "commit", "-qam", "v0.2.0"); git(origin, "tag", "v0.2.0")

    monkeypatch.setattr(updates, "ROOT", clone)
    monkeypatch.setattr(updates, "current", lambda: "0.1.0")
    monkeypatch.setattr(updates, "_fetch_latest", lambda: {"version": "0.2.0", "tag": "v0.2.0", "notes": "", "url": "", "published": None})
    monkeypatch.setattr(updates, "_uv", lambda: "true")  # `true sync --frozen` succeeds without touching anything

    (clone / "app.txt").write_text("my edit")
    assert updates.check(force=True)["blocked"]  # local edits: never overwritten
    git(clone, "checkout", "--", "app.txt")
    st = updates.check(force=True)
    assert st["available"] and not st["blocked"]
    updates.apply()
    assert (clone / "app.txt").read_text() == "0.2.0"


def test_memory_budget_keeps_the_macos_reserve(monkeypatch):
    from atelier.engines import memory

    GB = 2**30
    monkeypatch.setattr(memory, "RESERVE", 25 * GB)
    monkeypatch.setattr(memory, "free_and_file_cache", lambda: (150 * GB, 40 * GB))
    # this Mac's real `available` must not count: above 190 GB (an idle 256 GB Mac) it raised the budget and failed the test
    monkeypatch.setattr(memory.psutil, "virtual_memory", lambda: types.SimpleNamespace(total=256 * GB, available=0))
    assert memory.budget(own=70 * GB, ceiling=240 * GB) == 235 * GB  # 70 + 150 + 40 - 25: no fixed percentage
    assert memory.budget(own=70 * GB, ceiling=200 * GB) == 200 * GB  # never above the GPU working set
    monkeypatch.setattr(memory, "free_and_file_cache", lambda: (5 * GB, 2 * GB))
    assert memory.budget(own=0, ceiling=240 * GB) == memory.MINIMUM  # a busy Mac: the job fails cleanly instead
    monkeypatch.setattr(memory.psutil, "virtual_memory", lambda: types.SimpleNamespace(total=256 * GB, available=97 * GB))
    assert memory.budget(own=0, ceiling=240 * GB) == 97 * GB - memory.RESERVE  # the room the memory wait saw, not vm_stat's lower count
    assert memory.free_and_file_cache.__module__  # real vm_stat parsing is exercised below
    monkeypatch.undo()
    free, cache = memory.free_and_file_cache()
    assert free > 0 and cache >= 0


def test_get_job_waits_and_returns_absolute_files():
    job = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "z"}}).json()
    done = client.get(f"/api/jobs/{job['id']}?wait=5").json()
    assert done["state"] == "done" and Path(done["files"][0]).read_bytes() == b"png"
    assert client.get("/api/jobs/nope").status_code == 404


def test_other_websites_cannot_call_the_api():
    body = {"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "x"}}
    assert client.post("/api/jobs", json=body, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/jobs", json=body, headers={"Origin": "http://testserver"}).status_code == 200  # the app itself
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):  # the live connection streams every prompt: never to another site's page
        with client.websocket_connect("/api/events", headers={"Origin": "https://evil.example"}) as ws:
            ws.receive_json()
    with client.websocket_connect("/api/events", headers={"Origin": "http://testserver"}) as ws:
        assert ws.receive_json()["type"]


def test_mcp_tool_generates_through_the_running_server():
    import asyncio
    import threading

    import uvicorn
    from mcp import Client

    from atelier import mcp_server

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    runner = threading.Thread(target=server.run, daemon=True)
    runner.start()
    while not server.started:
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    (config.APP_DIR / "server.json").write_text(f'{{"url": "http://127.0.0.1:{port}"}}')
    face = config.UPLOADS.parent / "start.png"
    _picture(face, 600, 800)

    async def go():
        async with Client(mcp_server.mcp) as c:
            return await c.call_tool("generate_image", {"prompt": "a lighthouse", "image_path": str(face)})

    try:
        result = __import__("json").loads(asyncio.run(go()).content[0].text)
        assert Path(result["files"][0]).read_bytes() == b"png" and result["job_id"]
        job = client.get(f"/api/jobs/{result['job_id']}").json()
        assert (job["params"]["width"], job["params"]["height"]) == (880, 1184)  # no size given: the 3:4 start image's shape
    finally:
        server.should_exit = True
        runner.join(5)  # its shutdown stops unfinished jobs of the shared queue: let it happen before the next test


def test_save_copies_one_or_all_outputs_without_overwriting(monkeypatch, tmp_path):
    from atelier import server

    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "s"}}).json()["id"])
    real = server.queue.jobs[job["id"]]
    second = config.OUTPUTS / (real.outputs[0].replace(".png", "-1.png"))
    second.write_bytes(b"png2")
    real.outputs.append(str(second.relative_to(config.OUTPUTS)))

    assert client.post(f"/api/jobs/{job['id']}/save").status_code == 501  # no window: no dialog
    monkeypatch.setattr(server, "save_dialog", lambda name: str(tmp_path / "one.png") if name else str(tmp_path))
    saved = client.post(f"/api/jobs/{job['id']}/save?index=1").json()["saved"]
    assert saved == [str(tmp_path / "one.png")] and (tmp_path / "one.png").read_bytes() == b"png2"
    (tmp_path / f"{config.BRAND['short_name']}-{Path(real.outputs[0]).name}").write_bytes(b"old")  # already there: never overwritten
    saved = client.post(f"/api/jobs/{job['id']}/save").json()["saved"]
    assert len(saved) == 2 and (tmp_path / f"{config.BRAND['short_name']}-{Path(real.outputs[0]).name}").read_bytes() == b"old"
    assert client.post(f"/api/jobs/{job['id']}/save?index=5").status_code == 404
    monkeypatch.setattr(server, "save_dialog", lambda name: None)  # cancelled
    assert client.post(f"/api/jobs/{job['id']}/save?index=0").json() == {"saved": []}


def test_bulk_save_copies_every_file_of_the_picked_runs_into_one_folder(monkeypatch, tmp_path):
    from atelier import server

    a = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "a", "count": 2}}).json()["id"])
    b = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "b"}}).json()["id"])
    for bad, code in (({"ids": []}, 400), ({"ids": "x"}, 400), ({"ids": [1]}, 400), ({"ids": [a["id"], "nope"]}, 404)):
        assert client.post("/api/save", json=bad).status_code == code
    assert client.post("/api/save", json={"ids": [a["id"]]}).status_code == 501  # no window: no dialog
    asked = []
    monkeypatch.setattr(server, "save_dialog", lambda name: asked.append(name) or str(tmp_path))
    saved = client.post("/api/save", json={"ids": [a["id"], b["id"], a["id"]]}).json()["saved"]
    assert asked == [None]  # one folder dialog for all of them
    assert len(saved) == 3 and all(Path(s).parent == tmp_path and Path(s).exists() for s in saved)
    monkeypatch.setattr(server, "save_dialog", lambda name: None)  # cancelled
    assert client.post("/api/save", json={"ids": [b["id"]]}).json() == {"saved": []}


def test_open_outputs_shows_the_results_folder_in_finder(monkeypatch):
    from atelier import server

    opened = []
    monkeypatch.setattr(server.subprocess, "run", lambda cmd, *a, **k: opened.append(cmd))
    assert client.post("/api/open/outputs").json() == {"ok": True}
    assert opened == [["open", str(config.OUTPUTS)]]
    assert client.post("/api/open/elsewhere").status_code == 404


def test_automatic_folders_are_named_after_the_brand(monkeypatch, tmp_path):
    monkeypatch.setattr(config.Path, "home", lambda: tmp_path)
    if not config.Path("/Volumes/AI").is_dir():
        assert config.auto_folder(config.DISPLAY_NAME) == tmp_path / "Library/Application Support" / config.DISPLAY_NAME


def test_delete_one_image_of_a_run_then_the_run():
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "d"}}).json()["id"])
    real = server_queue().jobs[job["id"]]
    first, second = config.OUTPUTS / real.outputs[0], config.OUTPUTS / real.outputs[0].replace(".png", "-1.png")
    second.write_bytes(b"png2")
    real.outputs.append(str(second.relative_to(config.OUTPUTS)))

    assert client.delete(f"/api/jobs/{job['id']}?index=7").status_code == 404
    client.delete(f"/api/jobs/{job['id']}?index=0")
    left = next(j for j in client.get("/api/jobs").json() if j["id"] == job["id"])
    assert not first.exists() and second.exists() and left["outputs"] == [real.outputs[0]]
    assert job["id"] in config.JOBS_FILE.read_text()  # history rewritten with the remaining image
    client.delete(f"/api/jobs/{job['id']}?index=0")  # the last image: the run goes
    assert not second.exists() and job["id"] not in [j["id"] for j in client.get("/api/jobs").json()]


def server_queue():
    from atelier import server

    return server.queue


def test_other_devices_get_no_absolute_paths():
    import io

    from PIL import Image

    phone = TestClient(app, client=("192.168.1.20", 50000))
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "paths"}}).json()["id"])
    buf = io.BytesIO()
    Image.new("RGB", (64, 80)).save(buf, "PNG")
    photo = client.put("/api/uploads/p.png", content=buf.getvalue()).json()["name"]
    a = client.post("/api/avatars", json={"name": "Paths", "photos": [photo]}).json()["avatar"]
    assert a["files"] and client.get(f"/api/jobs/{job['id']}").json()["files"] and "home" in client.get("/api/system").json()
    client.put("/api/settings", json={"share_on_network": True})
    try:
        seen = json.dumps([phone.get(f"/api/jobs/{job['id']}").json(), phone.get("/api/avatars").json(), phone.get(f"/api/avatars/{a['id']}").json(),
                           phone.patch(f"/api/avatars/{a['id']}", json={"name": "Paths 2"}).json(), phone.get("/api/system").json()])
    finally:
        client.put("/api/settings", json={"share_on_network": None})
    assert str(config.HOME) not in seen and '"files"' not in seen and '"home"' not in seen


def test_other_devices_only_when_shared_only_allowed_routes_and_with_the_key():
    phone = TestClient(app, client=("192.168.1.20", 50000))
    body = {"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "from the phone"}}
    try:
        assert phone.get("/api/jobs").status_code == 403  # sharing off (the default): nothing from the network
        client.put("/api/settings", json={"share_on_network": True})
        assert phone.get("/api/jobs").status_code == 200
        assert phone.get("/api/settings").status_code == 403  # never settings, updates or the Mac itself
        assert phone.get("/assets/samples/index.json").status_code != 403  # example inputs: listed for the phone too
        assert phone.get("/index.html").status_code == 403  # but not the Mac app's own UI
        from atelier.server import _lan_allowed  # httpx resolves ../ before sending: check the guard's own reading of a raw path

        assert not _lan_allowed("GET", "/brand/../js/store.js") and not _lan_allowed("GET", "/assets/samples/../../index.html")
        assert phone.post("/api/updates/apply").status_code == 403
        job = phone.post("/api/jobs", json=body).json()
        assert wait(job["id"])["state"] == "done"

        client.put("/api/settings", json={"access_key": "s3cret"})
        assert phone.get("/api/jobs").status_code == 401
        info = phone.get("/api/info").json()
        assert info == {"name": config.DISPLAY_NAME, "brand": config.BRAND, "features": config.FEATURES, "version": info["version"], "key_required": True}
        assert phone.get("/brand/brand.json", headers={"Authorization": "Bearer s3cret"}).json()["name"] == config.DISPLAY_NAME  # the phone shows the same brand
        assert phone.get("/api/jobs", headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert phone.get("/api/system?key=s3cret").status_code == 200
        assert phone.get("/api/jobs", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/api/jobs").status_code == 200  # this Mac never needs the key
        assert client.put("/api/settings", json={"access_key": "has space"}).status_code == 400
    finally:
        client.put("/api/settings", json={"share_on_network": None, "access_key": None})


def test_free_port_skips_a_taken_one():
    import socket

    from atelier import network

    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        assert network.free_port(port) == port + 1


def _states(*ids):
    jobs = {j["id"]: j["state"] for j in client.get("/api/jobs").json()}
    return [jobs[i] for i in ids]


def test_queue_runs_one_job_at_a_time_unless_allowed_and_never_two_on_one_engine():
    img = lambda: client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "q", "slow": True}}).json()["id"]
    vid = lambda: client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "q", "slow": True}}).json()["id"]
    a, b = img(), vid()
    wait(a, states=("running",))
    assert _states(a, b) == ["running", "queued"]  # default: a strict queue, even across engines
    wait(b)

    client.put("/api/settings", json={"parallel_jobs": 2})
    try:
        a, b, c = img(), vid(), img()
        wait(a, states=("running",)); wait(b, states=("running",))
        assert _states(a, b, c) == ["running", "running", "queued"]  # c waits: its engine is busy
        wait(c)
    finally:
        client.put("/api/settings", json={"parallel_jobs": None})
    assert client.put("/api/settings", json={"parallel_jobs": 4}).status_code == 400


def test_images_appear_while_running_and_survive_a_cancel():
    job = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "p", "count": 3}}).json()
    end = time.time() + 5
    while not (cur := next(j for j in client.get("/api/jobs").json() if j["id"] == job["id"]))["outputs"]:
        assert time.time() < end
        time.sleep(0.02)
    assert cur["state"] == "running" and len(cur["outputs"]) == 1  # the first image is visible before the run ends
    client.post(f"/api/jobs/{job['id']}/cancel")
    done = wait(job["id"])
    assert done["state"] == "cancelled" and 1 <= len(done["outputs"]) < 3
    assert all((config.OUTPUTS / o).exists() for o in done["outputs"])


def test_example_inputs_become_uploads():
    from atelier import server

    examples = sorted(p.name for p in server.SAMPLES.glob("*.jpg"))
    if examples:
        name = client.post(f"/api/samples/{examples[0]}").json()["name"]
        assert (config.UPLOADS / name).read_bytes() == (server.SAMPLES / examples[0]).read_bytes()
    assert client.post("/api/samples/..%2Fstyle.css").status_code in (404, 405)  # never served from outside samples/
    assert client.post("/api/samples/nope.jpg").status_code == 404


def test_monitor_survives_a_child_process_that_just_exited(monkeypatch):
    import psutil

    from atelier import monitor

    class Gone:
        def memory_info(self):
            raise psutil.ZombieProcess(12375)

    monkeypatch.setattr(monitor._proc, "children", lambda recursive=False: [Gone()])
    assert monitor.snapshot()["app_rss"] > 0


def test_step_preview_is_served_while_running_and_dropped_after():
    job = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "v", "slow": True}}).json()
    wait(job["id"], states=("running",))
    assert client.get(f"/api/jobs/{job['id']}/preview").status_code == 404  # no step finished yet
    engines.PREVIEWS[job["id"]] = b"\xff\xd8jpeg"
    r = client.get(f"/api/jobs/{job['id']}/preview")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content == b"\xff\xd8jpeg"
    wait(job["id"])
    assert job["id"] not in engines.PREVIEWS  # freed when the job ends


def test_preview_decoder_shape():
    import mlx.core as mx

    from atelier.engines.mlx_image import preview
    from PIL import Image
    import io

    img = Image.open(io.BytesIO(preview(mx.zeros((1, 48 * 80, 64)), 1280, 768)))
    assert img.size == (320, 192)  # a quarter of the final size, same shape


def test_example_prompts_merge_yours_first_and_survive_a_broken_file():
    from atelier import server

    body = client.get("/api/prompts").json()
    assert body["image"] and body["video"] and body["error"] is None
    assert all(e["label"] and e["prompt"] for e in body["image"] + body["video"])
    server.USER_PROMPTS.write_text('{"image": [{"label": "Mine", "prompt": "my cat", "params": {"width": 512}}, {"label": "no prompt"}]}')
    try:
        body = client.get("/api/prompts").json()
        assert body["image"][0] == {"label": "Mine", "prompt": "my cat", "negative_prompt": "", "params": {"width": 512}}
        assert all(e["label"] != "no prompt" for e in body["image"])  # invalid entries are skipped
        server.USER_PROMPTS.write_text("{not json")
        body = client.get("/api/prompts").json()
        assert body["error"] and body["image"]  # built-in examples still there
    finally:
        server.USER_PROMPTS.unlink()


def test_style_chips_have_suffixes():
    styles = client.get("/api/prompts").json()["styles"]
    assert [s["label"] for s in styles] == ["Cinematic", "Studio", "Film", "Illustration"]
    assert all(s["suffix"].startswith(", ") and len(s["suffix"]) > 20 for s in styles)  # appended to the prompt as is


def test_video_chips_match_the_helpers_hints():
    from atelier import prompt_helper
    chips = client.get("/api/prompts").json()["video_chips"]
    assert set(chips) == {"camera", "motion"}  # Sound stays a helper-only hint
    for key, row in chips.items():
        assert [c["value"] for c in row] == list(prompt_helper.HINTS[key])  # the same values /api/prompts/enhance accepts
        assert all(c["suffix"] == ", " + prompt_helper.HINTS[key][c["value"]] and c["label"][0].isupper() for c in row)
    assert {"value": "slow push-in", "label": "Slow push-in", "suffix": ", a slow push-in towards the subject"} in chips["camera"]


def test_presets_save_replace_delete_and_keep_your_file():
    from atelier import server

    server.USER_PROMPTS.write_text('{"image": [{"label": "Mine", "prompt": "my cat"}]}')
    try:
        body = {"kind": "image", "label": "Poster", "prompt": "a poster", "params": {"width": 880, "height": 1184, "style": "Film"}}
        assert client.post("/api/prompts/presets", json=body).status_code == 200
        assert client.post("/api/prompts/presets", json=body | {"prompt": "a better poster"}).status_code == 200  # same label: replaced
        got = client.get("/api/prompts").json()
        assert [(p["label"], p["prompt"]) for p in got["presets"]["image"]] == [("Poster", "a better poster")]
        assert got["presets"]["video"] == [] and got["image"][0]["label"] == "Mine"  # your examples stay
        for bad in ({"kind": "faceswap"}, {"label": ""}, {"prompt": " "}, {"params": {"_refs": 1}}, {"params": {"x": [1]}}):
            assert client.post("/api/prompts/presets", json=body | bad).status_code == 400
        assert client.delete("/api/prompts/presets", params={"kind": "image", "label": "Poster"}).status_code == 200
        assert client.delete("/api/prompts/presets", params={"kind": "image", "label": "Poster"}).status_code == 404
        server.USER_PROMPTS.write_text("{broken")
        assert client.post("/api/prompts/presets", json=body).status_code == 409  # never overwrites a file with a typo
        assert server.USER_PROMPTS.read_text() == "{broken"
    finally:
        server.USER_PROMPTS.unlink()


def test_an_engine_always_runs_on_the_same_thread():
    import threading

    seen = []
    real = FakeEngine.run

    def spy(self, job, model, progress):
        seen.append(threading.get_ident())
        return real(self, job, model, progress)

    FakeEngine.run = spy
    try:
        ids = [client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": f"t{i}"}}).json()["id"] for i in range(4)]
        for i in ids:
            wait(i)
    finally:
        FakeEngine.run = real
    assert len(seen) == 4 and len(set(seen)) == 1  # MLX streams belong to one thread: never hop


def test_a_result_becomes_an_input_for_another_job():
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "u"}}).json()["id"])
    name = client.post(f"/api/jobs/{job['id']}/use?index=0").json()["name"]
    assert (config.UPLOADS / name).read_bytes() == (config.OUTPUTS / job["outputs"][0]).read_bytes()
    assert name.endswith(".png") and name != Path(job["outputs"][0]).name  # a fresh upload, not the output itself
    assert client.post(f"/api/jobs/{job['id']}/use?index=3").status_code == 404
    video = client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "make it move", "image": name}})
    assert video.status_code == 200  # accepted as a start image
    wait(video.json()["id"])


def test_a_video_from_a_start_image_needs_no_prompt():
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "u"}}).json()["id"])
    name = client.post(f"/api/jobs/{job['id']}/use?index=0").json()["name"]
    for prompt in ("", "  ", None):
        r = client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"image": name} | ({"prompt": prompt} if prompt is not None else {})})
        assert r.status_code == 200, r.text
        wait(r.json()["id"])
    r = client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": ""}})
    assert r.status_code == 400 and "start image" in r.json()["detail"]  # without a picture a prompt is still needed
    assert client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "", "image": name}}).status_code == 400


def test_the_prompt_ltx_gets_without_one():
    assert engines.video_prompt("") == engines.video_prompt(None) == engines.video_prompt("  ") == engines.STILL_MOTION
    assert engines.video_prompt(", a static camera, no camera move, subtle, minimal movement") == "a static camera, no camera move, subtle, minimal movement"
    assert engines.video_prompt("a cat yawns, a slow pan across the scene") == "a cat yawns, a slow pan across the scene"


def test_a_video_result_becomes_an_upload_too():
    # Pick from Gallery: Face Swap's target may be one of your videos; /use copies it as it is, never a path from the client
    job = wait(client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "a", "fake_mp4": True}}).json()["id"])
    name = client.post(f"/api/jobs/{job['id']}/use?index=0").json()["name"]
    assert name.endswith(".mp4") and (config.UPLOADS / name).read_bytes() == (config.OUTPUTS / job["outputs"][0]).read_bytes()
    assert client.post("/api/jobs/nope/use").status_code == 404
    assert client.post(f"/api/jobs/{job['id']}/use?index=-1").status_code == 404


def test_upscale_a_result():
    src = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "small"}}).json()["id"])
    name = client.post(f"/api/jobs/{src['id']}/use").json()["name"]
    bad = {"kind": "upscale", "model": "seedvr2-7b", "params": {"image": name, "scale": 3}}
    assert client.post("/api/jobs", json=bad).status_code == 400  # only x2 or x4
    assert client.post("/api/jobs", json={"kind": "upscale", "model": "seedvr2-7b", "params": {}}).status_code == 400
    assert client.post("/api/jobs", json={"kind": "image", "model": "seedvr2-7b", "params": {"prompt": "x"}}).status_code == 400  # not an image model
    up = client.post("/api/jobs", json={"kind": "upscale", "model": "seedvr2-7b", "params": {"image": name, "scale": 2, "prompt": "small"}}).json()
    assert wait(up["id"])["state"] == "done"


def test_remove_background_of_a_result():
    src = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "a vase"}}).json()["id"])
    name = client.post(f"/api/jobs/{src['id']}/use").json()["name"]
    assert client.post("/api/jobs", json={"kind": "remove_background", "model": "birefnet", "params": {}}).status_code == 400  # needs an image
    assert client.post("/api/jobs", json={"kind": "remove_background", "model": "birefnet", "params": {"image": "nope.png"}}).status_code == 400
    assert client.post("/api/jobs", json={"kind": "remove_background", "model": "seedvr2-7b", "params": {"image": name}}).status_code == 400  # not its model
    job = client.post("/api/jobs", json={"kind": "remove_background", "model": "birefnet", "params": {"image": name, "prompt": "a vase"}}).json()
    done = wait(job["id"])
    assert done["state"] == "done" and done["outputs"][0].endswith(".png")


def test_upscale_factor_keeps_the_output_within_4096():
    from atelier.engines.mlx_upscale import factor

    assert factor(1024, 1024, 2) == 2 and factor(1024, 1024, 4) == 4
    assert factor(1360, 768, 4) == 4096 / 1360  # lowered so the long side is 4096
    assert factor(4096, 2304, 2) == 1.0  # already at the long-side cap
    GB = 2**30
    assert factor(1024, 1024, 4, free_bytes=200 * GB) == 4  # plenty of memory: as asked
    f = factor(1360, 768, 2, free_bytes=10 * GB)  # 10 GB fits ~2 MP: lowered to fit
    assert 1.3 < f < 1.4 and (1360 * f) * (768 * f) <= 10 / 5.0 * 1e6


def test_a_restart_or_quit_never_loses_or_strands_a_job():
    from atelier import server
    from atelier.jobs import Queue

    submit = lambda: client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "x", "slow": True}}).json()  # noqa: E731
    running, waiting = submit(), submit()
    wait(running["id"], ("running",))
    on_disk = config.JOBS_FILE.read_text()
    assert running["id"] in on_disk and waiting["id"] in on_disk  # queued jobs are written at once

    after_restart = Queue()  # a new run reads what this one left behind
    for job_id in (running["id"], waiting["id"]):
        job = after_restart.jobs[job_id]
        assert job.state == "error" and job.error == f"Stopped: {config.DISPLAY_NAME} restarted" and job.params["prompt"] == "x"

    server.queue.stop_unfinished("Stopped: quit")  # what quitting does to the live queue
    for job_id in (running["id"], waiting["id"]):
        job = client.get(f"/api/jobs/{job_id}").json()
        assert job["state"] == "error" and job["error"] == "Stopped: quit"
    time.sleep(0.5)  # the engine notices at its next step and must keep the reason, not turn it into "cancelled"
    assert client.get(f"/api/jobs/{running['id']}").json()["error"] == "Stopped: quit"

    run = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "x", "count": 3}}).json()
    for _ in range(100):  # until its first image is saved
        if client.get(f"/api/jobs/{run['id']}").json()["outputs"]:
            break
        time.sleep(0.02)
    server.queue.stop_unfinished("Stopped: quit")
    time.sleep(0.5)
    job = client.get(f"/api/jobs/{run['id']}").json()  # its saved images show in the galleries, which list done and cancelled runs
    assert job["state"] == "cancelled" and job["outputs"] and job["error"] == "Stopped: quit"


def test_live_connection_starts_with_every_job():
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "ws"}}).json()["id"])
    with client.websocket_connect("/api/events") as ws:
        assert ws.receive_json()["type"] == "history"
        first = ws.receive_json()
    assert first["type"] == "jobs" and {"id": job["id"], "state": "done"}.items() <= next(j for j in first["items"] if j["id"] == job["id"]).items()


def test_out_of_memory_next_to_an_idle_model_frees_it_and_retries(monkeypatch):
    class Hungry(FakeEngine):  # like LTX: fails while another engine's weights are still loaded
        def run(self, job, model, progress):
            if any(n != "ltx_video" for n in engines._loaded):
                raise RuntimeError("MPS backend out of memory (MPS allocated: 47 GiB, other allocations: 46 GiB)")
            return super().run(job, model, progress)

    hungry = types.ModuleType("hungry_engine")
    hungry.Engine = Hungry
    monkeypatch.setitem(sys.modules, "hungry_engine", hungry)
    monkeypatch.setitem(engines.ENGINES, "ltx_video", "hungry_engine")
    engines._loaded.pop("ltx_video", None)
    config.save_settings({"keep_models_loaded": True})
    try:
        wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "kept"}}).json()["id"])
        assert "mlx_image" in engines._loaded
        video = wait(client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "v"}}).json()["id"])
        assert video["state"] == "done" and "mlx_image" not in engines._loaded
    finally:
        config.save_settings({"keep_models_loaded": None})
        engines._loaded.pop("ltx_video", None)


def test_system_serves_the_samplers_last_snapshot(monkeypatch):
    from atelier import monitor, server

    monkeypatch.setattr(server, "history", __import__("collections").deque(maxlen=180))
    calls = []
    monkeypatch.setattr(monitor, "snapshot", lambda: calls.append(1) or {"cpu_percent": 1})
    assert client.get("/api/system").json() == {"cpu_percent": 1} and calls  # nothing sampled yet: measured now
    server.history.append({"type": "system", "cpu_percent": 7, "at": time.time()})
    calls.clear()
    assert client.get("/api/system").json() == {"cpu_percent": 7} and not calls  # fresh sample: no second ioreg
    server.history.append({"type": "system", "cpu_percent": 9, "at": time.time() - 5})
    assert client.get("/api/system").json() == {"cpu_percent": 1}  # stale (sampler stuck): measured now


def test_edit_a_photo_validates_the_upload_and_reaches_the_image_engine():
    photo = client.put("/api/uploads/me.jpg", content=b"jpeg").json()["name"]
    job = {"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "change the jacket to red"}}
    assert client.post("/api/jobs", json=job | {"params": job["params"] | {"edit_image": "missing.jpg"}}).status_code == 400
    assert client.post("/api/jobs", json=job | {"params": job["params"] | {"edit_image": "../settings.json"}}).status_code == 400
    assert client.post("/api/jobs", json=job | {"params": job["params"] | {"edit_image": photo, "image": photo}}).status_code == 400  # one or the other
    assert client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "x", "edit_image": photo}}).status_code == 400
    assert client.post("/api/jobs", json=job | {"params": {"prompt": " ", "edit_image": photo}}).status_code == 400  # the instruction is required
    seen = []
    orig = FakeEngine.run
    FakeEngine.run = lambda self, j, m, p: (seen.append((m.engine, j.params.get("edit_image"))), orig(self, j, m, p))[1]
    try:
        done = wait(client.post("/api/jobs", json=job | {"params": job["params"] | {"edit_image": photo}}).json()["id"])
    finally:
        FakeEngine.run = orig
    assert done["state"] == "done" and done["params"]["edit_image"] == photo  # the Gallery's "Edited" badge reads it
    assert seen == [("mlx_image", photo)]
    # "Edit in Image" on that result: /use copies it into uploads, and an edited result can be edited again
    again = client.post(f"/api/jobs/{done['id']}/use").json()["name"]
    chained = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "now at night", "edit_image": again}}).json()["id"])
    assert chained["state"] == "done" and chained["params"]["edit_image"] == again != photo


def test_edit_runs_the_edit_pipeline_on_the_photo(monkeypatch):
    """The real engine module with mflux's two pipelines replaced: an edit loads QwenImage21Edit with the photo,
    sizes the output from the photo's shape, and swaps out a loaded text-to-image copy instead of keeping both."""
    pytest.importorskip("mflux")
    from PIL import Image

    from atelier.engines import mlx_image

    calls = []

    class Fake:
        def __init__(self, **kw):
            self.callbacks = types.SimpleNamespace(register=lambda cb: None, in_loop=types.SimpleNamespace(remove=lambda cb: None))

        def generate_image(self, **kw):
            calls.append((type(self).__name__, kw))
            return types.SimpleNamespace(image=Image.new("RGBA", (kw["width"] or 64, kw["height"] or 64)))

    monkeypatch.setattr(mlx_image, "QwenImage21", type("QwenImage21", (Fake,), {}))
    monkeypatch.setattr(mlx_image, "QwenImage21Edit", type("QwenImage21Edit", (Fake,), {}))
    monkeypatch.setattr(mlx_image, "_snapshot", lambda repo: None)
    photo = config.UPLOADS / "portrait-test.jpg"
    Image.new("RGB", (3000, 4000)).save(photo)  # a 12 MP phone photo, portrait
    engine, model = mlx_image.Engine(), models.BY_ID["qwen-image-2.1"]
    job = types.SimpleNamespace(id="edittest", params={"prompt": "a", "steps": 2}, outputs=[])
    engine.run(job, model, lambda *a: None)
    job = types.SimpleNamespace(id="edittest2", params={"prompt": "red coat", "edit_image": photo.name, "steps": 2, "guidance": 2}, outputs=[])
    out = engine.run(job, model, lambda *a: None)
    name, kw = calls[-1]
    assert name == "QwenImage21Edit" and kw["image_paths"] == [str(photo)] and kw["negative_prompt"] == ""
    assert (kw["width"], kw["height"]) == (job.params["width"], job.params["height"]) and kw["width"] < kw["height"]
    assert kw["width"] % 32 == 0 and kw["height"] % 32 == 0 and kw["width"] * kw["height"] <= 1.1 * 1024**2
    assert len(engine._models) == 1 and Image.open(out[0]).mode == "RGB"



def test_image_jobs_hold_mlx_cache_to_cache_gb(monkeypatch):
    pytest.importorskip("mflux")
    from PIL import Image

    from atelier.engines import mlx_image

    limits = []
    monkeypatch.setattr(mlx_image.mx, "set_cache_limit", lambda b: limits.append(b) or 7)

    class Fake:
        def __init__(self, **kw):
            self.callbacks = types.SimpleNamespace(register=lambda cb: None, in_loop=types.SimpleNamespace(remove=lambda cb: None))

        def generate_image(self, **kw):
            assert limits == [mlx_image.CACHE_GB * GB]  # held while the model works
            return types.SimpleNamespace(image=Image.new("RGB", (64, 64)))

    monkeypatch.setattr(mlx_image, "QwenImage21", Fake)
    monkeypatch.setattr(mlx_image, "_snapshot", lambda repo: None)
    job = types.SimpleNamespace(id="cachetest", params={"prompt": "a lighthouse", "steps": 2}, outputs=[])
    mlx_image.Engine().run(job, models.BY_ID["qwen-image-2.1-turbo"], lambda *a: None)
    assert limits == [mlx_image.CACHE_GB * GB, 7]  # the previous limit comes back after the job

def test_deleting_a_queued_job_never_stalls_the_queue():
    slow = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "a", "slow": True}}).json()
    queued = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "b"}}).json()
    assert client.delete(f"/api/jobs/{queued['id']}").status_code in (200, 204)
    client.post(f"/api/jobs/{slow['id']}/cancel")
    after = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "c"}}).json()["id"])
    assert after["state"] == "done"


def test_history_survives_a_cut_line_and_keeps_another_copys_jobs():
    import json

    from atelier.jobs import Queue

    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "kept"}}).json()["id"])
    with open(config.JOBS_FILE, "a") as f:
        f.write('{"kind": "image", "id": "cut')  # a crash mid-write
    q = Queue.__new__(Queue)
    q.jobs, q._listeners, q._cv, q._pending, q._deleted, q._mine = {}, [], __import__("threading").Condition(), [], set(), set()
    q._load_history()
    other = dict(json.loads(config.JOBS_FILE.read_text().splitlines()[0]), id="othercopy001")
    with open(config.JOBS_FILE, "a") as f:
        f.write(json.dumps(other) + "\n")  # lands on its own line after the cut one
    q.jobs.pop(job["id"])
    q._deleted.add(job["id"])
    q._rewrite_history()
    ids = [json.loads(line)["id"] for line in config.JOBS_FILE.read_text().splitlines()]
    assert "othercopy001" in ids and job["id"] not in ids


def _picture(path, width, height, orientation=None):
    from PIL import Image

    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    Image.new("RGB", (width, height)).save(path, exif=exif)
    return path


def test_original_shape_follows_the_picture_on_the_engines_grid():
    from atelier.engines import GRID, fit

    video, image = 1280 * 704, 1024 * 1024
    assert fit(3 / 4, video, "ltx_video") == (832, 1088)  # portrait stays portrait, about the same pixel count
    assert fit(4 / 3, video, "ltx_video") == (1088, 832)
    assert fit(16 / 9, video, "ltx_video") == (1280, 704)  # the 16:9 preset itself
    assert fit(1, video, "ltx_video") == (960, 960)
    assert fit(3 / 4, image, "mlx_image") == (880, 1184)
    for aspect in (0.1, 9 / 21, 0.6123, 1, 1.333, 2.35, 10):
        for engine, pixels in (("ltx_video", video), ("mlx_image", image)):
            step, lo, hi = GRID[engine]
            w, h = fit(aspect, pixels, engine)
            assert w % step == 0 and h % step == 0 and lo <= min(w, h) and max(w, h) <= hi
            assert (w >= h) == (aspect >= 1)  # never turns a portrait into a landscape
            stretch = max(aspect, 1 / aspect)
            if (pixels * stretch) ** 0.5 <= hi and (pixels / stretch) ** 0.5 >= lo:  # within the limits: shape and size hold
                assert abs(w / h - aspect) / aspect < 0.1 and abs(w * h - pixels) / pixels < 0.1
    assert fit(10, video, "ltx_video") == (1920, 256)  # a panorama: capped at the longest side, the short side at the floor


def test_original_shape_sizes_the_job_from_the_start_image():
    put = lambda name, *size: client.put(f"/api/uploads/{name}", content=_picture(config.UPLOADS.parent / name, *size).read_bytes()).json()["name"]
    portrait, phone = put("p.png", 600, 800), put("phone.jpg", 800, 600, 6)  # 6: stored sideways, shown upright
    video = {"kind": "video", "model": "ltx-2.5", "params": {"prompt": "waves", "width": 1280, "height": 704}}
    for start in (portrait, phone):
        job = client.post("/api/jobs", json=video | {"params": video["params"] | {"image": start, "shape": "original"}}).json()
        assert (job["params"]["width"], job["params"]["height"], job["params"]["shape"]) == (832, 1088, "original")
    job = client.post("/api/jobs", json=video | {"params": video["params"] | {"image": portrait}}).json()
    assert (job["params"]["width"], job["params"]["height"]) == (1280, 704)  # no shape: the size sent is kept
    image = {"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "x", "image": portrait, "shape": "original"}}
    assert (lambda p: (p["width"], p["height"]))(client.post("/api/jobs", json=image).json()["params"]) == (880, 1184)
    junk = client.put("/api/uploads/junk.png", content=b"not a picture").json()["name"]
    assert client.post("/api/jobs", json=video | {"params": {"prompt": "x", "shape": "original"}}).status_code == 400  # no image
    assert client.post("/api/jobs", json=video | {"params": {"prompt": "x", "image": junk, "shape": "original"}}).status_code == 400
    assert client.post("/api/jobs", json=video | {"params": {"prompt": "x", "image": portrait, "shape": "square"}}).status_code == 400


GB = 2**30


@pytest.fixture
def mac(monkeypatch):
    """A 256 GB Mac whose free memory the test sets (mac.available), one other copy of the app using 75 GB."""
    state = types.SimpleNamespace(available=200 * GB, swap=0)
    monkeypatch.setattr(memory.psutil, "virtual_memory", lambda: types.SimpleNamespace(total=256 * GB, available=state.available))
    monkeypatch.setattr(memory.psutil, "swap_memory", lambda: types.SimpleNamespace(used=state.swap))
    monkeypatch.setattr(memory, "RESERVE", 25 * GB)
    monkeypatch.setattr(config, "other_copies", lambda: [types.SimpleNamespace(pid=1)])
    monkeypatch.setattr(memory, "_footprint", lambda p: 75 * GB)
    monkeypatch.setattr(memory, "need", lambda model, megapixels=0, seconds=0, later=False, least_mp=0: 40 * GB)
    import atelier.jobs as jobs_mod
    monkeypatch.setattr(jobs_mod, "MEMORY_POLL", 0.25)
    engines.unload_all()  # the guard checks only before a model loads
    yield state
    engines.unload_all()


def submit_image():
    return client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "m"}}).json()["id"]


def test_a_model_that_fits_loads_at_once(mac):
    assert wait(submit_image())["state"] == "done"


def test_a_model_that_does_not_fit_waits_then_loads_when_memory_frees(mac):
    mac.available, mac.swap = 47 * GB, 24 * GB  # 22 GB above the reserve
    job_id = submit_image()
    job = wait(job_id, states=("running",))
    time.sleep(0.5)
    job = next(j for j in client.get("/api/jobs").json() if j["id"] == job_id)
    assert job["state"] == "running" and job["progress"] == 0
    assert job["stage"] == f"Waiting for memory · 40 GB needed, 22 GB free (another copy of {config.DISPLAY_NAME} is using 75 GB) · swap 24 GB in use"
    mac.available = 70 * GB
    assert wait(job_id)["state"] == "done"


def test_waiting_frees_this_copys_idle_models_first(mac):
    unloaded = []
    engines._loaded["ltx_video"] = types.SimpleNamespace(unload=lambda: (unloaded.append(1), setattr(mac, "available", 70 * GB)))
    mac.available = 47 * GB
    config.save_settings({"keep_models_loaded": True})
    try:
        assert wait(submit_image())["state"] == "done" and unloaded and "ltx_video" not in engines._loaded
    finally:
        config.save_settings({"keep_models_loaded": None})


def test_cancel_while_waiting_for_memory(mac):
    mac.available = 30 * GB
    job_id = submit_image()
    wait(job_id, states=("running",))
    client.post(f"/api/jobs/{job_id}/cancel")
    assert wait(job_id)["state"] == "cancelled"


def test_waiting_for_memory_gives_up_with_a_clear_message(mac, monkeypatch):
    import atelier.jobs as jobs_mod
    monkeypatch.setattr(jobs_mod, "MEMORY_WAIT", 1)
    mac.available = 30 * GB
    job = wait(submit_image())
    assert job["state"] == "error" and "Not enough memory to load Qwen-Image 2.1 after waiting" in job["error"]
    assert "40 GB needed, 5 GB free" in job["error"]


def test_memory_need_is_the_measured_peak_but_never_more_than_a_quiet_mac_has(monkeypatch):
    monkeypatch.setattr(memory, "RESERVE", 16 * GB)
    for total, gb in ((256, 72), (64, 7), (32, 0)):  # 64 GB: the MLX low-memory plan's 7 GB
        monkeypatch.setattr(memory.psutil, "virtual_memory", lambda t=total: types.SimpleNamespace(total=t * GB))
        assert real_need(models.BY_ID["ltx-2.5"]) == gb * GB


def test_upscale_memory_need_grows_with_the_output_size(monkeypatch):
    from PIL import Image

    from atelier.engines import output_megapixels

    monkeypatch.setattr(memory, "RESERVE", 16 * GB)
    monkeypatch.setattr(memory.psutil, "virtual_memory", lambda: types.SimpleNamespace(total=256 * GB))
    seedvr2 = models.BY_ID["seedvr2-7b"]
    assert real_need(seedvr2) == real_need(seedvr2, 0.5) == 46 * GB  # the floor: up to 1 MP out
    assert real_need(seedvr2, 2720 * 1536 / 1e6) == 97 * GB  # 46 + 16 x 3.18, rounded up
    assert real_need(seedvr2, 9.5) == 112 * GB  # 4096-wide x4: capped at half the Mac minus the reserve
    assert real_need(models.BY_ID["ltx-2.5"], 9.5) == 72 * GB  # other models do not grow
    Image.new("RGB", (1360, 768)).save(config.UPLOADS / "mp.png")
    job = lambda kind, scale: types.SimpleNamespace(kind=kind, params={"image": "mp.png", "scale": scale})  # noqa: E731
    assert output_megapixels(job("upscale", 2)) == 2720 * 1536 / 1e6
    assert round(output_megapixels(job("upscale", 4)), 2) == 9.47  # long side held to 4096
    assert output_megapixels(job("video", 2)) == 0
    image = lambda **p: types.SimpleNamespace(kind="image", params=p)  # noqa: E731
    assert output_megapixels(image(prompt="a", width=2048, height=2048)) == 2048 * 2048 / 1e6
    assert output_megapixels(image(prompt="a")) == 1024 * 1024 / 1e6  # the default size
    assert output_megapixels(image(edit_image="mp.png")) == output_megapixels(image(extend={"shape": "16:9"})) == 0  # ~1 MP
    qwen = models.BY_ID["qwen-image-2.1-turbo"]
    assert real_need(qwen, 1360 * 768 / 1e6) == 49 * GB  # 2026-12-05 peaks up to 46.6 GB at ~1 MP
    assert real_need(qwen, 2048 * 2048 / 1e6) == 90 * GB  # 87.3 GB measured at 2048²


def test_deleting_a_running_job_removes_it_for_good():
    from atelier.server import queue

    events = []
    queue.listen(events.append)
    job = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "x", "count": 3}}).json()
    end = time.time() + 5
    while time.time() < end and not queue.jobs[job["id"]].outputs:
        time.sleep(0.02)
    client.delete(f"/api/jobs/{job['id']}")
    time.sleep(0.8)  # the worker sees the cancel at its next step and may save one more image first
    queue.unlisten(events.append)
    assert events[-1] == {"id": job["id"], "state": "deleted"}  # windows and phones drop it; nothing brings it back
    assert job["id"] not in queue.jobs and job["id"] not in config.JOBS_FILE.read_text()
    assert not list(config.OUTPUTS.rglob(job["id"] + "*"))
    with client.websocket_connect("/api/events") as ws:
        ws.receive_json(), ws.receive_json()
        other = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "y"}}).json()
        wait(other["id"])
        client.delete(f"/api/jobs/{other['id']}")
        while (msg := ws.receive_json())["type"] != "deleted":
            pass
        assert msg == {"type": "deleted", "id": other["id"]}


def test_deleting_one_image_of_a_running_run_keeps_it_deleted():
    from atelier.server import queue

    job = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "x", "count": 3}}).json()
    end = time.time() + 5
    while time.time() < end and not queue.jobs[job["id"]].outputs:
        time.sleep(0.02)
    first = queue.jobs[job["id"]].outputs[0]
    assert client.delete(f"/api/jobs/{job['id']}?index=0").status_code == 200
    done = wait(job["id"])
    assert first not in done["outputs"] and len(done["outputs"]) == 2
    assert all((config.OUTPUTS / rel).exists() for rel in done["outputs"])


def test_heic_upload_becomes_a_png_every_engine_reads(tmp_path):
    import subprocess

    from PIL import Image

    Image.new("RGB", (300, 200), "red").save(tmp_path / "p.png")
    subprocess.run(["sips", "-s", "format", "heic", str(tmp_path / "p.png"), "--out", str(tmp_path / "p.heic")], check=True, capture_output=True)
    name = client.put("/api/uploads/IMG_1.HEIC", content=(tmp_path / "p.heic").read_bytes()).json()["name"]
    assert name.endswith(".png") and Image.open(config.UPLOADS / name).size == (300, 200)
    assert not list(config.UPLOADS.glob("*.heic"))
    job = client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "x", "image": name, "shape": "original"}})
    assert job.status_code == 200 and job.json()["params"]["width"] > job.json()["params"]["height"]
    assert client.put("/api/uploads/broken.heic", content=b"not a photo").status_code == 400


def test_a_stalled_download_resumes_over_plain_http(monkeypatch):
    import httpx

    from huggingface_hub import constants

    assert constants.HF_HUB_DISABLE_XET  # Xet hung with no error; HTTP times out after 10 s without bytes
    model = models.BY_ID["qwen-image-2.1-turbo"]
    blobs = config.HF_CACHE / f"models--{model.repo.replace('/', '--')}" / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    calls, stages = [], []
    monkeypatch.setattr(models, "plan_files", lambda repo, ignore: ([("a.safetensors", 300), ("b.safetensors", 100)], "abc"))
    monkeypatch.setattr(models, "RETRY_WAIT", 0)

    def download(repo, name, revision=None, **kw):
        calls.append(name)
        if calls.count(name) == 1 and name == "a.safetensors":  # the first try writes part of the file, then stalls
            (blobs / "x.incomplete").write_bytes(b"0" * 120)
            time.sleep(1.3)  # the watcher reports the partial bytes meanwhile
            stages.append(models.status(model)["status"])
            raise httpx.ReadTimeout("The read operation timed out")
        (blobs / "x.incomplete").unlink(missing_ok=True)

    monkeypatch.setattr(models, "hf_hub_download", download)
    models._download(model)
    assert calls == ["a.safetensors", "a.safetensors", "b.safetensors"]
    assert stages[0]["done"] == 120  # live bytes inside the file, not a frozen bar
    assert models.status(model)["status"]["state"] == "installed"
    models._marker(model).unlink()
    models._progress.pop(model.id)


def test_malformed_job_requests_get_a_400_not_a_500():
    assert client.post("/api/jobs", content=b"{bad", headers={"content-type": "application/json"}).status_code == 400
    for body in ([1], {"kind": "image", "model": "qwen-image-2.1", "params": "x"},
                 {"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": ["a"]}},
                 {"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "a", "image": "x" * 100000}},
                 {"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "a", "image": "a\u0000b"}},
                 *({"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "a", **bad}} for bad in (
                     {"steps": "abc"}, {"seed": [1]}, {"count": "lots"}, {"width": -5}, {"height": 10000000}, {"steps": 1000000000},
                     {"steps": 2.5}, {"guidance": True}))):
        assert client.post("/api/jobs", json=body).status_code == 400
    assert client.post("/api/avatars/detect", json={"photos": ["x" * 3000 + ".png"]}).status_code == 400
    r = client.post("/api/avatars", json={"name": "T", "photos": ["a\u0000b.png"]})
    assert r.status_code == 400 and "null" not in r.json()["detail"]


def test_quitting_the_server_ends_the_bonjour_announcement(monkeypatch):
    from atelier import network

    stopped = []
    monkeypatch.setattr(network, "stop", lambda: stopped.append(True))
    with TestClient(app):  # startup, then shutdown as on SIGTERM (uvicorn then re-raises it and atexit never runs)
        pass
    assert stopped


def test_unloading_an_mlx_engine_gives_its_memory_back(monkeypatch):
    import mlx.core as mx

    from atelier.engines import mlx_image

    cleared = []
    monkeypatch.setattr(mx, "clear_cache", lambda: cleared.append(1))
    engine = mlx_image.Engine.__new__(mlx_image.Engine)
    engine._models = {"x": object()}
    engine.unload()
    assert engine._models == {} and cleared  # MLX's cache would otherwise keep the model's buffers


def test_cancel_finishes_a_job_left_queued_by_a_copy_that_is_gone():
    from atelier import server
    from atelier.jobs import Job

    orphan = Job(kind="image", model="qwen-image-2.1", params={"prompt": "left behind"})
    server.queue.jobs[orphan.id] = orphan  # loaded from disk as queued, never pending in this copy
    client.post(f"/api/jobs/{orphan.id}/cancel")
    assert client.get(f"/api/jobs/{orphan.id}").json()["state"] == "cancelled"


def test_extend_validation_and_routing():
    from PIL import Image

    Image.new("RGB", (400, 300), "red").save(config.UPLOADS / "landscape-ext.png")
    job = lambda params, kind="image": client.post("/api/jobs", json={"kind": kind, "model": "qwen-image-2.1" if kind == "image" else "seedvr2-7b", "params": params})
    base = {"image": "landscape-ext.png"}
    for bad in ({"shape": "2:1"}, "16:9", {"shape": "16:9", "x": 1}, {}, {"shape": "4:3"}):  # 4:3: it already is
        assert job({**base, "extend": bad}).status_code == 400, bad
    assert job({"extend": {"shape": "16:9"}}).status_code == 400  # needs the picture
    assert job({**base, "extend": {"shape": "16:9"}, "edit_image": "landscape-ext.png"}).status_code == 400
    assert job({**base, "extend": {"shape": "16:9"}, "scale": 2}, kind="upscale").status_code == 400
    ok = job({**base, "extend": {"shape": "9:16"}})  # no prompt needed: the instruction is built in
    assert ok.status_code == 200
    done = wait(ok.json()["id"])
    assert done["state"] == "done" and done["params"]["extend"] == {"shape": "9:16"}
    # R4 #84: the picture's own prompt rides along for the result's caption ("Extended to 9:16 · from “…”")
    kept = wait(job({**base, "extend": {"shape": "9:16"}, "source_prompt": "a red barn"}).json()["id"])
    assert kept["state"] == "done" and kept["params"]["source_prompt"] == "a red barn"


def test_facefusion_row_says_content_check():  # R4 #36: the app's word everywhere, never "filter"
    from atelier import models

    ff = next(m for m in models.CATALOG if m.id == "facefusion")
    assert "content check stays on" in ff.description and "filter" not in ff.description


def test_extend_runs_the_edit_pipeline_with_a_mask_and_keeps_the_original(monkeypatch):
    """The real engine with mflux's edit pipeline replaced: a padded canvas and a mask go in, the result is the full
    canvas size with the original's pixels unchanged in the middle."""
    pytest.importorskip("mflux")
    import numpy as np
    from PIL import Image

    from atelier.engines import mlx_image

    calls = []

    class Fake:
        def __init__(self, **kw):
            self.callbacks = types.SimpleNamespace(register=lambda cb: None, in_loop=types.SimpleNamespace(remove=lambda cb: None))

        def generate_image(self, **kw):
            calls.append(kw)
            return types.SimpleNamespace(image=Image.new("RGBA", (kw["width"], kw["height"]), "blue"))

    monkeypatch.setattr(mlx_image, "QwenImage21Edit", Fake)
    monkeypatch.setattr(mlx_image, "_snapshot", lambda repo: None)
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)).save(config.UPLOADS / "noise-ext.png")
    job = types.SimpleNamespace(id="extendtest", params={"image": "noise-ext.png", "extend": {"shape": "9:16"}, "prompt": "a lake", "steps": 2}, outputs=[])
    out = mlx_image.Engine().run(job, models.BY_ID["qwen-image-2.1"], lambda *a: None)
    kw = calls[-1]
    assert kw["mask_image"] is not None and kw["mask_image"].size == (kw["width"], kw["height"]) and kw["width"] < kw["height"]
    assert kw["prompt"].endswith("In the new area: a lake") and kw["image_paths"][0].size == (kw["width"], kw["height"])
    res = np.asarray(Image.open(out[0]))
    assert res.shape == (711, 400, 3) and (job.params["width"], job.params["height"]) == (400, 711)
    src, y = np.asarray(Image.open(config.UPLOADS / "noise-ext.png")), (711 - 300) // 2
    assert (res[y + 10 : y + 290] == src[10:290]).all()  # away from the seam band: the original's own pixels
    assert (res[:5] == (0, 0, 255)).all()  # the new area is what the model painted
    assert len(calls) == 3 and job.params["extend_tries"] == 3 and "kept the best of 3" in job.params["extend_note"]  # flat blue fails


def test_extend_stops_at_the_first_try_that_passes_and_cancel_works_between_tries(monkeypatch):
    pytest.importorskip("mflux")
    import numpy as np
    from PIL import Image

    from atelier.engines import mlx_image
    from atelier.jobs import Cancelled

    seeds = []

    class Fake:
        def __init__(self, **kw):
            self.callbacks = types.SimpleNamespace(register=lambda cb: None, in_loop=types.SimpleNamespace(remove=lambda cb: None))

        def generate_image(self, **kw):
            seeds.append(kw["seed"])
            if len(seeds) == 1:  # the first try leaves the borders white
                return types.SimpleNamespace(image=Image.new("RGB", (kw["width"], kw["height"]), "white"))
            rng = np.random.default_rng(len(seeds))
            return types.SimpleNamespace(image=Image.fromarray(rng.integers(60, 200, (kw["height"] // 8, kw["width"] // 8, 3), dtype=np.uint8)).resize((kw["width"], kw["height"]), Image.BICUBIC))

    monkeypatch.setattr(mlx_image, "QwenImage21Edit", Fake)
    monkeypatch.setattr(mlx_image, "_snapshot", lambda repo: None)
    Image.new("RGB", (300, 400), "gray").save(config.UPLOADS / "tries-ext.png")
    stages = []
    job = types.SimpleNamespace(id="extendtries", params={"image": "tries-ext.png", "extend": {"shape": "16:9"}, "seed": 7, "steps": 2}, outputs=[])
    mlx_image.Engine().run(job, models.BY_ID["qwen-image-2.1"], lambda f, s="": stages.append(s))
    assert seeds == [7, 8] and job.params["extend_tries"] == 2 and job.params["seed"] == 8 and "extend_note" not in job.params
    assert "Checking try 1" in stages
    guidance = []
    real = Fake.generate_image
    monkeypatch.setattr(Fake, "generate_image", lambda self, **kw: (guidance.append(kw["guidance"]), real(self, **kw))[1])
    seeds.clear()
    job = types.SimpleNamespace(id="extendturbo", params={"image": "tries-ext.png", "extend": {"shape": "16:9"}, "seed": 7, "steps": 2}, outputs=[])
    mlx_image.Engine().run(job, models.BY_ID["qwen-image-2.1-turbo"], lambda f, s="": None)
    assert guidance == [1.0, 1.0] and job.outputs  # Turbo refuses guidance 4: a retry there only changes the seed

    released, engine = [], mlx_image.Engine()
    monkeypatch.setattr(mlx_image, "release_mlx", lambda: released.append(1))
    for n in range(2):  # the second job finds the model loaded: only the end of a job empties the cache then
        released.clear()
        job = types.SimpleNamespace(id=f"extendrelease{n}", params={"image": "tries-ext.png", "extend": {"shape": "16:9"}, "seed": 8, "steps": 2}, outputs=[])
        engine.run(job, models.BY_ID["qwen-image-2.1"], lambda f, s="": None)
    assert released  # the job's working buffers leave MLX's cache: they counted in the app's footprint under the next job

    def cancel_on_second(f, s=""):
        if s.startswith("Checking try 1"):
            raise Cancelled()

    seeds.clear()
    job = types.SimpleNamespace(id="extendcancel", params={"image": "tries-ext.png", "extend": {"shape": "16:9"}, "steps": 2}, outputs=[])
    with pytest.raises(Cancelled):
        mlx_image.Engine().run(job, models.BY_ID["qwen-image-2.1"], cancel_on_second)
    assert len(seeds) == 1 and not job.outputs


def test_trash_keeps_the_hearted_outputs_and_undo_puts_the_rest_back(monkeypatch, tmp_path):
    from atelier import jobs

    trash = tmp_path / "Trash"
    trash.mkdir()
    monkeypatch.setattr(jobs, "to_trash", lambda p: Path(shutil.move(p, trash / p.name)))  # never the real Trash in tests
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "c", "count": 4}}).json()["id"])
    outs = job["outputs"]
    for bad, code in (({"indices": [9]}, 400), ({"indices": "1"}, 400), ({"indices": [True]}, 400)):
        assert client.post(f"/api/jobs/{job['id']}/trash", json=bad).status_code == code
    assert client.post("/api/jobs/nope/trash", json={"indices": [0]}).status_code == 404
    r = client.post(f"/api/jobs/{job['id']}/trash", json={"indices": [1, 3]}).json()
    assert r["job"]["outputs"] == [outs[0], outs[2]]
    assert not (config.OUTPUTS / outs[1]).exists() and (trash / Path(outs[1]).name).exists()  # moved, not deleted
    assert client.get(f"/api/jobs/{job['id']}").json()["outputs"] == [outs[0], outs[2]]
    assert client.post(f"/api/jobs/{job['id']}/untrash", json={"undo": "wrong"}).status_code == 404
    assert client.post(f"/api/jobs/{job['id']}/untrash", json={"undo": r["undo"]}).json()["outputs"] == outs  # back in order
    assert all((config.OUTPUTS / o).exists() for o in outs)
    assert client.post(f"/api/jobs/{job['id']}/untrash", json={"undo": r["undo"]}).status_code == 404  # only once


def test_move_to_trash_of_every_output_takes_the_whole_run_and_undo_brings_it_back(monkeypatch, tmp_path):
    from atelier import jobs

    trash = tmp_path / "Trash"
    trash.mkdir()
    monkeypatch.setattr(jobs, "to_trash", lambda p: Path(shutil.move(p, trash / p.name)))
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "whole"}}).json()["id"])
    out = job["outputs"][0]
    r = client.post(f"/api/jobs/{job['id']}/trash", json={"indices": [0]}).json()
    assert r["job"] is None and not (config.OUTPUTS / out).exists() and (trash / Path(out).name).exists()
    assert client.get(f"/api/jobs/{job['id']}").status_code == 404
    assert job["id"] not in config.JOBS_FILE.read_text()  # gone from the history too
    back = client.post(f"/api/jobs/{job['id']}/untrash", json={"undo": r["undo"]}).json()
    assert back["outputs"] == [out] and (config.OUTPUTS / out).exists()
    assert client.get(f"/api/jobs/{job['id']}").json()["state"] == "done" and job["id"] in config.JOBS_FILE.read_text()


def test_a_failed_job_says_why_in_plain_words():
    from atelier.jobs import friendly_error

    assert friendly_error(RuntimeError("FaceFusion is not installed yet. Install it from the Models screen.")) == \
        "FaceFusion is not installed yet. Install it from the Models screen."  # our own sentences pass as they are
    assert friendly_error(RuntimeError("MPS backend out of memory (MPS allocated: 47 GiB)")).startswith("Not enough memory for this job.")
    assert friendly_error(OSError(28, "No space left on device")).startswith("The disk is full.")
    assert "(face.png)" in friendly_error(FileNotFoundError(2, "No such file", "/x/uploads/face.png"))
    assert friendly_error(KeyError("latents")) == "Something went wrong (KeyError). The details are in Settings → About → Logs."

    class Broken(FakeEngine):
        def run(self, job, model, progress):
            raise RuntimeError("This prompt is too long for the model.")

    broken = types.ModuleType("broken_engine")
    broken.Engine = Broken
    sys.modules["broken_engine"] = broken
    engines.ENGINES["mlx_image"], before = "broken_engine", engines.ENGINES["mlx_image"]
    engines._loaded.pop("mlx_image", None)
    try:
        job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "fails"}}).json()["id"])
    finally:
        engines.ENGINES["mlx_image"] = before
        engines._loaded.pop("mlx_image", None)
    assert job["state"] == "error" and job["error"] == "This prompt is too long for the model."  # no "RuntimeError: "


def test_reorder_waiting_jobs():
    post = lambda p: client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": p, "slow": True}}).json()["id"]
    a = post("a")
    wait(a, states=("running",))
    b, c, d = post("b"), post("c"), post("d")
    assert client.get("/api/queue").json() == {"waiting": [b, c, d]}
    for bad, code in (({"waiting": "x"}, 400), ({"waiting": [1]}, 400), ({"waiting": [c, b]}, 409), ({"waiting": [b, b, c, d]}, 409), ({"waiting": [d, c, b, "zz"]}, 409)):
        assert client.put("/api/queue", json=bad).status_code == code
    assert client.put("/api/queue", json={"waiting": [d, b, c]}).json() == {"waiting": [d, b, c]}
    done = [wait(i, timeout=10) for i in (a, b, c, d)]
    started = sorted(done, key=lambda j: j["started"])
    assert [j["id"] for j in started] == [a, d, b, c]  # runs in the new order


def test_a_finished_video_gets_a_poster_frame_and_its_length():
    from PIL import Image

    job = wait(client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "a", "fake_mp4": True}}).json()["id"])
    video = config.OUTPUTS / job["outputs"][0]
    poster = video.with_name(f"{video.stem}.poster.jpg")
    assert poster.exists() and job["outputs"] == [job["outputs"][0]]  # the poster is never listed as a result
    assert abs(job["params"]["duration"] - 1) < 0.2
    assert Image.open(poster).getpixel((32, 24))[0] > 150  # the first frame (red), not a later one
    r = client.get(f"/api/jobs/{job['id']}/poster")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    client.delete(f"/api/jobs/{job['id']}")
    assert not video.exists() and not poster.exists()


def test_a_video_made_before_posters_gets_one_on_first_request():
    job = wait(client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "a", "fake_mp4": True}}).json()["id"])
    video = config.OUTPUTS / job["outputs"][0]
    video.with_name(f"{video.stem}.poster.jpg").unlink()
    from atelier.server import queue

    queue.jobs[job["id"]].params.pop("duration")
    assert client.get(f"/api/jobs/{job['id']}/poster").status_code == 200
    assert video.with_name(f"{video.stem}.poster.jpg").exists()
    assert queue.jobs[job["id"]].params["duration"] > 0
    image = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "b"}}).json()["id"])
    assert client.get(f"/api/jobs/{image['id']}/poster").status_code == 404  # pictures need none
    assert client.get(f"/api/jobs/{job['id']}/poster?index=3").status_code == 404


def test_a_frame_of_a_clip_becomes_an_upload_to_continue_from():
    from PIL import Image
    from atelier.server import _lan_allowed

    job = wait(client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "a", "fake_mp4": True}}).json()["id"])
    last = client.post(f"/api/jobs/{job['id']}/frame")
    assert last.status_code == 200, last.text
    img = Image.open(config.UPLOADS / last.json()["name"])
    assert img.format == "PNG" and img.size == (64, 48) and img.getpixel((32, 24))[2] > 150  # the last frame (blue)
    first = client.post(f"/api/jobs/{job['id']}/frame?at=0").json()["name"]
    assert Image.open(config.UPLOADS / first).getpixel((32, 24))[0] > 150  # the frame shown at 0 s (red)
    later = client.post(f"/api/jobs/{job['id']}/frame?at=0.5").json()["name"]
    assert Image.open(config.UPLOADS / later).getpixel((32, 24))[2] > 150
    for bad in ("soon", "-1", "nan", "inf"):
        assert client.post(f"/api/jobs/{job['id']}/frame?at={bad}").status_code == 400
    assert client.post(f"/api/jobs/{job['id']}/frame?index=2").status_code == 404
    image = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "b"}}).json()["id"])
    assert client.post(f"/api/jobs/{image['id']}/frame").status_code == 404  # a picture has no frames
    assert _lan_allowed("POST", f"/api/jobs/{job['id']}/frame")  # the phone may continue a clip too, as with /use


def test_favourite_a_run_and_it_survives_a_restart():
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "c"}}).json()["id"])
    assert client.post(f"/api/jobs/{job['id']}/favourite", json={"on": True}).json()["params"]["favourite"] is True
    from atelier.jobs import Queue

    fresh = Queue.__new__(Queue)
    fresh.jobs = {}
    fresh._load_history()  # what the next launch reads
    assert fresh.jobs[job["id"]].params["favourite"] is True
    assert "favourite" not in client.post(f"/api/jobs/{job['id']}/favourite", json={"on": False}).json()["params"]
    assert client.post(f"/api/jobs/{job['id']}/favourite", content=b"nope").status_code == 400
    assert client.post("/api/jobs/missing/favourite", json={"on": True}).status_code == 404


def test_malformed_avatar_and_job_bodies_get_a_400_not_a_500():
    for method, path in (("POST", "/api/avatars"), ("POST", "/api/avatars/detect"), ("PATCH", "/api/avatars/0123456789ab"),
                         ("POST", "/api/hf/login")):
        for raw in (b"{", b"", b"\xff\xfe", b"[1]"):
            assert client.request(method, path, content=raw, headers={"content-type": "application/json"}).status_code == 400, (path, raw)
    for body in ({"kind": "image", "model": ["x"], "params": {"prompt": "a"}},
                 {"kind": "faceswap", "model": "facefusion", "params": {}},
                 {"kind": "video", "model": "ltx-2.5", "params": {"prompt": "a", "avatar": "0123456789ab", "image_model": []}}):
        assert client.post("/api/jobs", json=body).status_code in (400, 404, 409)


def test_undo_after_the_run_is_deleted_is_a_404_and_a_video_takes_its_poster(monkeypatch, tmp_path):
    from atelier import jobs, posters
    from atelier.server import queue

    trash = tmp_path / "Trash"
    trash.mkdir()
    monkeypatch.setattr(jobs, "to_trash", lambda p: Path(shutil.move(p, trash / p.name)))
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "c", "count": 2}}).json()["id"])
    poster = posters.path_for(config.OUTPUTS / job["outputs"][1])
    poster.write_bytes(b"jpg")  # as a video output would have
    r = client.post(f"/api/jobs/{job['id']}/trash", json={"indices": [1]}).json()
    assert not poster.exists() and (trash / poster.name).exists()
    assert client.post(f"/api/jobs/{job['id']}/untrash", json={"undo": r["undo"]}).status_code == 200
    assert poster.exists()  # back with its video
    r = client.post(f"/api/jobs/{job['id']}/trash", json={"indices": [1]}).json()
    client.delete(f"/api/jobs/{job['id']}")
    assert client.post(f"/api/jobs/{job['id']}/untrash", json={"undo": r["undo"]}).status_code == 404
    stale = queue.jobs.get(job["id"]) or jobs.Job(kind="image", model="qwen-image-2.1", params={}, id=job["id"])
    queue.update(stale)  # a favourite or poster backfill landing after the delete
    assert job["id"] not in config.JOBS_FILE.read_text()


def test_undoing_a_partial_trash_after_a_later_one_emptied_the_run(monkeypatch, tmp_path):
    from atelier import jobs

    trash = tmp_path / "Trash"
    trash.mkdir()
    monkeypatch.setattr(jobs, "to_trash", lambda p: Path(shutil.move(p, trash / p.name)))
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "eight", "count": 4}}).json()["id"])
    t1 = client.post(f"/api/jobs/{job['id']}/trash", json={"indices": [0]}).json()["undo"]
    t2 = client.post(f"/api/jobs/{job['id']}/trash", json={"indices": [0, 1, 2]}).json()
    assert t2["job"] is None
    r = client.post(f"/api/jobs/{job['id']}/untrash", json={"undo": t1})
    assert r.status_code == 200 and r.json()["outputs"] == job["outputs"][:1]
    assert client.get(f"/api/jobs/{job['id']}").status_code == 200
    assert client.post(f"/api/jobs/{job['id']}/untrash", json={"undo": t2["undo"]}).json()["outputs"] == job["outputs"]


def test_a_job_read_as_done_already_has_its_finish_time_and_length(monkeypatch):
    from atelier import jobs

    seen = []

    def add(job):  # the poster and length step, which decodes the video
        seen.append(job.state)
        time.sleep(0.3)
        job.params["duration"] = 4.0
        return True

    monkeypatch.setattr(jobs.posters, "add", add)
    job = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "poll"}}).json()
    while (j := client.get(f"/api/jobs/{job['id']}").json())["state"] in ("queued", "running"):
        time.sleep(0.02)
    assert seen == ["running"] and j["state"] == "done" and j["finished"] and j["params"]["duration"] == 4.0


def test_presets_refuse_non_finite_numbers_and_never_drop_a_bad_kind_list():
    from atelier import server

    body = {"kind": "image", "label": "P", "prompt": "a"}
    try:
        for bad in ({"params": {"w": float("nan")}}, {"params": {"w": float("inf")}}, {"negative_prompt": ["x"]}, {"negative_prompt": "n" * 4001}):
            assert client.post("/api/prompts/presets", content=json.dumps(body | bad), headers={"content-type": "application/json"}).status_code == 400
        assert client.get("/api/prompts").status_code == 200
        server.USER_PROMPTS.write_text('{"presets": {"image": {"mine": 1}}}')
        assert client.post("/api/prompts/presets", json=body).status_code == 409
        assert server.USER_PROMPTS.read_text() == '{"presets": {"image": {"mine": 1}}}'
        assert client.get("/api/prompts").json()["user_file"]  # this Mac sees the path; other devices get None (_local)
    finally:
        server.USER_PROMPTS.unlink(missing_ok=True)


def test_face_swap_keeps_the_picked_names_with_the_run(monkeypatch):
    """Face Swap sends the files' own names (or the examples' labels) with the job; the strip shows them after a restart."""
    from atelier.engines import facefusion

    monkeypatch.setattr(facefusion, "is_installed", lambda: True)
    monkeypatch.setattr(facefusion, "swap", lambda sources, target, out, *a, **kw: out.write_bytes(b"jpeg"))
    face = client.post("/api/samples/face-1.jpg").json()["name"]
    target = client.put("/api/uploads/IMG_2041.jpg", content=b"jpeg").json()["name"]
    params = {"source": face, "target": target, "enhance": True, "source_name": "Woman, 30s", "target_name": "IMG_2041.jpg"}
    job = wait(client.post("/api/jobs", json={"kind": "faceswap", "model": "facefusion", "params": params}).json()["id"])
    assert job["state"] == "done"
    assert job["params"]["source_name"] == "Woman, 30s" and job["params"]["target_name"] == "IMG_2041.jpg"
    saved = [json.loads(line) for line in config.JOBS_FILE.read_text().splitlines()]
    assert any(j["id"] == job["id"] and j["params"]["target_name"] == "IMG_2041.jpg" for j in saved)


def test_idle_models_are_unloaded_when_the_app_would_pass_half_the_macs_memory(monkeypatch):
    from atelier.engines import memory

    unloaded = []
    monkeypatch.setattr(memory, "over_own_cap", lambda need: True)
    monkeypatch.setattr(engines, "unload_idle", lambda name, busy: unloaded.append(name) or True)
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "cap"}}).json()["id"])
    assert job["state"] == "done" and unloaded  # checked even though the image engine may already be loaded


def test_a_result_whose_file_is_gone_can_be_trashed_and_use_says_so(monkeypatch, tmp_path):
    from atelier import jobs

    trash = tmp_path / "Trash"
    trash.mkdir()
    monkeypatch.setattr(jobs, "to_trash", lambda p: Path(shutil.move(p, trash / p.name)))
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "gone", "count": 2}}).json()["id"])
    (config.OUTPUTS / job["outputs"][0]).unlink()  # removed in Finder
    assert client.post(f"/api/jobs/{job['id']}/use?index=0").status_code == 404
    r = client.post(f"/api/jobs/{job['id']}/trash", json={"indices": [0]})
    assert r.status_code == 200 and r.json()["job"]["outputs"] == [job["outputs"][1]]
    assert client.get(f"/api/jobs/{job['id']}").json()["outputs"] == [job["outputs"][1]]


def test_undoing_two_trashes_in_the_order_they_were_made_keeps_the_runs_order(monkeypatch, tmp_path):
    from atelier import jobs

    trash = tmp_path / "Trash"
    trash.mkdir()
    monkeypatch.setattr(jobs, "to_trash", lambda p: Path(shutil.move(p, trash / p.name)))
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "abc", "count": 3}}).json()["id"])
    t1 = client.post(f"/api/jobs/{job['id']}/trash", json={"indices": [0]}).json()["undo"]
    t2 = client.post(f"/api/jobs/{job['id']}/trash", json={"indices": [0]}).json()["undo"]
    client.post(f"/api/jobs/{job['id']}/untrash", json={"undo": t1})
    assert client.post(f"/api/jobs/{job['id']}/untrash", json={"undo": t2}).json()["outputs"] == job["outputs"]


def test_routes_that_take_a_json_object_say_400_for_any_other_body():
    job = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "body"}}).json()["id"])
    routes = (("post", f"/api/jobs/{job['id']}/trash"), ("post", f"/api/jobs/{job['id']}/untrash"), ("post", "/api/prompts/presets"),
              ("post", "/api/save"), ("put", "/api/queue"), ("post", "/api/jobs"), ("post", f"/api/jobs/{job['id']}/favourite"))
    for method, url in routes:
        for raw in ("1e400", "[" * 5000 + "]" * 5000, "[" * 100000, '{"a":' * 50000, "{bad", "[]"):
            r = getattr(client, method)(url, content=raw, headers={"content-type": "application/json"})
            assert r.status_code == 400, (url, raw[:10], r.status_code)


@pytest.mark.parametrize("header, status", [(b"Bearer \xff\xfe", 401), ("Bearer clé✓".encode(), 200)])
def test_a_key_that_is_not_utf8_is_refused_with_401_and_a_utf8_one_matches(header, status):
    import asyncio

    from fastapi.responses import JSONResponse

    from atelier.server import LanGuard

    sent = []

    async def send(msg):
        sent.append(msg)

    async def receive():
        return {"type": "http.request", "body": b""}

    scope = {"type": "http", "method": "GET", "path": "/api/jobs", "query_string": b"", "client": ("192.168.1.50", 5000),
             "headers": [(b"authorization", header)]}  # TestClient re-encodes headers: the raw ASGI call keeps the bytes
    client.put("/api/settings", json={"share_on_network": True, "access_key": "clé✓"})
    try:
        asyncio.run(LanGuard(JSONResponse({}))(scope, receive, send))  # past the guard: a plain 200
    finally:
        client.put("/api/settings", json={"share_on_network": None, "access_key": None})
    assert sent[0]["status"] == status


def test_a_new_access_key_refreshes_the_bonjour_announcement(monkeypatch):
    from atelier import network, server

    announced = []
    monkeypatch.setattr(network, "_announcer", object())  # sharing is on and announced
    monkeypatch.setattr(network, "announce", lambda port: announced.append((port, config.settings()["access_key"])))
    monkeypatch.setattr(server, "listen_port", 7907)
    try:
        client.put("/api/settings", json={"access_key": "fict-key-123"})
        assert announced == [(7907, "fict-key-123")]  # TXT key=yes from now on
        client.put("/api/settings", json={"theme": "dark"})
        assert len(announced) == 1
    finally:
        client.put("/api/settings", json={"access_key": None, "theme": None})


def test_a_chosen_port_another_app_holds_on_loopback_is_not_shared_with_it(monkeypatch):
    import socket

    from atelier import app as entry

    started = []
    monkeypatch.setattr(entry, "_announce", lambda port: None)
    monkeypatch.setattr(entry.uvicorn, "run", lambda *a, port, **k: started.append(port))
    monkeypatch.setattr(entry.crashlog, "start", lambda version: None)
    monkeypatch.setattr(sys, "argv", ["atelier", "--server"])
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        taken = other.getsockname()[1]
        monkeypatch.setattr(config, "settings", lambda: dict(config.DEFAULT_SETTINGS, port=taken, share_on_network=False))  # chosen in Settings
        entry.main()
    assert started and started[0] != taken


def test_upscaling_a_transparent_picture_keeps_its_transparency(monkeypatch):
    pytest.importorskip("mflux")
    from PIL import Image

    from atelier.engines import mlx_upscale

    class Fake:
        def __init__(self, **kw):
            pass

        def generate_image(self, seed, image_path, resolution):  # like SeedVR2: RGB, the hidden colours come back
            with Image.open(image_path) as im:
                return types.SimpleNamespace(image=im.convert("RGB").resize((im.width * 2, im.height * 2)))

    monkeypatch.setattr(mlx_upscale, "SeedVR2", Fake)
    monkeypatch.setattr(mlx_upscale, "cap_mlx", lambda: None)
    monkeypatch.setattr(mlx_upscale, "release_mlx", lambda: None)
    cut = Image.new("RGBA", (40, 30), (200, 207, 213, 0))
    cut.paste((255, 0, 0, 255), (10, 10, 30, 20))
    cut.save(config.UPLOADS / "cutout.png")
    job = types.SimpleNamespace(id="upalpha", params={"image": "cutout.png", "scale": 2}, outputs=[])
    out = mlx_upscale.Engine().run(job, models.BY_ID["seedvr2-7b"], lambda f, s="": None)[0]
    with Image.open(out) as im:
        assert im.mode == "RGBA" and im.size == (80, 60) and im.getpixel((2, 2))[3] == 0 and im.getpixel((40, 30))[3] == 255


# ---- long video: joined clips (long_video.py) -------------------------------------------------------------------
def write_clip(path, frames, fps=24, sr=16000, colour=(20, 20, 200), hz=440.0):
    """A small MP4 with a tone, `frames` long: what LTX's engine writes, in miniature."""
    from fractions import Fraction

    import av
    import numpy as np

    with av.open(str(path), "w") as c:
        vs = c.add_stream("libx264", rate=fps)
        vs.width, vs.height, vs.pix_fmt = 64, 48, "yuv420p"
        aus = c.add_stream("aac", rate=sr)
        aus.layout, aus.codec_context.time_base = "stereo", Fraction(1, sr)
        for i in range(frames):
            for p in vs.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), colour, np.uint8), format="rgb24")):
                c.mux(p)
        for p in vs.encode():
            c.mux(p)
        t = np.arange(round((frames - 1) / fps * sr) + sr // 100) / sr  # as LTX: the clip's length and ~10 ms
        tone = (0.3 * np.sin(2 * np.pi * hz * t) * 32767).astype(np.int16)
        f = av.AudioFrame.from_ndarray(np.repeat(tone, 2).reshape(1, -1), format="s16", layout="stereo")
        f.sample_rate, f.pts, f.time_base = sr, 0, Fraction(1, sr)
        for r in av.AudioResampler(format="fltp", layout="stereo", rate=sr).resample(f):
            for p in aus.encode(r):
                c.mux(p)
        for p in aus.encode():
            c.mux(p)


def long_clip_engine(calls, fail_at=None, slow=0.0):
    """FakeEngine.run for long videos: records each clip's params, writes a real clip and its tail (as ltx_video)."""
    import numpy as np

    def run(self, job, model, progress):
        if not job.params.get("last_frame"):
            return orig_run(self, job, model, progress)
        calls.append(dict(job.params))
        if len(calls) == fail_at:
            raise RuntimeError("The decoder broke.")
        for i in range(5):
            progress((i + 1) / 5, f"Draft · step {i + 1}/5")
            time.sleep(slow)
        out = engines.output_path(job, "mp4")
        write_clip(out, job.params["frames"], job.params.get("fps", 24), colour=(40 * len(calls), 20, 200))
        if job.params.get("tail"):
            calls[-1]["tail_frames"] = np.load(config.UPLOADS / job.params["tail"])["frames"].shape[0]
        tail = engines.output_path(job, "npz", 1)
        with open(tail, "wb") as f:
            np.savez(f, frames=np.full((25, 48, 64, 3), len(calls), np.uint8), audio=np.zeros((1, 26, 128), np.float32))
        return [out, tail]
    return run


orig_run = FakeEngine.run


def video_length(path):
    import av

    with av.open(str(path)) as c:
        frames = sum(1 for _ in c.decode(video=0))
    with av.open(str(path)) as c:
        samples = sum(f.samples for f in c.decode(audio=0))
        rate = c.streams.audio[0].rate
    return frames, samples / rate


def test_a_long_video_is_planned_as_overlapping_clips():
    from atelier import long_video

    assert engines.overlap(24) == 25 and engines.overlap(30) == 33  # about a second, whole latent frames
    assert long_video.plan(121, 24, 15) == [121] and long_video.plan(361, 24, 15) == [361]
    assert long_video.plan(60 * 24 + 1, 24, 15) == [305] * 3 + [313] * 2  # 5 clips: each later one repeats a second
    assert long_video.plan(90 * 24 + 1, 24, 15) == [329] * 6 + [337] and long_video.plan(20 * 24 + 1, 24, 15) == [249, 257]
    for fps in (24, 25, 30):
        for clip in (10, 15):
            for seconds in (15, 20, 30, 45, 60, 90):
                clips, lap = long_video.plan(seconds * fps + 1, fps, clip), engines.overlap(fps)
                assert all((f - 1) % 8 == 0 and f <= long_video.longest_clip(fps, clip) for f in clips)
                assert abs(sum(clips) - (len(clips) - 1) * lap - (seconds * fps + 1)) <= 4  # the length asked, to 4 frames


def test_the_kept_length_counts_each_repeated_second_once():
    from atelier import long_video

    for seconds, n in ((20, 2), (30, 3), (45, 4), (60, 5), (90, 7)):  # the clip counts the Video screen shows
        assert len(long_video.plan(seconds * 24 + 1, 24, 15)) == n
    clips = long_video.plan(60 * 24 + 1, 24, 15)  # [305, 305, 305, 313, 313]
    assert long_video.joined(clips[:1], 24) == 305 and long_video.joined(clips[:2], 24) == 585  # 305 + 305 - 25
    assert long_video.joined(clips, 24) == 1441 and long_video.joined([], 24) == 0
    assert long_video.kept(clips, 2, 24) == "24 s kept (2 of 5 clips)" and long_video.seconds(clips, 24) == "1 min"
    assert long_video.kept(long_video.plan(90 * 24 + 1, 24, 15), 5, 24) == "1 min 4 s kept (5 of 7 clips)"


def test_clips_join_without_a_gap_or_a_click(tmp_path):
    import av
    import numpy as np
    from atelier import long_video

    parts = []
    for i in range(3):
        parts.append(tmp_path / f"p{i}.mp4")
        write_clip(parts[-1], 49, hz=440.0 * (i + 1))
    out = tmp_path / "joined.mp4"
    long_video.join(parts, out, 24, 25)
    frames, seconds = video_length(out)
    assert frames == 49 + 24 + 24  # each later clip's first second repeats the end of the one before
    assert abs(seconds - frames / 24) < 0.01  # the sound is as long as the picture
    with av.open(str(out)) as c:
        pcm = np.concatenate([f.to_ndarray()[0] for f in c.decode(audio=0)])
    for k in (49, 73):  # around each join (where the later clip's own picture starts): no drop-out and no jump
        at = k * 16000 // 24
        near = pcm[at - 1600:at + 1600]
        assert np.abs(np.diff(near)).max() < 0.25
        assert min(np.sqrt(np.mean(near[j:j + 80] ** 2)) for j in range(0, len(near) - 80, 40)) > 0.1


def test_the_sound_of_each_clip_starts_with_its_picture():
    import numpy as np
    from atelier import long_video

    one = lambda n, v: np.full((2, n), v, np.float32)  # noqa: E731
    tone = lambda n, hz, a=0.3, at=0: (a * np.sin(2 * np.pi * hz * (np.arange(n) + at) / 1000)).astype(np.float32) * np.ones((2, 1), np.float32)  # noqa: E731
    out = long_video.mix([tone(1100, 50), tone(1100, 50, at=1000)], [0, 1000], 2000, 1000, 100)  # the same sound repeated
    assert out.shape == (2, 2000) and np.allclose(out, tone(2000, 50), atol=1e-3)  # seamless: no bump, no dip
    out = long_video.mix([tone(1100, 50), tone(1100, 50, 0.15, at=1000)], [0, 1000], 2000, 1000, 100)  # same, half as loud
    assert np.allclose(out, tone(2000, 50), atol=1e-2)  # matched to the clip before
    out = long_video.mix([one(110, 0.1), one(110, 0.2)], [0, 100], 200, 100, 1)  # one repeated sample: switches there
    assert out[0, 50] == np.float32(0.1) and out[0, 150] == np.float32(0.1)  # level matched over the repeated stretch
    out = long_video.mix([one(90, 0.1), one(110, 0.2)], [0, 100], 200, 100, 1)  # a gap: starts 1 sample before the end
    assert np.all(out[0, :199] > 0.05)  # never silent in between; the end pads to the picture's length



def test_the_join_levels_later_clips_gently_towards_the_first():
    import numpy as np
    from atelier import long_video

    noise = lambda n, a: (a * np.random.default_rng(1).standard_normal((2, n))).astype(np.float32)  # noqa: E731
    db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)))  # noqa: E731
    q = lambda d: 0.02 / 10 ** (d / 20)  # noqa: E731
    sound = np.concatenate([noise(8000, q(0)), noise(8000, q(6)), noise(8000, q(20)), np.zeros((2, 4000), np.float32)], axis=1)
    out = long_video.level(sound, [0, 8000, 16000, 24000], 1000)  # sr 1000: 8 s clips, then 4 s of silence
    assert abs(db(out[:, 1000:6000]) - db(sound[:, 1000:6000])) < 0.3  # clip 1 as it was
    assert abs(db(out[:, 10000:14000]) - db(out[:, 1000:6000])) < 0.5  # 6 dB quieter: raised to clip 1's level
    assert db(out[:, 18000:22000]) - db(sound[:, 18000:22000]) == pytest.approx(9, abs=0.3)  # 20 dB quieter: raised 9 dB at most
    assert not out[:, 25000:].any()  # silence stays silence
    gain = np.abs(out[0, :24000]) / np.maximum(np.abs(sound[0, :24000]), 1e-9)
    assert np.abs(np.diff(gain[np.abs(sound[0, :24000]) > 1e-3])).max() < 0.02  # a slow ramp, never a step
    loud = np.concatenate([noise(8000, 0.02), noise(8000, 0.001)], axis=1)
    loud[:, 12000] = 0.9  # quieter, with one peak of 0.9: never lifted past 0.98
    assert np.abs(long_video.level(loud, [0, 8000], 1000)).max() <= 0.98 + 1e-3
    one = sound[:, :8000]
    assert long_video.level(one, [0], 1000) is one  # one steady clip: as it was


def test_the_join_grades_saturation_and_contrast_softly():
    import numpy as np
    from atelier import long_video

    px = np.random.default_rng(2).integers(40, 200, (8, 8, 3)).astype(np.uint8)
    assert long_video.grade(px, 1.0, 1.0) is px
    luma = lambda x: x.astype(np.float32) @ np.float32(long_video.LUMA)  # noqa: E731
    more = long_video.grade(px, 1.2, 1.0)
    assert abs(luma(more).mean() - luma(px).mean()) < 1  # brightness kept
    assert np.abs(more - luma(more)[..., None]).mean() > 1.15 * np.abs(px - luma(px)[..., None]).mean()  # more colour
    assert luma(long_video.grade(px, 1.0, 1.08)).std() > luma(px).std() * 1.06  # a little more contrast
    assert long_video.toward(0.18, 0.14, 1.25) == pytest.approx(1 + 0.75 * (0.18 / 0.14 - 1))  # 75 % of the way
    assert long_video.toward(0.18, 0.09, 1.25) == 1.25 and long_video.toward(0.09, 0.18, 1.25) == 0.8  # capped both ways
    assert long_video.toward(0.18, 0, 1.25) == 1.0
    assert list(long_video.ramp([10, 30], [1.0, 1.2], 41)[[0, 10, 20, 30, 40]]) == pytest.approx([1.0, 1.0, 1.1, 1.2, 1.2])

def test_a_long_video_is_one_job_of_joined_clips():
    calls = []
    FakeEngine.run = long_clip_engine(calls)
    try:
        job = client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "waves", "frames": 40 * 24 + 1, "fps": 24, "width": 64, "height": 64}}).json()
        stages = set()
        while (j := next(x for x in client.get("/api/jobs").json() if x["id"] == job["id"]))["state"] in ("queued", "running"):
            stages.add(j["stage"].split(" · ")[0])
            time.sleep(0.01)
    finally:
        FakeEngine.run = orig_run
    from atelier import long_video

    assert j["state"] == "done", j["error"]
    assert len(calls) == 3 and j["params"]["segments"] == 3 and len(j["outputs"]) == 1
    assert {"Clip 1 of 3", "Clip 2 of 3", "Clip 3 of 3"} <= stages
    assert len({c["seed"] for c in calls}) == 1 and j["params"]["seed"] == calls[0]["seed"]  # one seed: the scene keeps its look
    assert "tail" not in calls[0] and calls[1]["tail"] != calls[2]["tail"]  # each clip opens on the last second before it
    assert "anchor" not in calls[0] and calls[1]["anchor"] == calls[2]["anchor"]  # text to video: clip 1's first frame
    assert not (config.UPLOADS / calls[1]["anchor"]).exists()  # made for the job, gone after it
    assert calls[1]["tail_frames"] == calls[2]["tail_frames"] == 25 and not list(config.UPLOADS.glob(".*.npz"))  # used, then gone
    assert calls[0]["prompt"] == "waves. Natural ambient sound only: no music, no speech." == long_video.clip_prompt("waves", 0)
    assert all(c["prompt"].startswith(long_video.CONTINUE + " waves.") and c["prompt"].endswith(long_video.SOUND_ON) for c in calls[1:])
    assert j["params"]["prompt"] == "waves"  # the hidden prompt is never written into the user's
    frames, seconds = video_length(config.OUTPUTS / j["outputs"][0])
    assert frames == sum(c["frames"] for c in calls) - 2 * 25 and abs(seconds - 40) < 0.5
    assert not list((config.OUTPUTS / Path(j["outputs"][0]).parent).glob(".*.part*"))  # the clips are gone, the video stays
    assert j["params"]["frames"] == 40 * 24 + 1 and "long_note" not in j["params"] and "kept_clips" not in j["params"]


def test_a_long_video_from_a_photo_anchors_every_clip_on_it():
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (90, 120, 150)).save(buf, "PNG")
    photo = client.put("/api/uploads/start.png", content=buf.getvalue()).json()["name"]
    calls = []
    FakeEngine.run = long_clip_engine(calls)
    try:
        j = wait(client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "w", "image": photo, "frames": 30 * 24 + 1, "width": 64, "height": 64}}).json()["id"])
    finally:
        FakeEngine.run = orig_run
    assert j["state"] == "done" and calls[0]["image"] == photo and "anchor" not in calls[0]
    assert all(c["anchor"] == photo and "image" not in c for c in calls[1:]) and (config.UPLOADS / photo).exists()


def test_a_failed_clip_keeps_the_ones_before_it():
    calls = []
    FakeEngine.run = long_clip_engine(calls, fail_at=3)
    try:
        j = wait(client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "w", "frames": 45 * 24 + 1, "width": 64, "height": 64}}).json()["id"])
        assert j["state"] == "done" and len(j["outputs"]) == 1
        assert j["params"]["long_note"] == "Clip 3 of 4 didn't finish (The decoder broke.) · 23 s kept (2 of 4 clips)"
        kept = video_length(config.OUTPUTS / j["outputs"][0])[0]
        assert kept == 289 + 264 and j["params"]["kept_clips"] == 2  # the second clip's first second repeats the first's end
        assert j["params"]["duration"] == kept / 24  # the kept length (the real joined frames), not the 45 s asked
        calls.clear()
        FakeEngine.run = long_clip_engine(calls, fail_at=1)
        j = wait(client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "w", "frames": 30 * 24 + 1, "width": 64, "height": 64}}).json()["id"])
        assert j["state"] == "error" and not j["outputs"]  # nothing finished: an ordinary failure
    finally:
        FakeEngine.run = orig_run


def test_stop_keeps_the_finished_clips():
    calls = []
    FakeEngine.run = long_clip_engine(calls, slow=0.05)
    try:
        job = client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "w", "frames": 30 * 24 + 1, "width": 64, "height": 64}}).json()
        wait(job["id"], states=("running",))
        while not next(x for x in client.get("/api/jobs").json() if x["id"] == job["id"])["stage"].startswith("Clip 2"):
            time.sleep(0.01)
        client.post(f"/api/jobs/{job['id']}/cancel")
        j = wait(job["id"])
    finally:
        FakeEngine.run = orig_run
    assert j["state"] == "done" and j["params"]["long_note"] == "Stopped · 11 s kept (1 of 3 clips)"
    assert j["params"]["kept_clips"] == 1 and j["params"]["segments"] == 3 and j["params"]["duration"] == 257 / 24
    assert video_length(config.OUTPUTS / j["outputs"][0])[0] == 257


def test_video_length_is_checked():
    for frames, fps in ((90 * 24 + 2, 24), (8, 24), (121.5, 24), (121, 4), ("121", 24)):
        assert client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "w", "frames": frames, "fps": fps}}).status_code == 400
    assert client.get("/api/models").json()[[m["id"] for m in client.get("/api/models").json()].index("ltx-2.5")]["clip_seconds"] == 15
