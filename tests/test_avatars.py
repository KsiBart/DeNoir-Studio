"""Avatars: the store, the API and the multi-step jobs, with the fake engine from test_api (no models, no FaceFusion)."""

import io
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from test_api import client, wait  # noqa: F401  (sets up the temporary home and the fake engines)

from atelier import avatars, config, server
from atelier.engines import facefusion


def png(name: str = "p.png", size=(64, 80)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 150, 120)).save(buf, "PNG")
    return client.put(f"/api/uploads/{name}", content=buf.getvalue()).json()["name"]


@pytest.fixture
def seen(monkeypatch):
    """Every params dict the fake engine ran with."""
    calls = []
    fake = sys.modules["fake_engine"].Engine
    real = fake.run

    def run(self, job, model, progress):
        calls.append((model.id, dict(job.params)))
        return real(self, job, model, progress)

    monkeypatch.setattr(fake, "run", run)
    return calls


def test_avatar_from_photos_is_ready_and_served():
    r = client.post("/api/avatars", json={"name": "Mira", "photos": [png(), png()]}).json()["avatar"]
    assert r["state"] == "ready" and len(r["refs"]) == 2 and not r["has_embedding"]  # no FaceFusion in tests: no embedding
    assert client.get(r["urls"][0]).status_code == 200
    assert r["id"] in [a["id"] for a in client.get("/api/avatars").json()]
    assert "embedding" not in client.get(f"/api/avatars/{r['id']}").json()


def test_avatar_from_description_draws_three_references(seen):
    body = client.post("/api/avatars", json={"name": "Tomas", "description": "a fictional man, ginger beard", "seed": 5}).json()
    assert body["avatar"]["state"] == "creating" and body["job"]["kind"] == "avatar"
    job = wait(body["job"]["id"])
    assert job["state"] == "done" and len(job["outputs"]) == 3 and len(set(job["outputs"])) == 3
    a = client.get(f"/api/avatars/{body['avatar']['id']}").json()
    assert a["state"] == "ready" and len(a["refs"]) == 3
    prompts = [p["prompt"] for m, p in seen if p.get("_refs") is not None][-3:]
    assert "ginger beard" in prompts[0] and "image 1" in prompts[1] and [p["_refs"] for _, p in seen[-3:]][0] == []


def test_image_job_with_avatar_uses_its_references(seen):
    a = client.post("/api/avatars", json={"name": "Ana", "photos": [png(), png(), png()]}).json()["avatar"]
    job = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1",
                                         "params": {"prompt": "on a beach at sunset", "avatar": a["id"], "count": 2, "width": 1000, "height": 1000}}).json()
    done = wait(job["id"])
    assert done["state"] == "done" and len(done["outputs"]) == 2 and done["params"]["identity"] == [None, None]
    _, p = seen[-1]
    assert p["_refs"] == [str(avatars.DIR / a["id"] / a["refs"][0])]  # only the first: three made Qwen draw copies of the person
    assert "on a beach at sunset" in p["prompt"] and "image 1" in p["prompt"]
    assert p["width"] == 992 and p["height"] == 992  # the edit pipeline's 32 px grid


def test_each_picture_is_drawn_from_another_portrait_with_its_own_expression(seen, monkeypatch):
    sizes = iter([50, 50, 8])  # the third photo is a full-body shot: its face is too small to draw from

    def embed(files, every_face=False):
        return [{"path": str(f), "faces": 1, "embedding": [1.0, 0.0], "box": [0, 0, 10, next(sizes, 50)]} for f in files]

    monkeypatch.setattr(avatars, "embed", embed)
    a = client.post("/api/avatars", json={"name": "Ana", "photos": [png(), png(), png()]}).json()["avatar"]
    monkeypatch.setattr(avatars.config, "FEATURES", avatars.config.FEATURES | {"face_lock": False})
    done = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {
        "prompt": "on a beach at sunset", "avatar": a["id"], "count": 4, "seed": 10}}).json()["id"])
    assert done["state"] == "done" and len(done["outputs"]) == 4 and len(set(done["outputs"])) == 4
    runs = [p for _, p in seen[-4:]]
    used = [Path(p["_refs"][0]).name for p in runs]
    assert used == [a["refs"][0], a["refs"][1]] * 2  # portraits in turn, never the full-body shot
    assert [p["seed"] for p in runs] == [10, 11, 12, 13] and len({p["prompt"] for p in runs}) > 1
    assert all(any(x in p["prompt"] for x in avatars.EXPRESSIONS) for p in runs)
    assert avatars.vary("smiling, looking at the camera", 1) == "smiling, looking at the camera"



def test_vary_switches():
    named = "on a beach, calm expression, looking toward the camera"
    assert avatars.vary(named, 1, 0, True) == named  # the first picture keeps the prompt's expression
    later = [avatars.vary(named, 1, i, True) for i in (1, 2, 3)]  # the others drop it and get their own
    assert all("calm" not in x and "toward the camera" not in x and "Expression:" in x and "Pose:" in x for x in later)
    assert len({x.split("Expression: ")[1] for x in later}) == 3  # never the same one twice in a job
    assert avatars.vary("smiling on a beach", 1, 1, True).count("instead of the expression") == 1  # can't drop the scene itself
    assert "Expression:" not in avatars.vary("on a beach", 1, 2, False)  # off: nothing added
    hair = [avatars.vary("on a beach", 1, i, hair=True) for i in range(4)]
    assert len({x.split("Hairstyle: ")[1] for x in hair}) == 4 and all("same hair colour" in x for x in hair)
    assert "hair colour, with the hairstyle described" in avatars.scene_prompt(hair[0], hair=True)
    assert "Hairstyle" not in avatars.vary("on a beach", 1)  # hair stays unless asked


def test_face_lock_and_scores(monkeypatch):
    swapped = []

    def swap(sources, target, out, progress, **kw):
        swapped.append((sources, target))
        out.write_bytes(b"locked")

    def embed(files, every_face=False):  # the result's face is only 0.6 alike: it gets locked
        e = lambda f: [1.0, 0.0] if "ref-" in str(f) or "uploads" in str(f) else [0.6, 0.8]  # noqa: E731
        return [{"path": str(f), "faces": 1, "embedding": e(f), "all": [{"box": [0, 0, 50, 50], "embedding": e(f)}]} for f in files]

    monkeypatch.setattr(facefusion, "is_installed", lambda: True)
    monkeypatch.setattr(facefusion, "swap", swap)
    monkeypatch.setattr(avatars, "embed", embed)
    a = client.post("/api/avatars", json={"name": "Lock", "photos": [png()]}).json()["avatar"]
    assert a["has_embedding"]
    done = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1",
                                               "params": {"prompt": "in a cafe", "avatar": a["id"]}}).json()["id"])
    assert done["state"] == "done" and done["params"]["identity"] == [0.6]
    assert (config.OUTPUTS / done["outputs"][0]).read_bytes() == b"locked"
    assert not list(config.OUTPUTS.rglob("*.raw.*"))  # the unlocked picture is gone
    assert swapped and swapped[0][0][0].parent == avatars.DIR / a["id"]


def test_video_with_avatar_makes_a_start_frame(seen):
    a = client.post("/api/avatars", json={"name": "Vid", "photos": [png()]}).json()["avatar"]
    (config.MODELS / "qwen-image-2.1.installed").write_text("test")
    job = client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {
        "prompt": "walks along the shore", "avatar": a["id"], "width": 1280, "height": 704, "frames": 49, "fps": 24}}).json()
    done = wait(job["id"])
    assert done["state"] == "done" and len(done["outputs"]) == 1
    start = done["params"]["image"]
    assert (config.UPLOADS / start).exists()  # the start frame is an ordinary upload now: Reuse brings it back
    assert [m for m, _ in seen[-2:]] == ["qwen-image-2.1", "ltx-2.5"]
    assert seen[-1][1]["image"] == start and "avatar" not in seen[-1][1] and "start_drawn" not in seen[-1][1]
    assert done["params"]["start_drawn"]  # the face lock's Try again leaves it out and draws a new start frame
    job = client.post("/api/jobs", json={"kind": "video", "model": "ltx-2.5", "params": {"prompt": "walks", "avatar": a["id"]}}).json()
    assert wait(job["id"])["state"] == "done"  # no width or height: the model's own size, not a KeyError
    assert (seen[-2][1]["width"], seen[-2][1]["height"]) == (1280, 704)


@pytest.mark.parametrize("params, status", [
    ({"prompt": "x", "_refs": ["/etc/passwd"]}, 400),
    ({"prompt": "x", "avatar": "000000000000"}, 404),
    ({"prompt": "x", "avatar": "../../etc"}, 404),
])
def test_rejects_bad_avatar_jobs(params, status):
    assert client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": params}).status_code == status


def test_rejects_bad_avatar_requests():
    assert client.post("/api/jobs", json={"kind": "avatar", "model": "qwen-image-2.1", "params": {"avatar": "x"}}).status_code == 400
    assert client.post("/api/avatars", json={"name": "", "description": "x"}).status_code == 400
    assert client.post("/api/avatars", json={"name": "N"}).status_code == 400
    assert client.post("/api/avatars", json={"name": "N", "description": "a fictional sailor", "model": ["x"]}).status_code == 400
    not_a_picture = client.put("/api/uploads/x.png", content=b"nope").json()["name"]
    assert client.post("/api/avatars", json={"name": "N", "photos": [not_a_picture]}).status_code == 400
    assert client.post("/api/avatars", json={"name": "N", "photos": [png()] * 5}).status_code == 400


def test_edit_and_delete():
    a = client.post("/api/avatars", json={"name": "Old", "photos": [png()]}).json()["avatar"]
    b = client.patch(f"/api/avatars/{a['id']}", json={"name": "New", "photos": [png(), png()]}).json()
    assert b["name"] == "New" and len(b["refs"]) == 2 and b["refs"][0] != a["refs"][0]
    assert not (avatars.DIR / a["id"] / a["refs"][0]).exists()
    job = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "x", "avatar": a["id"], "slow": True}}).json()
    wait(job["id"], states=("running",))
    assert client.delete(f"/api/avatars/{a['id']}").status_code == 409  # in use
    client.post(f"/api/jobs/{job['id']}/cancel")
    wait(job["id"])
    assert client.delete(f"/api/avatars/{a['id']}").json() == {"ok": True}
    assert not (avatars.DIR / a["id"]).exists() and client.get(f"/api/avatars/{a['id']}").status_code == 404


def test_cancelled_drawing_settles_as_error():
    body = client.post("/api/avatars", json={"name": "Gone", "description": "a fictional woman"}).json()
    client.post(f"/api/jobs/{body['job']['id']}/cancel")
    wait(body["job"]["id"])
    a = client.get(f"/api/avatars/{body['avatar']['id']}").json()
    assert a["state"] in ("error", "ready")  # cancelled before or after it drew anything


def test_lan_may_use_avatars_but_nothing_else_new():
    allowed = server._lan_allowed
    assert allowed("GET", "/api/avatars") and allowed("GET", "/avatars/abc/ref-0.png") and allowed("POST", "/api/avatars")
    assert allowed("PATCH", "/api/avatars/abc") and allowed("DELETE", "/api/avatars/abc") and allowed("POST", "/api/avatars/abc/draw")
    assert not allowed("PUT", "/api/avatars/abc") and not allowed("POST", "/api/settings")


def test_failed_lock_keeps_the_result(monkeypatch):
    def swap(*a, **kw):
        raise RuntimeError(facefusion.stop_reason(3, False))

    monkeypatch.setattr(facefusion, "is_installed", lambda: True)
    monkeypatch.setattr(facefusion, "swap", swap)
    monkeypatch.setattr(avatars, "embed", lambda files, every_face=False: [])
    a = client.post("/api/avatars", json={"name": "NoLock", "photos": [png()]}).json()["avatar"]
    done = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1",
                                               "params": {"prompt": "in a park", "avatar": a["id"]}}).json()["id"])
    assert done["state"] == "done" and (config.OUTPUTS / done["outputs"][0]).read_bytes() == b"png"
    assert done["params"]["face_lock_note"] == "Face not locked · FaceFusion's content check stopped it"


def test_each_picture_says_whether_its_face_was_locked(monkeypatch):
    runs = iter([True, False, "silent"])  # picture 0 locked, 1 refused by the content check, 2 FaceFusion wrote nothing

    def swap(sources, target, out, progress, **kw):
        how = next(runs)
        if how is False:
            raise RuntimeError(facefusion.stop_reason(3, False))
        if how is True:
            out.write_bytes(b"locked")

    monkeypatch.setattr(facefusion, "is_installed", lambda: True)
    monkeypatch.setattr(facefusion, "swap", swap)
    monkeypatch.setattr(avatars, "embed", lambda files, every_face=False: [])
    a = client.post("/api/avatars", json={"name": "Three", "photos": [png()]}).json()["avatar"]
    done = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1",
                                               "params": {"prompt": "in a park", "avatar": a["id"], "count": 3}}).json()["id"])
    assert done["state"] == "done" and len(done["outputs"]) == 3
    assert done["params"]["face_lock_notes"] == [None, "Face not locked · FaceFusion's content check stopped it",
                                                 "Face not locked · FaceFusion stopped before it finished"]
    assert done["params"]["face_lock_note"] == "Face not locked · FaceFusion's content check stopped it"  # the first, as before
    assert [(config.OUTPUTS / o).read_bytes() for o in done["outputs"]] == [b"locked", b"png", b"png"]


def _fake_facefusion(monkeypatch, tmp_path, body):
    fake = tmp_path / "ff.sh"
    fake.write_text("#!/bin/sh\n" + body)
    fake.chmod(0o755)
    monkeypatch.setattr(facefusion, "PYTHON", fake)
    monkeypatch.setattr(facefusion, "DIR", tmp_path)


@pytest.mark.parametrize(("body", "said"), [
    ('echo "[FACEFUSION.CORE] processing step 1 of 1"; exit 3\n', "FaceFusion's content check stopped this swap. Nothing was saved"),
    ('echo "[FACEFUSION.CORE] processing step 1 of 1"\n', "FaceFusion's content check stopped this swap"),  # exit 0, no output
    # headless-run: the content check's silent 3 becomes exit 1 right after the step line (a video's analysis bar in between)
    ('echo "[FACEFUSION.CORE] processing step 1 of 1"; echo "analysing: 100%|=====|"; exit 1\n', "FaceFusion's content check stopped this swap"),
    ('echo "[FACEFUSION.CORE] processing step 1 of 1"; echo "[FACEFUSION.CORE] ffmpeg is not installed"; exit 1\n',
     "FaceFusion stopped before it finished"),
    ('echo "[FACEFUSION.PROCESSORS.FACE_SWAPPER] no source face detected!"; exit 1\n', "No face found in the face photo"),
    ("exit 1\n", "FaceFusion stopped before it finished"),
])
def test_a_facefusion_stop_says_why_in_plain_words(monkeypatch, tmp_path, body, said):
    _fake_facefusion(monkeypatch, tmp_path, body)
    with pytest.raises(RuntimeError) as e:
        facefusion.swap([tmp_path / "a.png"], tmp_path / "t.png", tmp_path / "out.png", lambda *a: None, enhance=False, log=tmp_path / "log")
    assert str(e.value).startswith(said)
    assert "exit" not in str(e.value) and str(tmp_path) not in str(e.value)  # never an exit code or a log path


def test_a_lock_the_content_check_skipped_silently_keeps_the_picture_and_says_why(monkeypatch, tmp_path):
    _fake_facefusion(monkeypatch, tmp_path, 'echo "[FACEFUSION.CORE] processing step 1 of 1"; exit 1\n')  # FaceFusion 3.9 headless-run
    (tmp_path / ".assets/models").mkdir(parents=True)  # is_installed()
    monkeypatch.setattr(avatars, "embed", lambda files, every_face=False: [])
    a = client.post("/api/avatars", json={"name": "Skipped", "photos": [png()]}).json()["avatar"]
    done = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1",
                                               "params": {"prompt": "in a park", "avatar": a["id"]}}).json()["id"])
    assert done["state"] == "done" and (config.OUTPUTS / done["outputs"][0]).read_bytes() == b"png"  # kept without the lock
    assert done["params"]["face_lock_note"] == "Face not locked · FaceFusion's content check stopped it"


def test_lock_reason_is_short_and_plain():
    assert facefusion.lock_reason(RuntimeError(facefusion.stop_reason(0, True))) == "no face found"
    assert facefusion.lock_reason(RuntimeError("Not enough memory for FaceFusion")) == "not enough memory"
    assert facefusion.lock_reason(RuntimeError("Traceback ...")) == "FaceFusion stopped before it finished"


def test_swap_retries_on_cpu_when_core_ml_cannot_load(monkeypatch, tmp_path):
    fake = tmp_path / "ff.sh"  # stands in for FaceFusion: fails to load on coreml, works on cpu
    fake.write_text('#!/bin/sh\ncase "$*" in *"providers coreml"*) echo "[INFERENCE_MANAGER] loading model hyperswap_1a_256 failed"; exit 1;; esac\n'
                    'while [ "$1" != "--output-path" ]; do shift; done; echo ok > "$2"\n')
    fake.chmod(0o755)
    monkeypatch.setattr(facefusion, "PYTHON", fake)
    monkeypatch.setattr(facefusion, "DIR", tmp_path)
    out = tmp_path / "out.mp4"
    facefusion.swap([tmp_path / "a.png"], tmp_path / "t.mp4", out, lambda *a: None, enhance=False, log=tmp_path / "log")
    assert out.read_text() == "ok\n" and "failed" in (tmp_path / "log").read_text()


def test_swap_drops_a_broken_core_ml_cache_and_retries_with_one_thread(monkeypatch, tmp_path):
    fake = tmp_path / "ff.sh"  # stands in for FaceFusion: Core ML fails with its 8 frame threads, works with one
    fake.write_text('#!/bin/sh\necho "$*" >> calls\ncase "$*" in *"thread-count 1"*) ;; *"providers coreml"*) echo "loading model hyperswap_1a_256 failed"; exit 1;; esac\n'
                    'while [ "$1" != "--output-path" ]; do shift; done; echo ok > "$2"\n')
    fake.chmod(0o755)
    monkeypatch.setattr(facefusion, "PYTHON", fake)
    monkeypatch.setattr(facefusion, "DIR", tmp_path)
    cache = tmp_path / ".caches/1.31.0"
    (cache / "111/0_dynamic_mlprogram/model/tmp").mkdir(parents=True)  # a compile that was cut off
    (cache / "222/0_dynamic_mlprogram/model/compiled_model.mlmodelc").mkdir(parents=True)
    (cache / "333/0_dynamic_nn/compiled_model.mlmodelc").mkdir(parents=True)
    out = tmp_path / "out.mp4"
    facefusion.swap([tmp_path / "a.png"], tmp_path / "t.mp4", out, lambda *a: None, log=tmp_path / "log", execution="coreml")
    calls = (tmp_path / "calls").read_text().splitlines()
    assert out.read_text() == "ok\n" and len(calls) == 2 and "coreml" in calls[1] and "thread-count 1" in calls[1]
    assert sorted(p.name for p in cache.iterdir()) == ["222", "333"]


def test_photo_avatar_must_show_exactly_one_face(monkeypatch):
    faces = {}

    def embed(files):
        return [{"path": str(f), "faces": faces.get(f.name, 1), "embedding": [1.0, 0.0], "box": [10, 10, 40, 50]} for f in files]

    monkeypatch.setattr(facefusion, "is_installed", lambda: True)
    monkeypatch.setattr(avatars, "embed", embed)
    group, solo = png(), png()
    faces[group] = 3
    r = client.post("/api/avatars", json={"name": "Group", "photos": [solo, group]})
    assert r.status_code == 400 and "Photo 2 shows 3 people" in r.json()["detail"]
    assert "Group" not in [a["name"] for a in client.get("/api/avatars").json()]  # nothing saved
    a = client.post("/api/avatars", json={"name": "Solo", "photos": [solo]}).json()["avatar"]
    assert a["face_url"] and client.get(a["face_url"]).status_code == 200  # the card shows the face, not the photo
    assert client.patch(f"/api/avatars/{a['id']}", json={"photos": [group]}).status_code == 400
    assert client.get(f"/api/avatars/{a['id']}").json()["refs"] == a["refs"]  # unchanged


def test_old_group_photo_avatar_is_flagged_once(monkeypatch):
    a = avatars.create("Old", "", [config.UPLOADS / png()])  # FaceFusion missing here: saved unchecked, like before
    rec = avatars.get(a["id"])
    rec.pop("thumb")
    avatars._save(rec)
    calls = []

    def embed(files):
        calls.append(files)
        return [{"path": str(f), "faces": 3, "embedding": [1.0, 0.0], "box": [10, 10, 40, 50]} for f in files]

    monkeypatch.setattr(avatars, "embed", embed)
    old = next(x for x in client.get("/api/avatars").json() if x["id"] == a["id"])
    assert "shows 3 people" in old["error"] and old["face_url"] and old["state"] == "ready"
    client.get("/api/avatars")
    assert len(calls) == 1  # counted once, then remembered


def _group_embed(monkeypatch, people_per_photo):
    """Fake FaceFusion: photo n shows the given people (letters); each letter is one person's face."""
    vec = {"a": [1.0, 0.0, 0.0], "b": [0.0, 1.0, 0.0], "c": [0.0, 0.0, 1.0]}

    def embed(files, every_face=False):
        out = []
        for i, f in enumerate(files):
            who = people_per_photo.get(f.name, "a")
            faces = [{"box": [10 + 30 * k, 10, 60 + 30 * k, 70], "embedding": vec[w]} for k, w in enumerate(who)]
            out.append({"path": str(f), "faces": len(who), "embedding": faces[0]["embedding"] if faces else None,
                        "box": faces[0]["box"] if faces else None, "all": faces})
        return out

    monkeypatch.setattr(facefusion, "is_installed", lambda: True)
    monkeypatch.setattr(avatars, "embed", embed)


def test_group_photos_ask_which_person_then_draw_a_draft(monkeypatch, seen):
    one, two = png(size=(200, 120)), png(size=(200, 120))
    _group_embed(monkeypatch, {one: "abc", two: "ba"})
    real = avatars.models.is_installed
    monkeypatch.setattr(avatars.models, "is_installed", lambda m: m.id != "birefnet" and real(m))  # the fake engine writes no PNG
    found = client.post("/api/avatars/detect", json={"photos": [one, two]}).json()
    assert [p["photos"] for p in found["people"]] == [2, 2, 1]  # a and b are in both photos, c in one
    assert [p["in"] for p in found["people"]] == [[0, 1], [0, 1], [0]]  # which photos: the sheet labels each photo
    assert all((config.UPLOADS / p["face"]).exists() for p in found["people"])
    pick = found["people"][1]["id"]
    body = client.post("/api/avatars", json={"name": "Picked", "detection": found["detection"], "person": pick}).json()
    assert body["job"]["kind"] == "avatar"
    wait(body["job"]["id"])
    a = client.get(f"/api/avatars/{body['avatar']['id']}").json()
    assert a["state"] == "draft" and len(a["refs"]) == 2 and "person" not in a  # their head from each of the 2 photos
    assert not [p for _, p in seen[-2:] if "_refs" in p]  # cut out, not redrawn
    with Image.open(avatars.DIR / a["id"] / a["refs"][0]) as im:
        assert im.size == (768, 768)
    assert a["id"] not in [x["id"] for x in client.get("/api/avatars").json() if x["state"] == "ready"]
    bad = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "x", "avatar": a["id"]}})
    assert bad.status_code == 409  # a draft is not usable before it is accepted
    assert client.post(f"/api/avatars/{a['id']}/accept").json()["state"] == "ready"
    assert client.post(f"/api/avatars/{a['id']}/accept").status_code == 409


def test_a_photo_avatar_lists_every_photo_and_which_show_the_person(monkeypatch):
    one, two, three = png(size=(200, 120)), png(size=(200, 120)), png(size=(200, 120))
    _group_embed(monkeypatch, {one: "a", two: "bc", three: "a"})
    real = avatars.models.is_installed
    monkeypatch.setattr(avatars.models, "is_installed", lambda m: m.id != "birefnet" and real(m))
    found = client.post("/api/avatars/detect", json={"photos": [one, two, three]}).json()
    c = next(p for p in found["people"] if p["in"] == [1] and p["photos"] == 1 and p["id"] == "p2")
    body = client.post("/api/avatars", json={"name": "Only", "detection": found["detection"], "person": c["id"]}).json()
    wait(body["job"]["id"])
    a = client.get(f"/api/avatars/{body['avatar']['id']}").json()
    assert [x["person"] for x in a["sources"]] == [False, True, False]  # "From 1 of 3 photos": photo 2 is them
    assert a["person_n"] == 3 and a["ref_sources"] == [1]  # their one cut-out came from photo 2
    assert all(client.get(x["url"]).status_code == 200 for x in a["sources"])


def test_more_photos_of_the_person_cut_them_out_again(monkeypatch):
    one, two = png(size=(200, 120)), png(size=(200, 120))
    more, stranger = png(size=(200, 120)), png(size=(200, 120))
    _group_embed(monkeypatch, {one: "a", two: "b", more: "ba", stranger: "c"})
    real = avatars.models.is_installed
    monkeypatch.setattr(avatars.models, "is_installed", lambda m: m.id != "birefnet" and real(m))
    found = client.post("/api/avatars/detect", json={"photos": [one, two]}).json()
    body = client.post("/api/avatars", json={"name": "More", "detection": found["detection"], "person": "p0"}).json()
    wait(body["job"]["id"])
    aid = body["avatar"]["id"]
    r = client.post(f"/api/avatars/{aid}/photos", json={"photos": [stranger]})
    assert r.status_code == 400 and "not found in these photos" in r.json()["detail"]
    assert len(client.get(f"/api/avatars/{aid}").json()["sources"]) == 2  # nothing kept from a refused try
    r = client.post(f"/api/avatars/{aid}/photos", json={"photos": [more]}).json()
    assert r["job"]["kind"] == "avatar" and r["avatar"]["state"] == "creating"
    wait(r["job"]["id"])
    a = client.get(f"/api/avatars/{aid}").json()
    assert [x["person"] for x in a["sources"]] == [True, False, True] and a["state"] == "draft" and len(a["refs"]) == 2
    r = client.post(f"/api/avatars/{aid}/photos", json={"photos": [png(), png(), png()]})
    assert r.status_code == 400 and "4 photos of More at most" in r.json()["detail"]  # 2 show them, 3 more would be 5
    r = client.post(f"/api/avatars/{aid}/photos", json={"photos": [png(), png()]}).json()  # the photo of someone else does not count
    wait(r["job"]["id"])
    assert [x["person"] for x in client.get(f"/api/avatars/{aid}").json()["sources"]] == [True, False, True, True, True]
    assert not server._lan_allowed("POST", f"/api/avatars/{aid}/photos")  # this Mac only


def test_detect_needs_a_face_and_a_fresh_detection(monkeypatch):
    empty = png()
    _group_embed(monkeypatch, {empty: ""})
    r = client.post("/api/avatars/detect", json={"photos": [empty]})
    assert r.status_code == 400 and "No face" in r.json()["detail"]
    assert client.post("/api/avatars", json={"name": "X", "detection": "000000000000", "person": "p0"}).status_code == 409


def test_heads_are_cut_out_of_each_photo(monkeypatch, tmp_path):
    photo, other = png(size=(300, 200)), png(size=(300, 200))
    _group_embed(monkeypatch, {photo: "ab", other: "a"})
    monkeypatch.setattr(avatars.models, "is_installed", lambda m: True)
    found = client.post("/api/avatars/detect", json={"photos": [photo, other]}).json()
    a = avatars.from_person("Cut", found["detection"], found["people"][0]["id"])
    asked = []

    def step(engine, model, params, progress, outputs):  # stands in for the queue: BiRefNet leaves nothing opaque
        asked.append((engine, params))
        out = avatars.output_path(SimpleNamespace(id="headsjob"), "png")  # like the engine: the job's first output name
        Image.new("RGBA", (40, 40), (255, 0, 0, 0)).save(out)
        return [out]

    job = SimpleNamespace(id="headsjob", outputs=[])
    files = avatars._heads(a, job, step, lambda *x: None)
    assert all(f.exists() for f in files) and len(files) == 2 and len(job.outputs) == 2 and [e for e, _ in asked] == ["birefnet", "birefnet"]
    assert not any((config.UPLOADS / p["image"]).exists() for _, p in asked)  # the crop uploads are removed
    with Image.open(files[0]) as im:
        assert im.mode == "RGB" and im.size == (768, 768) and im.getpixel((5, 5)) == (214, 214, 214)


def test_several_avatars_in_one_picture(monkeypatch, seen):
    vec = {"A": [1.0, 0.0, 0.0], "B": [0.0, 1.0, 0.0]}
    made = {}
    for n in "AB":
        p = png()
        _group_embed(monkeypatch, {p: n.lower()})
        made[n] = client.post("/api/avatars", json={"name": n, "photos": [p]}).json()["avatar"]
    # the result shows B on the left (larger) and A on the right; each swap is checked to land on its own face
    calls = []

    weak = {k: [0.6 * x + 0.8 * y for x, y in zip(v, [0.0, 0.0, 1.0])] for k, v in vec.items()}  # 0.6 alike: both get locked

    def embed(files, every_face=False):
        return [{"path": str(f), "faces": 2, "embedding": weak["B"], "box": [0, 0, 60, 60],
                 "all": [{"box": [0, 0, 60, 60], "embedding": weak["B"]}, {"box": [100, 0, 140, 40], "embedding": weak["A"]}]} for f in files]

    def swap(sources, target, out, progress, **kw):
        calls.append((sources[0].parent.name, kw.get("position")))
        out.write_bytes(target.read_bytes())

    monkeypatch.setattr(avatars, "embed", embed)
    monkeypatch.setattr(facefusion, "swap", swap)
    job = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {
        "prompt": "A and B play chess", "avatars": [made["A"]["id"], made["B"]["id"]]}}).json()
    done = wait(job["id"])
    assert done["state"] == "done", done["error"]
    _, p = seen[-1]
    assert "Image 1 is A, image 2 is B" in p["prompt"] and "Exactly 2 people" in p["prompt"] and len(p["_refs"]) == 2
    assert calls == [(made["A"]["id"], 1), (made["B"]["id"], 0)]  # A on the second-largest face, B on the largest
    assert done["params"]["identity"] == [{made["A"]["id"]: 0.6, made["B"]["id"]: 0.6}]


def test_a_face_that_already_looks_right_is_not_swapped(monkeypatch):
    calls = []
    monkeypatch.setattr(facefusion, "is_installed", lambda: True)
    monkeypatch.setattr(facefusion, "swap", lambda *a, **kw: calls.append(a))
    monkeypatch.setattr(avatars, "embed", lambda files, every_face=False: [
        {"path": str(f), "faces": 1, "embedding": [1.0, 0.0], "box": [0, 0, 50, 50], "all": [{"box": [0, 0, 50, 50], "embedding": [0.8, 0.6]}]} for f in files])
    a = client.post("/api/avatars", json={"name": "Good", "photos": [png()]}).json()["avatar"]
    done = wait(client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "x", "avatar": a["id"]}}).json()["id"])
    assert done["state"] == "done" and calls == []  # 0.8 alike: left as drawn


def test_photo_edit_with_avatars(monkeypatch, seen):
    a = client.post("/api/avatars", json={"name": "Ana", "photos": [png()]}).json()["avatar"]
    photo = png(size=(400, 300))
    job = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {
        "prompt": "Ana sits on the bench", "edit_image": photo, "avatars": [a["id"]]}}).json()
    assert wait(job["id"])["state"] == "done"
    _, p = seen[-1]
    assert p["_refs"][0].endswith(photo) and "Image 2 is Ana" in p["prompt"] and "In image 1" in p["prompt"]
    assert p["width"] / p["height"] == pytest.approx(4 / 3, rel=0.05)  # the photo's own shape


@pytest.mark.parametrize("extra, status", [
    ({"avatars": []}, 400),
    ({"avatars": ["a", "b", "c", "d"]}, 400),
    ({"avatars": ["000000000000", "000000000000"]}, 400),
    ({"avatars": ["000000000001"], "avatar": "000000000001"}, 400),
    ({"avatars": ["000000000001"]}, 404),
])
def test_rejects_bad_teams(extra, status):
    assert client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "x"} | extra}).status_code == status


def test_swap_with_enhance_runs_on_the_cpu(monkeypatch, tmp_path):
    fake = tmp_path / "ff.sh"
    fake.write_text('#!/bin/sh\necho "$*" >> calls\nwhile [ "$1" != "--output-path" ]; do shift; done; echo ok > "$2"\n')
    fake.chmod(0o755)
    monkeypatch.setattr(facefusion, "PYTHON", fake)
    monkeypatch.setattr(facefusion, "DIR", tmp_path)
    for enhance in (True, False):
        facefusion.swap([tmp_path / "a.png"], tmp_path / "t.mp4", tmp_path / "out.mp4", lambda *a: None, enhance=enhance, log=tmp_path / "log")
    with_enhance, without = (tmp_path / "calls").read_text().splitlines()
    assert "--execution-providers cpu" in with_enhance and "face_enhancer" in with_enhance
    assert "--execution-providers coreml cpu" in without


def test_minors_block_reads_the_avatars_name_and_description_and_the_record_after_a_patch():
    from atelier import safety

    robin = client.post("/api/avatars", json={"name": "Robin", "description": "a teenager with short hair", "photos": [png()]}).json()["avatar"]
    teen = client.post("/api/avatars", json={"name": "teen", "photos": [png()]}).json()["avatar"]
    for params in ({"avatar": robin["id"]}, {"avatars": [teen["id"], robin["id"]]}):
        r = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "nsfw photo", **params}})
        assert r.status_code == 400 and r.json()["detail"] == safety.REFUSAL
    sailor = client.post("/api/avatars", json={"name": "Sam", "photos": [png()]}).json()["avatar"]
    assert client.patch(f"/api/avatars/{sailor['id']}", json={"description": "a teen sailor"}).status_code == 200
    assert client.patch(f"/api/avatars/{sailor['id']}", json={"name": "nsfw"}).status_code == 400
    assert client.get(f"/api/avatars/{sailor['id']}").json()["name"] == "Sam"


def test_parallel_deletes_of_one_avatar_give_one_200_and_404s(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from fastapi.testclient import TestClient

    a = client.post("/api/avatars", json={"name": "Twice", "photos": [png()]}).json()["avatar"]
    real = avatars.delete
    monkeypatch.setattr(avatars, "delete", lambda i: (__import__("time").sleep(0.05), real(i)))  # widen the race
    loose = TestClient(server.app, raise_server_exceptions=False)
    with ThreadPoolExecutor(8) as pool:
        codes = sorted(pool.map(lambda _: loose.delete(f"/api/avatars/{a['id']}").status_code, range(8)))
    assert codes == [200] + [404] * 7


def test_the_record_says_face_lock_did_not_run_without_facefusion():
    a = client.post("/api/avatars", json={"name": "Lock", "photos": [png()]}).json()["avatar"]
    job = client.post("/api/jobs", json={"kind": "image", "model": "qwen-image-2.1", "params": {"prompt": "x", "avatar": a["id"], "face_lock": True}}).json()
    assert wait(job["id"])["params"]["face_lock"] is False  # no FaceFusion in tests


def test_an_avatar_from_an_html_named_picture_is_not_served_as_a_page():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 150, 120)).save(buf, "PNG")
    up = client.put("/api/uploads/p.html", content=buf.getvalue() + b"<html><script>document.title='x'</script></html>").json()["name"]
    a = client.post("/api/avatars", json={"name": "Poly", "photos": [up]}).json()["avatar"]
    assert not a["refs"][0].endswith(".html")
    r = client.get(a["urls"][0])
    assert r.status_code == 200 and "html" not in r.headers["content-type"]
    assert r.headers["content-security-policy"] == "sandbox" and r.headers["x-content-type-options"] == "nosniff"


def test_parallel_patches_with_photos_leave_one_set_of_refs(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from fastapi.testclient import TestClient

    a = client.post("/api/avatars", json={"name": "Race", "photos": [png()]}).json()["avatar"]
    ups = [png() for _ in range(5)]
    real = avatars._portraits
    monkeypatch.setattr(avatars, "_portraits", lambda *x: (__import__("time").sleep(0.02), real(*x))[1])  # widen the race
    loose = TestClient(server.app, raise_server_exceptions=False)
    body = lambda i: {"name": f"R{i}", **({"photos": [ups[i // 4]]} if i % 4 == 0 else {})}
    with ThreadPoolExecutor(10) as pool:
        codes = list(pool.map(lambda i: loose.patch(f"/api/avatars/{a['id']}", json=body(i)).status_code, range(20)))
    assert codes == [200] * 20
    rec = client.get(f"/api/avatars/{a['id']}").json()
    on_disk = sorted(p.name for p in (avatars.DIR / a["id"]).glob("ref-*"))
    assert on_disk == sorted(rec["refs"]) and not list((avatars.DIR / a["id"]).glob("*.tmp"))


def test_face_check_counts_faces_in_an_upload(monkeypatch):
    name = png("face.png")
    monkeypatch.setattr(facefusion, "is_installed", lambda: False)
    assert client.get(f"/api/uploads/{name}/faces").json() == {"checked": False}  # no FaceFusion: no check, cards as before
    calls = []

    def embed(files, every_face=False):
        calls.append(files)
        return [{"path": str(files[0]), "faces": 2, "embedding": [1.0], "box": [10, 12, 40, 50]}]
    monkeypatch.setattr(facefusion, "is_installed", lambda: True)
    monkeypatch.setattr(avatars, "embed", embed)
    want = {"checked": True, "video": False, "faces": 2, "box": [10, 12, 40, 50], "sampled": None}
    assert client.get(f"/api/uploads/{name}/faces").json() == want
    assert client.get(f"/api/uploads/{name}/faces").json() == want and len(calls) == 1  # an upload never changes: checked once
    assert client.get("/api/uploads/nothere.png/faces").status_code == 404
    assert client.get("/api/uploads/..%2Fsettings.json/faces").status_code in (400, 404)
    monkeypatch.setattr(avatars, "embed", lambda files, every_face=False: [])  # the check could not run: say so, keep nothing
    other = png("other.png")
    assert client.get(f"/api/uploads/{other}/faces").json() == {"checked": False}


def test_a_face_check_that_times_out_is_not_checked(monkeypatch):
    def slow(*a, **k):
        raise avatars.subprocess.TimeoutExpired(a[0], k["timeout"])
    monkeypatch.setattr(facefusion, "is_installed", lambda: True)
    monkeypatch.setattr(avatars.subprocess, "run", slow)
    assert client.get(f"/api/uploads/{png('slow.png')}/faces").json() == {"checked": False}  # not a 500


def test_a_video_face_check_counts_frames_with_a_face(monkeypatch):
    name = client.put("/api/uploads/clip.mp4", content=b"not really a video").json()["name"]
    monkeypatch.setattr(facefusion, "is_installed", lambda: True)
    monkeypatch.setattr(avatars, "embed", lambda files, every_face=False: [{"path": str(files[0]), "faces": 6, "sampled": 8, "embedding": [1.0]}])
    assert client.get(f"/api/uploads/{name}/faces").json() == {"checked": True, "video": True, "faces": 6, "box": None, "sampled": 8}


def test_a_face_swap_replaces_the_largest_face_only(monkeypatch, tmp_path):
    seen, real = {}, facefusion.swap
    monkeypatch.setattr(facefusion, "is_installed", lambda: True)
    monkeypatch.setattr(facefusion, "swap", lambda sources, target, out, progress, **kw: seen.update(kw))
    job = SimpleNamespace(id="j1", params={"source": png("s.png"), "target": png("t.png")}, kind="faceswap", created=0)
    facefusion.Engine().run(job, None, lambda *a: None)
    assert seen["every_frame"] is True  # --face-selector-mode one: the largest face, as the Target card says
    _fake_facefusion(monkeypatch, tmp_path, 'echo "$*" > args; while [ "$1" != "--output-path" ]; do shift; done; echo ok > "$2"\n')
    real([tmp_path / "a.png"], tmp_path / "t.png", tmp_path / "o.png", lambda *a: None, enhance=False, log=tmp_path / "log", every_frame=True)
    assert "--face-selector-mode one" in (tmp_path / "args").read_text()
