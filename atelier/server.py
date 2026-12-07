"""HTTP + websocket API the UI talks to. Listens on 127.0.0.1 only: nothing is reachable from the network.

REST
  GET    /api/models                 catalog with install state
  POST   /api/models/{id}/install    start a download / install (or resume a paused one); 507 when the drive lacks the space
  POST   /api/models/{id}/pause      stop a download, keeping its files; /install resumes it
  POST   /api/models/{id}/cancel     stop a download and remove its files (an update keeps the installed weights)
  DELETE /api/models/{id}            remove an installed model's weights from the Mac -> {freed: bytes}; 409 while it is
                                     downloading or a waiting or running job uses it
  POST   /api/models/{id}/reveal     show the model's folder in Finder
  POST   /api/models/{id}/later      hide its "update ready" until the next check
  GET    /api/models/disk            the models drive: {free, total, volume, installed_gb}
  GET    /api/jobs                   all jobs, newest first
  POST   /api/jobs                   {kind, model, params} -> job. An image job with params.edit_image (an upload)
                                     edits that photo: the prompt is the instruction, the rest of the photo is kept.
                                     params.shape "original" (image or video job with params.image): width/height
                                     follow the start image's aspect ratio at the model's default pixel count.
                                     Upscale: kind "upscale", params image + scale (2 or 4). Remove background:
                                     kind "remove_background", model "birefnet", params image -> a transparent PNG.
                                     Extend (outpaint): an image job (Qwen-Image) with params.image (an upload) and
                                     params.extend {"shape": "16:9"|"9:16"|"4:3"|"3:4"|"1:1"|"21:9"|"margin"}; prompt
                                     optional (what the new area shows). The original keeps its pixels and size; up to 3 checked
                                     tries, params.extend_note when none passed (the best one is kept).
                                     Video with params.image: prompt optional (empty: the photo moves naturally;
                                     Camera / Motion chip words alone are the prompt). Video length: params.frames
                                     (seconds × fps + 1, up to 90 s) and params.fps (8-60). Longer than the model's
                                     single_clip_seconds (GET /api/models): one job of joined clips of up to its
                                     clip_seconds (long_video.py), stage
                                     "Clip n of m · …", params.segments = m; Stop or a failed clip keeps the clips
                                     made so far as the result, with params.long_note saying so
  GET    /api/jobs/{id}?wait=SECONDS one job plus "files" (absolute output paths); waits up to SECONDS for it to finish
  GET    /api/jobs/{id}/preview      newest step preview of a running image job, or a video's draft frame (JPEG, 404 until there is one)
  GET    /api/jobs/{id}/poster?index=I  first frame of video output I (JPEG, made on first request for older videos);
                                     a video job's params.duration is its length in seconds
  POST   /api/jobs/{id}/favourite    {on: bool}: marks the run a favourite (params.favourite) or not
  POST   /api/jobs/{id}/use?index=I  copy output I into uploads, to start another job from it -> {"name"}
  POST   /api/jobs/{id}/frame?index=I&at=last|SECONDS  one frame of video output I (the last, or the one shown at
                                     SECONDS) saved into uploads as a PNG, to continue a clip from it -> {"name"}
  POST   /api/jobs/{id}/cancel
  DELETE /api/jobs/{id}?index=I      removes the job and its files (or only output I)
  POST   /api/jobs/{id}/trash        {indices: [I, ...]} moves those outputs of a finished run to the macOS Trash (all of
                                     them: the whole run, job null) -> {undo: token, job}. This Mac only
  POST   /api/jobs/{id}/untrash      {undo: token} puts them back in their places (while the app runs) -> job
  POST   /api/jobs/{id}/reveal       shows the output in Finder
  POST   /api/jobs/{id}/save?index=I save dialog (Downloads first), copies output I (or all of them) there -> {"saved": [paths]}
  POST   /api/save               {ids: [job ids]}: one folder dialog, every file of those runs copied there -> {"saved"}
  GET    /api/queue                  {"waiting": [job ids in the order they will start]} (this copy's queue)
  PUT    /api/queue                  {"waiting": [the same ids, reordered]} -> the new order; 409 when the list is not
                                     exactly the waiting jobs (one started or was added meanwhile). This Mac only
  PUT    /api/uploads/{name}         raw file body -> {"name": stored name}
  GET    /api/uploads/{name}/faces   Face Swap's face check: {checked, video, faces, box, sampled} (FaceFusion's detector;
                                     {"checked": false} without FaceFusion). This Mac only
  POST   /api/samples/{file}         copy an example input (ui/assets/samples, listed in index.json) to uploads -> {"name"}
  GET    /api/system                 monitor snapshot (the sampler's, at most 2 s old)
  GET    /api/prompts                example prompts per screen: yours (<settings folder>/prompts.json) first, then
                                     the built-in atelier/prompts.json -> {image: [...], video: [...], styles: [{label, suffix}],
                                     presets: {image: [...], video: [...]} (yours), video_chips: {camera, motion: [{value,
                                     label, suffix}]} (Video's chips without the helper: the suffix is appended to the
                                     prompt sent, the value kept as params.camera / params.motion), user_file, error}
  POST   /api/prompts/presets        {kind, label, prompt, negative_prompt?, params} saves a preset in your prompts file
                                     (same label: replaced); DELETE /api/prompts/presets?kind=&label= removes one
  GET    /api/prompts/helper         Settings test of the prompt helper (prompt_helper.py): {on, address, local, model,
                                     models, state: ok|no_model|unreachable|timeout|error, message, warnings}. This Mac only
  POST   /api/prompts/enhance        {kind: image|video, prompt, hint?} -> {enhanced, model, ms, address, local, warnings}: the
                                     helper's rewrite, shown beside the owner's prompt (never written over it). hint (video
                                     only): {camera, motion, sound}, each one of prompt_helper.HINTS or null. Errors
                                     {detail, state}: 409 off / no_model, 502 unreachable / empty / error, 504 timeout,
                                     400 or 422 blocked. warnings: remote address, low memory. This Mac only
  GET|PUT /api/settings              {values, choices, paths, restart_needed, restart_pending, can_pick_folder}
  GET    /api/storage                {models, data}: each folder's drive, folders, free / total, custom, missing drive;
                                     data.used = bytes of results (the data folder without the models folder)
  POST   /api/pick-folder            native folder dialog (app window only) -> {"path"}
  POST   /api/open/{models|data|logs|outputs|prompts|settings} reveal a folder (or your prompts or settings file) in Finder
  POST   /api/restart                re-exec the app (applies folder / port changes)
  POST   /api/engines/unload         free all loaded model weights
  POST   /api/engines/{name}/unload  free one engine's weights (409 while it runs a job, 404 if not loaded)
  GET    /api/hf, POST /api/hf/login {token}, POST /api/hf/logout   Hugging Face account for gated models
  GET    /api/updates                {app: release status, models: new weights + new publisher releases}
  POST   /api/updates/check          check both now
  POST   /api/updates/apply          update the app to the latest release, then restart
  GET    /api/crash                  what was running when the app last died (null if it ended cleanly or was dismissed)
  POST   /api/crash/dismiss          hide that notice
  GET    /api/info                   {name, version, key_required}: what a phone shows before it connects
  GET    /api/avatars                newest first; each {id, name, description, state (creating|ready|error), refs, urls,
                                     job, error, has_embedding}. Pictures at /avatars/<id>/<file>. See docs/AVATARS.md
  POST   /api/avatars                {name, description, model?, seed?} draws the references (a job of kind "avatar") ->
                                     {avatar, job}; or {name, photos: [upload names]} uses your photos as they are -> {avatar}
  GET    /api/avatars/{id}
  PATCH  /api/avatars/{id}           {name?, description?, photos?: [upload names] (replaces the references)}
  POST   /api/avatars/{id}/draw      {description?, model?, seed?}: draw the references again -> {avatar, job}
  POST   /api/avatars/{id}/photos    {photos: [upload names]}: more photos of a photo avatar's person; cut out again
                                     from all of them -> {avatar, job} (Mac only)
  DELETE /api/avatars/{id}           the avatar and its pictures (results made with it stay)
                                     Using one: an image or video job with params.avatar (id); params.face_lock (default
                                     true) runs FaceFusion over the result; the job's params.identity gets each result's score
For agents: the running server's address is in <settings folder>/server.json; `atelier-mcp` wraps this API as MCP tools.
Other devices (Settings → Network, off by default) reach only the routes in _lan_allowed, with the access key if set.
Requests from a web page of another origin are refused, so a website cannot drive the local API.
Websocket
  /api/events                        on connect {"type": "history"} and {"type": "jobs", "items": [every job]}; then
                                     {"type": "job", "job": {...}} on every change, {"type": "deleted", "id"} when a job
                                     is deleted, and {"type": "system", ..., downloading} every second
Static
  /outputs/..., /uploads/..., and the UI at /
"""

import asyncio
import json
import hmac
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from urllib.parse import parse_qs
from fastapi.staticfiles import StaticFiles
from huggingface_hub import login, logout, whoami

from . import avatars, config, crashlog, engines, long_video, models, monitor, network, posters, prompt_helper, safety, updates
from .engines import facefusion, outpaint
from .jobs import Queue

UI = Path(__file__).parent / "ui"
MAX_UPLOAD = 4 * 2**30  # 4 GB: long source videos for face swap

app = FastAPI(title=config.DISPLAY_NAME)
queue = Queue()
listen_port = None  # set by app.py
LOOPBACK = {"127.0.0.1", "::1", "testclient"}


def _lan_allowed(method: str, path: str) -> bool:
    """What another device may do: generate, watch, list, open, delete results. Never settings, updates or the Mac."""
    if any(seg in (".", "..") for seg in path.split("/")):  # /brand/../index.html: StaticFiles would resolve it past the prefix
        return False
    if method == "GET" and (path in ("/api/info", "/api/models", "/api/system", "/api/jobs", "/api/prompts", "/api/avatars") or path.startswith(("/api/jobs/", "/api/avatars/", "/outputs/", "/uploads/", "/avatars/", "/assets/samples/", "/brand/"))):
        return True
    return (
        (method == "POST" and (path in ("/api/jobs", "/api/avatars") or (path.startswith("/api/jobs/") and path.endswith(("/cancel", "/use", "/frame")))
                               or (path.startswith("/api/avatars/") and path.endswith(("/draw", "/accept", "/detect")))))
        or (method in ("PATCH", "DELETE") and path.startswith("/api/avatars/"))
        or (method == "DELETE" and path.startswith("/api/jobs/"))
        or (method == "PUT" and path.startswith("/api/uploads/"))
        or (method == "POST" and path.startswith("/api/samples/"))
        or (method == "WS" and path == "/api/events")
    )


class LanGuard:
    """Requests from other devices: only when sharing is on, only _lan_allowed routes, with the access key if one is set."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket") and (scope.get("client") or ("",))[0] not in LOOPBACK:
            s = config.settings()
            method = "WS" if scope["type"] == "websocket" else scope["method"]
            if not s["share_on_network"] or not _lan_allowed(method, scope["path"]):
                return await self._deny(scope, receive, send, 403, "not available over the network")
            if s["access_key"] and scope["path"] != "/api/info" and not self._key_ok(scope, s["access_key"]):
                return await self._deny(scope, receive, send, 401, "access key required")
        await self.app(scope, receive, send)

    @staticmethod
    def _key_ok(scope, key: str) -> bool:
        auth = dict(scope.get("headers") or []).get(b"authorization", b"")  # bytes as sent: a non-ASCII key arrives as UTF-8
        given = auth.removeprefix(b"Bearer ").strip() or (parse_qs(scope.get("query_string", b"").decode()).get("key") or [""])[0].encode()
        return hmac.compare_digest(given, key.encode())

    @staticmethod
    async def _deny(scope, receive, send, status, detail):
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        await JSONResponse({"detail": detail}, status_code=status)(scope, receive, send)


app.add_middleware(LanGuard)


async def _body(request: Request, empty_ok: bool = False) -> dict:
    """The request's JSON object, or 400 (bad JSON, not an object): never a 500 from a client's typo."""
    raw = await request.body()
    if empty_ok and not raw.strip():
        return {}
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):  # RecursionError: thousands of nested [ [
        raise HTTPException(400, "body: a JSON object") from None
    if not isinstance(body, dict):
        raise HTTPException(400, "body: a JSON object")
    return body


async def _json(request: Request) -> dict:
    """_body() for a route that takes the body as an argument: FastAPI's own 422 for a bad body could turn into a 500
    (it echoes the input, which JSON cannot hold for 1e400 or deep nesting)."""
    return await _body(request)


@app.get("/api/crash")
def get_crash():
    return crashlog.last_crash()


@app.post("/api/crash/dismiss")
def dismiss_crash():
    crashlog.dismiss()
    return {"ok": True}


@app.get("/api/info")
def info():
    return {"name": config.DISPLAY_NAME, "brand": config.BRAND, "features": config.FEATURES, "version": updates.current(),
            "key_required": bool(config.settings()["access_key"])}


@app.middleware("http")
async def _same_origin_only(request: Request, call_next):
    """Browsers send Origin; agents and scripts don't. Refuse other sites' pages so they cannot start jobs here."""
    origin = request.headers.get("origin")
    if origin and origin != f"http://{request.headers.get('host')}":
        return JSONResponse({"detail": "cross-origin requests are not allowed"}, status_code=403)
    return await call_next(request)


@app.middleware("http")
async def _revalidate_ui(request: Request, call_next):
    """UI files change with every update: make WebKit revalidate them (cheap 304s) instead of serving a stale app."""
    response = await call_next(request)
    if not request.url.path.startswith(("/outputs/", "/uploads/", "/avatars/")):
        response.headers["Cache-Control"] = "no-cache"
    if request.url.path.startswith(("/uploads/", "/avatars/")):  # any extension is kept: an uploaded .html or .svg must never run as this app
        response.headers["Content-Security-Policy"] = "sandbox"
        response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.get("/api/models")
def list_models():
    return [models.status(m) for m in models.CATALOG]


@app.get("/api/models/disk")
def models_disk():
    return models.disk()


@app.post("/api/models/{model_id}/install")
def install_model(model_id: str):
    model = _model(model_id)
    if not models.is_installed(model) and (need := models.missing_bytes(model)) > (free := models.disk()["free"]):
        raise HTTPException(507, models.disk_full_text(free, need))
    models.start_download(model)
    return models.status(model)


@app.post("/api/models/{model_id}/pause")
def pause_model(model_id: str):
    return _stop_download(model_id, cancel=False)


@app.post("/api/models/{model_id}/cancel")
def cancel_model(model_id: str):
    return _stop_download(model_id, cancel=True)


def _stop_download(model_id: str, cancel: bool):
    model = _model(model_id)
    try:
        models.stop_download(model, cancel)
    except ValueError as e:
        raise HTTPException(409, str(e))
    return models.status(model)


@app.delete("/api/models/{model_id}")
def remove_model(model_id: str):
    model = _model(model_id)
    if any(j.state in ("queued", "running") and model_id in (j.model, j.params.get("image_model")) for j in list(queue.jobs.values())):
        raise HTTPException(409, f"{model.name} is in use by a waiting or running job; let it finish or stop it first")
    if not any(j.state == "running" for j in list(queue.jobs.values())):
        engines.unload_all()  # its weights leave memory before they leave the disk
    try:
        freed = models.remove(model)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"freed": freed, "model": models.status(model)}


@app.post("/api/models/{model_id}/reveal")
def reveal_model(model_id: str):
    model = _model(model_id)
    folder = models.repo_dir(model)
    subprocess.run(["open", str(folder)] if folder.exists() else ["open", str(config.MODELS)])
    return {"ok": True}


@app.post("/api/models/{model_id}/later")
def later_model(model_id: str):
    model = _model(model_id)
    models.later(model)
    return models.status(model)


@app.get("/api/jobs")
def list_jobs():
    return sorted((asdict(j) for j in queue.jobs.values()), key=lambda j: j["created"], reverse=True)


@app.post("/api/jobs")
async def create_job(request: Request):
    # the checks touch the disk, which a model load can keep busy for minutes: off the event loop, so the window's
    # live updates and every other request keep flowing meanwhile
    try:
        body = await request.json()
    except (ValueError, RecursionError):  # RecursionError: thousands of nested [ [
        raise HTTPException(400, "body: JSON") from None
    return await asyncio.to_thread(_create_job, body)


_NUMBERS = {"steps": (1, 150), "count": (1, 8), "width": (64, 8192), "height": (64, 8192), "seed": (0, 2**63 - 1),
            "guidance": (0, 30), "strength": (0, 1)}  # the job params engines read as numbers; Image's Steps slider stops at 80


def _create_job(body: dict) -> dict:
    if not isinstance(body, dict) or not isinstance(params := body.get("params") or {}, dict):
        raise HTTPException(400, "body: {kind, model, params} with params an object")
    if body.get("kind") == "faceswap" and not config.FEATURES.get("face_swap"):
        raise HTTPException(403, "Face swap is turned off in this build")
    if not isinstance(params.get("prompt", ""), str):
        raise HTTPException(400, "prompt: text")
    if not isinstance(sp := params.get("scene_prompts") or [], list) or not all(isinstance(t, str) for t in sp):
        raise HTTPException(400, "scene_prompts: a list of texts")  # a string was read letter by letter by the safety check
    if any(str(k).startswith("_") for k in params):  # _refs etc. are set by avatars.py only
        raise HTTPException(400, "params: unknown key")
    for key, (lo, hi) in _NUMBERS.items():  # here, not after the model has loaded for minutes
        v = params.get(key)
        if v is None or (key == "seed" and v in ("", -1)):
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or (key not in ("guidance", "strength") and v != int(v)):
            raise HTTPException(400, f"{key}: a {'number' if key in ('guidance', 'strength') else 'whole number'} from {lo} to {hi}")
    if body.get("kind") == "avatar":
        raise HTTPException(400, "avatars are made with POST /api/avatars")
    if params.get("avatar") is not None or params.get("avatars") is not None:
        if params.get("avatar") is not None and params.get("avatars") is not None:
            raise HTTPException(400, "avatar or avatars, not both")
        ids = params["avatars"] if params.get("avatars") is not None else [params["avatar"]]
        if not isinstance(ids, list) or not 1 <= len(ids) <= avatars.MAX_TEAM or len(set(map(str, ids))) != len(ids):
            raise HTTPException(400, f"avatars: 1 to {avatars.MAX_TEAM} different avatar ids")
        if body.get("kind") not in ("image", "video") or params.get("extend"):
            raise HTTPException(400, "avatars: for image and video jobs, without extend")
        if params.get("image") and body.get("kind") == "image":
            raise HTTPException(400, "avatars: not with image to image (a photo to edit goes in edit_image)")
        team = [_avatar(i) for i in ids]
        for a in team:
            if a["state"] != "ready" or not a["refs"]:
                raise HTTPException(409, f"{a['name']} is not ready yet")
        if safety.blocked(params.get("prompt"), *(t for a in team for t in (a["name"], a["description"]))):  # the model gets them together
            raise HTTPException(400, safety.REFUSAL)
        if body.get("kind") == "video" and not params.get("image"):
            try:
                avatars.start_model(params)
            except RuntimeError as e:
                raise HTTPException(409, str(e))
    for key in ("image", "edit_image", "source", "target"):  # uploaded files must exist in the uploads folder
        if params.get(key) and not isinstance(params[key], str):
            raise HTTPException(400, f"{key}: an upload name")
        if params.get(key) and not _upload(params[key]).exists():
            raise HTTPException(400, f"{key}: upload not found")
    if params.get("edit_image") and (params.get("image") or body.get("kind") != "image"):
        raise HTTPException(400, "edit_image is for image jobs, without image")
    if params.get("extend") is not None:
        _check_extend(body.get("kind"), params)
    elif body.get("kind") in ("image", "video") and not str(params.get("prompt", "")).strip() and not (body.get("kind") == "video" and params.get("image")):
        raise HTTPException(400, "prompt is required" + (" (or a start image: params.image)" if body.get("kind") == "video" else ""))
    if body.get("kind") == "video" and (params.get("frames") is not None or params.get("fps") is not None):
        frames, fps = params.get("frames", 121), params.get("fps", 24)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (frames, fps)) or not 8 <= fps <= 60 or frames != int(frames) \
                or not 9 <= frames <= long_video.LONGEST_SECONDS * fps + 1:
            raise HTTPException(400, f"frames: a whole number from 9 to {long_video.LONGEST_SECONDS} s × fps + 1; fps: 8 to 60")
    if body.get("kind") == "upscale" and (not params.get("image") or params.get("scale", 2) not in (2, 4)):
        raise HTTPException(400, "upscale needs an image and scale 2 or 4")
    if body.get("kind") == "faceswap" and not (params.get("source") and params.get("target")):
        raise HTTPException(400, "faceswap needs a source (the face) and a target")
    if body.get("kind") == "remove_background" and not params.get("image"):
        raise HTTPException(400, "remove_background needs an image")
    model = _model(body.get("model", ""))
    if not models.is_installed(model):
        raise HTTPException(409, f"{model.name} is not installed yet")
    if params.get("shape") not in (None, "original"):
        raise HTTPException(400, 'shape: "original" or none')
    if params.get("shape") == "original":  # follow the start image's aspect ratio at the model's usual pixel count
        if not params.get("image") or model.engine not in engines.GRID:
            raise HTTPException(400, 'shape "original" needs a start image (params.image)')
        d = model.defaults
        params["width"], params["height"] = engines.fit(_aspect(_upload(params["image"])), d["width"] * d["height"], model.engine)
    try:
        return asdict(queue.submit(body.get("kind"), model.id, params))
    except ValueError as e:
        raise HTTPException(400, str(e))


def _check_extend(kind, params: dict) -> None:
    ext = params["extend"]
    if kind != "image" or not params.get("image") or params.get("edit_image"):
        raise HTTPException(400, "extend is for image jobs with params.image, without edit_image")
    if not isinstance(ext, dict) or set(ext) != {"shape"} or ext["shape"] not in outpaint.CHOICES:
        raise HTTPException(400, f"extend: {{\"shape\": one of {', '.join(outpaint.CHOICES)}}}")
    try:
        outpaint.canvas(round(_aspect(_upload(params["image"])) * 4096), 4096, ext["shape"])
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str, request: Request, wait: float = 0):
    end = time.time() + min(max(wait, 0), 600)
    while (job := queue.jobs.get(job_id)) and job.state in ("queued", "running") and time.time() < end:
        await asyncio.sleep(0.25)
    if not job:
        raise HTTPException(404, "no such job")
    return _here_only(request, asdict(job) | {"files": [str(config.OUTPUTS / rel) for rel in job.outputs]})


@app.get("/api/jobs/{job_id}/preview")
def job_preview(job_id: str):
    if not (data := engines.PREVIEWS.get(job_id)):
        raise HTTPException(404, "no preview yet")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{job_id}/poster")
def job_poster(job_id: str, index: int = 0):
    job = queue.jobs.get(job_id)
    if not job or not 0 <= index < len(job.outputs) or not job.outputs[index].lower().endswith(posters.VIDEO):
        raise HTTPException(404)
    try:
        poster, seconds = posters.make(config.OUTPUTS / job.outputs[index])
    except Exception:
        raise HTTPException(404, "no poster: the video cannot be read") from None
    if index == 0 and seconds and job.params.get("duration") is None:  # a video made before posters: its length too
        job.params["duration"] = seconds
        queue.update(job)
    return FileResponse(poster, media_type="image/jpeg")


@app.post("/api/jobs/{job_id}/favourite")
async def favourite_job(job_id: str, request: Request):
    job = queue.jobs.get(job_id)
    if not job:
        raise HTTPException(404)
    try:
        body = await request.json()
    except (ValueError, RecursionError):
        body = None
    if not isinstance(body, dict) or not isinstance(body.get("on"), bool):
        raise HTTPException(400, "body: {on: true|false}")
    if body["on"]:
        job.params["favourite"] = True
    else:
        job.params.pop("favourite", None)
    await asyncio.to_thread(queue.update, job)
    return asdict(job)


@app.post("/api/jobs/{job_id}/use")
def use_result(job_id: str, index: int = 0):
    """A result becomes an ordinary upload (video start image, image to refine, face swap target): jobs only read uploads."""
    job = queue.jobs.get(job_id)
    if not job or not 0 <= index < len(job.outputs):
        raise HTTPException(404)
    src = config.OUTPUTS / job.outputs[index]
    if not src.is_file():
        raise HTTPException(404, f"{src.name} is no longer in the results folder")
    stored = f"{uuid.uuid4().hex[:12]}{src.suffix.lower()}"
    shutil.copy(src, config.UPLOADS / stored)
    return {"name": stored}


@app.post("/api/jobs/{job_id}/frame")
def frame_of_result(job_id: str, index: int = 0, at: str = "last"):
    """A frame of a video result becomes an upload (Video's Continue clip / Use this frame as start image)."""
    job = queue.jobs.get(job_id)
    if not job or not 0 <= index < len(job.outputs) or not job.outputs[index].lower().endswith(posters.VIDEO):
        raise HTTPException(404)
    try:
        seconds = None if at == "last" else float(at)
    except ValueError:
        seconds = -1.0
    if seconds is not None and not (math.isfinite(seconds) and seconds >= 0):
        raise HTTPException(400, 'at: "last" or the time in seconds')
    src = config.OUTPUTS / job.outputs[index]
    if not src.is_file():
        raise HTTPException(404, f"{src.name} is no longer in the results folder")
    try:
        img = posters.frame(src, seconds)
    except Exception:
        raise HTTPException(404, "no frame: the video cannot be read") from None
    stored = f"{uuid.uuid4().hex[:12]}.png"
    img.save(config.UPLOADS / stored)
    return {"name": stored}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    queue.cancel(job_id)
    return {"ok": True}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str, index: int | None = None):
    job = queue.jobs.get(job_id)
    if index is not None and not (job and 0 <= index < len(job.outputs)):
        raise HTTPException(404)
    queue.delete(job_id, index)
    return {"ok": True}


@app.get("/api/queue")
def get_queue():
    return {"waiting": queue.waiting()}


@app.put("/api/queue")
def reorder_queue(body: dict = Depends(_json)):
    """The queue drawer's drag to reorder: {"waiting": [every waiting job id, in the new order]}."""
    ids = body.get("waiting")
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise HTTPException(400, "waiting: a list of job ids")
    try:
        return {"waiting": queue.reorder(ids)}
    except ValueError as e:
        raise HTTPException(409, str(e)) from None


@app.post("/api/jobs/{job_id}/trash")
def trash_outputs(job_id: str, body: dict = Depends(_json)):
    """Move to Trash (result toolbars, Compare's "Delete the other n"): outputs `indices` go to the Trash, the run keeps
    the rest; every output: the whole run goes ("job": null). Undo with /untrash."""
    indices = body.get("indices")
    if not isinstance(indices, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in indices):
        raise HTTPException(400, "indices: a list of output numbers")
    try:
        undo = queue.trash(job_id, indices)
        return {"undo": undo, "job": asdict(queue.jobs[job_id]) if job_id in queue.jobs else None}
    except KeyError:
        raise HTTPException(404, "no such job") from None
    except ValueError as e:
        raise HTTPException(409 if "still going" in str(e) else 400, str(e)) from None
    except OSError as e:
        raise HTTPException(500, str(e)) from None


@app.post("/api/jobs/{job_id}/untrash")
def untrash_outputs(job_id: str, body: dict = Depends(_json)):
    token = body.get("undo")
    if not isinstance(token, str) or queue._undo.get(token, ("",))[0] != job_id:
        raise HTTPException(404, "nothing to undo")
    try:
        return asdict(queue.restore(token))
    except KeyError:  # used already, or the run was deleted since
        raise HTTPException(404, "nothing to undo") from None
    except FileNotFoundError as e:
        raise HTTPException(410, f"{e}; it may have been emptied") from None


@app.post("/api/jobs/{job_id}/reveal")
def reveal_job(job_id: str):
    job = queue.jobs.get(job_id)
    if not job or not job.outputs:
        raise HTTPException(404)
    subprocess.run(["open", "-R", str(config.OUTPUTS / job.outputs[0])])
    return {"ok": True}


@app.post("/api/jobs/{job_id}/save")
async def save_job(job_id: str, index: int | None = None):
    job = queue.jobs.get(job_id)
    if not job or not job.outputs or (index is not None and not 0 <= index < len(job.outputs)):
        raise HTTPException(404)
    if save_dialog is None:
        raise HTTPException(501, "the save dialog is only in the app window")
    return await _save_files([config.OUTPUTS / rel for rel in (job.outputs if index is None else [job.outputs[index]])])


@app.post("/api/save")
async def save_jobs(body: dict = Depends(_json)):
    """The Gallery's bulk Download: every file of runs `ids` into one folder the user picks."""
    ids = body.get("ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
        raise HTTPException(400, "ids: a list of job ids")
    jobs = [queue.jobs.get(i) for i in dict.fromkeys(ids)]
    if not all(j and j.outputs for j in jobs):
        raise HTTPException(404, "no such result")
    if save_dialog is None:
        raise HTTPException(501, "the save dialog is only in the app window")
    return await _save_files([config.OUTPUTS / rel for j in jobs for rel in j.outputs])


async def _save_files(files: list[Path]) -> dict:
    picked = await asyncio.to_thread(save_dialog, f"{config.BRAND['short_name']}-{files[0].name}" if len(files) == 1 else None)
    if not picked:
        return {"saved": []}
    if len(files) == 1:  # the save panel already asked before replacing a file
        targets = [Path(picked)]
    else:  # several results: into the chosen folder, never over an existing file
        targets = []
        for f in files:
            t, n = Path(picked) / f"{config.BRAND['short_name']}-{f.name}", 1
            while t.exists() or t in targets:
                t, n = Path(picked) / f"{config.BRAND['short_name']}-{f.stem}-{n}{f.suffix}", n + 1
            targets.append(t)
    for f, t in zip(files, targets):
        shutil.copy2(f, t)
    return {"saved": [str(t) for t in targets]}


SAMPLES = UI / "assets/samples"


@app.post("/api/samples/{name}")
def use_sample(name: str):
    """An example input becomes an ordinary upload, so jobs only ever read from uploads/."""
    if name not in {p.name for p in SAMPLES.glob("*.jpg")}:
        raise HTTPException(404, "no such example")
    stored = f"{uuid.uuid4().hex[:12]}.jpg"
    shutil.copy(SAMPLES / name, config.UPLOADS / stored)
    return {"name": stored}


@app.put("/api/uploads/{name}")
async def upload(name: str, request: Request):
    suffix = Path(name).suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,5}", suffix):
        raise HTTPException(400, "file needs an extension")
    stored = f"{uuid.uuid4().hex[:12]}{suffix}"
    size, buf = 0, bytearray()
    f = await asyncio.to_thread(open, config.UPLOADS / stored, "wb")  # disk work off the event loop (see create_job)
    try:
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_UPLOAD:
                raise HTTPException(413, "file too large")
            buf += chunk
            if len(buf) >= 8 << 20:
                await asyncio.to_thread(f.write, bytes(buf))
                buf.clear()
        await asyncio.to_thread(f.write, bytes(buf))
    except BaseException:
        f.close()
        (config.UPLOADS / stored).unlink(missing_ok=True)
        raise
    f.close()
    if suffix in (".heic", ".heif"):  # iPhone photos: Pillow (start-image shape, video, refine, upscale) cannot read them
        stored = await asyncio.to_thread(_heic_to_png, config.UPLOADS / stored)
    return {"name": stored}


_FACES: dict[str, dict] = {}  # upload name -> its face check (uploads never change)


@app.get("/api/uploads/{name}/faces")
async def upload_faces(name: str):
    """Face Swap's check before a swap: the faces FaceFusion's own detector finds in an upload (engines/face_embed.py).
    {checked, video, faces, box, sampled}: a picture's face count and the largest face's [x1, y1, x2, y2]; a video's frames
    with a face out of `sampled`. {"checked": false} without FaceFusion (or when the check could not run)."""
    path = _upload(name)
    if not path.is_file():
        raise HTTPException(404, "upload not found")
    if name not in _FACES:
        if not facefusion.is_installed():
            return {"checked": False}
        found = await asyncio.to_thread(avatars.embed, [path])  # FaceFusion's Python: a few seconds to start, ~0.1 s a face
        if not found:
            return {"checked": False}
        e, video = found[0], path.suffix.lower() in facefusion.VIDEO_SUFFIXES
        _FACES[name] = {"checked": True, "video": video, "faces": int(e.get("faces") or 0), "box": None if video else e.get("box"),
                        "sampled": e.get("sampled") if video else None}
    return _FACES[name]


def _heic_to_png(path: Path) -> str:
    png = path.with_suffix(".png")
    done = subprocess.run(["sips", "-s", "format", "png", str(path), "--out", str(png)], capture_output=True, timeout=120)
    path.unlink(missing_ok=True)
    if done.returncode or not png.exists():
        raise HTTPException(400, "This photo could not be read. Try a JPEG or PNG.")
    return png.name


def _avatar(avatar_id) -> dict:
    try:
        a = avatars.get(str(avatar_id))
    except KeyError:
        raise HTTPException(404, "no such avatar") from None
    job = queue.jobs.get(a.get("job") or "")
    if a["state"] == "creating" and (not job or job.state in ("cancelled", "error")):  # its job never ran or was stopped
        settled = "error" if not a["refs"] else "draft" if a.get("source") == "photos" else "ready"
        a = avatars.update(a["id"], state=settled, error=job.error if job and job.error else "Stopped before it finished.")
    return a


def _photos(names) -> list[Path]:
    if not isinstance(names, list) or not 1 <= len(names) <= avatars.MAX_REFS or not all(isinstance(n, str) for n in names):
        raise HTTPException(400, f"photos: 1 to {avatars.MAX_REFS} upload names")
    paths = [_upload(n) for n in names]
    for p in paths:
        if not p.exists():
            raise HTTPException(400, "photos: upload not found")
        _aspect(p)  # 400 unless it is a picture
    return paths


def _name(body: dict, required: bool = True) -> str | None:
    name = str(body.get("name") or "").strip()[:60]
    if required and not name:
        raise HTTPException(400, "name is required")
    return name or None


def _draw(a: dict, body: dict) -> dict:
    """Queue the job that draws an avatar's references from its description."""
    model = _model(body.get("model") or next((m for m in ("qwen-image-2.1", "qwen-image-2.1-turbo") if models.is_installed(models.BY_ID[m])), "qwen-image-2.1"))
    if model.kind != "image" or not models.is_installed(model):
        raise HTTPException(409, f"{model.name} is not installed yet")
    try:
        job = queue.submit("avatar", model.id, {"avatar": a["id"], "description": a["description"], "seed": body.get("seed"), "prompt": a["name"]})
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"avatar": avatars.public(avatars.update(a["id"], state="creating", job=job.id, error=None)), "job": asdict(job)}


@app.get("/api/avatars")
def list_avatars(request: Request):
    for a in avatars.listing():
        if a["state"] == "creating":
            _avatar(a["id"])  # settles one whose job was stopped
        elif not a.get("checked"):
            avatars.check_old(avatars.get(a["id"]))  # saved before faces were counted: once per avatar
    return _here_only(request, avatars.listing())


@app.get("/api/avatars/{avatar_id}")
def get_avatar(avatar_id: str, request: Request):
    return _here_only(request, avatars.public(_avatar(avatar_id)))


@app.post("/api/avatars")
async def create_avatar(request: Request):
    return _here_only(request, await asyncio.to_thread(_create_avatar, await _body(request)))


def _photos_allowed():
    if not config.FEATURES.get("avatar_photos", True):  # a missing switch is on (brand/features.json)
        raise HTTPException(403, "Avatars from photos are turned off in this build")


def _create_avatar(body: dict) -> dict:
    name, description = _name(body), str(body.get("description") or "").strip()[:2000]
    if body.get("detection") or body.get("photos"):
        _photos_allowed()
    if safety.blocked(name, description):
        raise HTTPException(400, safety.REFUSAL)
    if body.get("detection"):  # one person picked from photos (POST /api/avatars/detect): a draft drawn from them
        try:
            a = avatars.from_person(name, str(body["detection"]), str(body.get("person") or ""))
        except KeyError:
            raise HTTPException(409, "That photo check expired. Add the photos again.") from None
        try:
            return _draw(a, body)
        except HTTPException:
            avatars.delete(a["id"])
            raise
    if body.get("photos"):
        try:
            return {"avatar": avatars.public(avatars.create(name, description, _photos(body["photos"])))}
        except ValueError as e:  # not exactly one face in a photo
            raise HTTPException(400, str(e)) from None
    if not description:
        raise HTTPException(400, "describe the person, or give photos")
    model_ok = body.get("model") is None or (isinstance(body["model"], str) and body["model"] in models.BY_ID and models.BY_ID[body["model"]].kind == "image")
    if not model_ok:
        raise HTTPException(400, "model: an image model")
    a = avatars.create(name, description)
    try:
        return _draw(a, body)
    except HTTPException:
        avatars.delete(a["id"])
        raise


@app.post("/api/avatars/detect")
async def detect_people(request: Request):
    return _here_only(request, await asyncio.to_thread(_detect_people, await _body(request)))


def _detect_people(body: dict) -> dict:
    _photos_allowed()
    try:
        return avatars.detect(_photos(body.get("photos")))
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


@app.post("/api/avatars/{avatar_id}/accept")
def accept_avatar(avatar_id: str, request: Request):
    _avatar(avatar_id)
    try:
        return _here_only(request, avatars.public(avatars.accept(avatar_id)))
    except ValueError as e:
        raise HTTPException(409, str(e)) from None


@app.patch("/api/avatars/{avatar_id}")
async def patch_avatar(avatar_id: str, request: Request):
    return _here_only(request, await asyncio.to_thread(_patch_avatar, avatar_id, await _body(request)))


def _patch_avatar(avatar_id: str, body: dict) -> dict:
    a = _avatar(avatar_id)
    if a["state"] == "creating":
        raise HTTPException(409, "still being drawn; wait or cancel its job")
    if body.get("photos") is not None:
        _photos_allowed()
    photos = _photos(body["photos"]) if body.get("photos") is not None else None
    try:
        found = avatars.one_face(photos) if photos else None  # before anything changes
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    desc = body.get("description")
    if safety.blocked(body.get("name") or a["name"], a["description"] if desc is None else desc):  # the record as it will be
        raise HTTPException(400, safety.REFUSAL)
    with avatars._lock:  # read, replace the refs and save as one: parallel PATCHes left orphan refs and lost updates
        a = avatars.update(avatar_id, name=_name(body, required=False), description=None if desc is None else str(desc).strip()[:2000])
        if photos:
            a = avatars.set_refs(a, photos, found)
    return avatars.public(a)


@app.post("/api/avatars/{avatar_id}/draw")
async def draw_avatar(avatar_id: str, request: Request):
    body = await _body(request, empty_ok=True)
    a = _avatar(avatar_id)
    if a["state"] == "creating":
        raise HTTPException(409, "already being drawn")
    if body.get("description"):
        if safety.blocked(a["name"], body["description"]):
            raise HTTPException(400, safety.REFUSAL)
        a = avatars.update(avatar_id, description=str(body["description"]).strip()[:2000])
    if not a["description"] and a.get("source") != "photos":  # one from photos is drawn from them again
        raise HTTPException(400, "describe the person first")
    return _here_only(request, _draw(a, body))


@app.post("/api/avatars/{avatar_id}/photos")
async def add_avatar_photos(avatar_id: str, request: Request):
    """{photos: [upload names]}: more photos of a photo avatar's person; their head is cut out again from all of them."""
    body = await _body(request)
    return _here_only(request, await asyncio.to_thread(_add_photos, avatar_id, body))


def _add_photos(avatar_id: str, body: dict) -> dict:
    _photos_allowed()
    a = _avatar(avatar_id)
    if a["state"] == "creating":
        raise HTTPException(409, "already being drawn")
    try:
        a = avatars.add_photos(a["id"], _photos(body.get("photos")))
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    return _draw(a, body)


_deleting = threading.Lock()  # check and delete in one go: parallel deletes of one avatar get one 200, then 404s


@app.delete("/api/avatars/{avatar_id}")
def delete_avatar(avatar_id: str):
    with _deleting:
        a = _avatar(avatar_id)
        if any(j.state in ("queued", "running") and a["id"] in avatars.team(j.params) for j in queue.jobs.values()):
            raise HTTPException(409, "a job is using this avatar; cancel it or wait")
        avatars.delete(a["id"])
    return {"ok": True}


@app.get("/api/system")
def system(request: Request):
    # the sampler's snapshot of the last second: one ioreg call per second however many devices ask (it took
    # up to 1.4 s each while a model loaded)
    if history and time.time() - history[-1]["at"] < 3:  # the sampler takes up to ~1.5 s plus its 1 s sleep
        return _here_only(request, {k: v for k, v in history[-1].items() if k not in ("type", "at")})
    return _here_only(request, monitor.snapshot())


_STARTED_WITH = config.settings()  # restart-only settings take effect from these values until the app restarts
pick_folder = None  # set by app.py in window mode: () -> str | None, the native folder dialog
save_dialog = None  # set by app.py in window mode: (file name | None for a folder) -> chosen path | None


def _settings_payload():
    values = config.settings()
    return {
        "values": values,
        "choices": config.CHOICES,
        "paths": config.paths(),
        "restart_needed": any(values[k] != _STARTED_WITH[k] for k in config.RESTART_KEYS),
        "restart_pending": sorted(k for k in config.RESTART_KEYS if values[k] != _STARTED_WITH[k]),  # notice under each row
        "tier": config.TIER,
        "parallel": config.parallel_estimate(),
        "overridden": config.overridden(),
        "can_pick_folder": pick_folder is not None,
        "can_save": save_dialog is not None,
        "helper_local": prompt_helper.is_local(values["prompt_helper_url"]),  # this Mac's own LAN address counts
        "network": {"sharing": _STARTED_WITH["share_on_network"], "url": network.local_url(listen_port) if listen_port else None,
                    "port": listen_port},  # the port in use (also with port 0 = automatic)
    }


@app.get("/api/settings")
def get_settings():
    return _settings_payload()


@app.put("/api/settings")
async def put_settings(request: Request):
    try:
        body = await _body(request)
        config.save_settings(body)
    except (ValueError, OSError) as e:
        raise HTTPException(400, str(e))
    if "access_key" in body and network._announcer and listen_port:  # the key applies at once: so does the TXT key=yes|no phones read
        await asyncio.to_thread(network.announce, listen_port)
    return _settings_payload()


_BOOT_DRIVE: list[str] = []


def _drive(path: Path) -> tuple[str, Path]:
    """The drive a folder is on as Finder names it ("Macintosh HD", "Studio SSD") and where it is mounted."""
    parts = Path(os.path.abspath(path)).parts
    if len(parts) > 2 and parts[1] == "Volumes" and not Path(*parts[:3]).is_symlink():
        return parts[2], Path(*parts[:3])
    if not _BOOT_DRIVE:  # /Volumes/<name> -> / is the startup disk
        _BOOT_DRIVE.append(next((v.name for v in Path("/Volumes").glob("*") if v.is_symlink() and v.resolve() == Path("/")), "Macintosh HD"))
    return _BOOT_DRIVE[0], Path("/")


_used: dict[str, tuple[float, int]] = {}  # folder -> (when, bytes): walking a big folder takes a while, so once a minute


def _folder_bytes(root: Path, skip: Path) -> int:
    key = str(root)
    if time.time() - _used.get(key, (0, 0))[0] > 60:
        total, stack = 0, [root]
        while stack:
            try:
                with os.scandir(stack.pop()) as it:
                    for e in it:
                        if e.is_dir(follow_symlinks=False):
                            if Path(e.path) != skip:
                                stack.append(e.path)
                        elif e.is_file(follow_symlinks=False):
                            total += e.stat(follow_symlinks=False).st_size
            except OSError:
                continue
        _used[key] = (time.time(), total)
    return _used[key][1]


@app.get("/api/storage")
def storage():
    """Each folder as a Finder location (drive + folders) with the space on its drive. `used` is only for the data
    folder (results): the models' size is the sum the Models screen shows. `missing`: a chosen folder's drive is gone."""
    values, out = config.settings(), {}
    for key, setting, path in (("models", "models_dir", config.MODELS), ("data", "data_dir", config.HOME)):
        name, mount = _drive(path)
        disk = shutil.disk_usage(path)
        chosen = values[setting]
        gone = _drive(Path(chosen)) if chosen else None
        out[key] = {
            "path": str(path), "drive": name, "folders": list(Path(os.path.abspath(path)).relative_to(mount).parts),
            "external": mount != Path("/"), "free": disk.free, "total": disk.total, "custom": bool(chosen),
            "missing": gone[0] if gone and not gone[1].exists() else None,
        }
    out["data"]["used"] = _folder_bytes(config.HOME, config.MODELS)
    return out


@app.post("/api/pick-folder")
async def pick(request: Request):
    if pick_folder is None:
        raise HTTPException(501, "folder picker only in the app window")
    return {"path": await asyncio.to_thread(pick_folder)}


@app.post("/api/open/{what}")
def open_folder(what: str):
    paths = config.paths()
    if what == "prompts":
        if not USER_PROMPTS.exists():
            USER_PROMPTS.write_text(json.dumps({"image": [], "video": []}, indent=2) + "\n")
        subprocess.run(["open", "-R", str(USER_PROMPTS)])
        return {"ok": True}
    if what == "outputs":  # the Gallery's empty state: where results are saved
        config.OUTPUTS.mkdir(parents=True, exist_ok=True)
        subprocess.run(["open", str(config.OUTPUTS)])
        return {"ok": True}
    if what == "settings":  # the file once a setting was changed, else the folder it will be in
        subprocess.run(["open", "-R", str(config.SETTINGS_FILE)] if config.SETTINGS_FILE.exists() else ["open", str(config.APP_DIR)])
        return {"ok": True}
    if what not in ("models", "data", "logs"):
        raise HTTPException(404)
    subprocess.run(["open", paths[what]])
    return {"ok": True}


BUILTIN_PROMPTS = Path(__file__).parent / "prompts.json"
USER_PROMPTS = config.APP_DIR / "prompts.json"


def _prompt_entries(data, kind: str) -> list[dict]:
    """Valid entries only: a label and a prompt (text), optional negative_prompt and params (an object)."""
    out = []
    for e in (data.get(kind) or []) if isinstance(data, dict) else []:
        if isinstance(e, dict) and isinstance(e.get("label"), str) and isinstance(e.get("prompt"), str) and e["prompt"].strip():
            out.append({"label": e["label"][:80], "prompt": e["prompt"], "negative_prompt": str(e.get("negative_prompt") or ""),
                        "params": e["params"] if isinstance(e.get("params"), dict) else {}})
    return out


@app.get("/api/prompts")
def prompts(request: Request):
    builtin, error = json.loads(BUILTIN_PROMPTS.read_text()), None
    try:
        mine = json.loads(USER_PROMPTS.read_text()) if USER_PROMPTS.exists() else {}
    except ValueError as e:  # a typo in the user's file must not hide the built-in examples
        mine, error = {}, f"{USER_PROMPTS.name}: {e}"
    presets = mine.get("presets") if isinstance(mine, dict) and isinstance(mine.get("presets"), dict) else {}
    return {kind: _prompt_entries(mine, kind) + _prompt_entries(builtin, kind) for kind in ("image", "video")} | {
        "styles": [{"label": e["label"], "suffix": e["suffix"]} for e in builtin.get("styles", [])],
        "video_chips": prompt_helper.chips(),
        "presets": {kind: _prompt_entries(presets, kind) for kind in ("image", "video")},
        "user_file": str(USER_PROMPTS) if _local(request) else None, "error": error}  # the path holds the Mac's user name


def _local(request: Request) -> bool:
    return (request.client.host if request.client else "") in LOOPBACK


_PATHS = {"files", "file", "home", "models_dir"}  # absolute paths: with the default data folder they name the Mac's user


def _here_only(request: Request, data):
    """The paths stay with agents on this Mac; other devices get the rest (as /api/prompts' user_file)."""
    if _local(request):
        return data
    if isinstance(data, list):
        return [_here_only(request, x) for x in data]
    if isinstance(data, dict):
        return {k: _here_only(request, v) for k, v in data.items() if k not in _PATHS}
    return data


def _user_prompts() -> dict:
    """Your prompts file for a change; a broken file is refused rather than overwritten (your text stays)."""
    try:
        data = json.loads(USER_PROMPTS.read_text()) if USER_PROMPTS.exists() else {}
    except ValueError as e:
        raise HTTPException(409, f"{USER_PROMPTS.name} has an error, fix it first: {e}") from None
    if not isinstance(data, dict):
        raise HTTPException(409, f"{USER_PROMPTS.name} is not a JSON object")
    return data


_prompts_lock = threading.Lock()  # read, change, write: two saves at once must not drop one


def _write_user_prompts(data: dict) -> None:
    tmp = USER_PROMPTS.with_name(f".{USER_PROMPTS.stem}-{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(USER_PROMPTS)


@app.post("/api/prompts/presets")
def save_preset(body: dict = Depends(_json)):
    """Save a screen's prompt and settings as a preset (a label you name) in your prompts file, under "presets"."""
    kind, label, prompt, params = body.get("kind"), body.get("label"), body.get("prompt"), body.get("params") or {}
    if kind not in ("image", "video"):
        raise HTTPException(400, 'kind: "image" or "video"')
    if not isinstance(label, str) or not 0 < len(label.strip()) <= 80:
        raise HTTPException(400, "label: 1 to 80 characters")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
        raise HTTPException(400, "prompt: text, at most 4000 characters")
    if not isinstance(params, dict) or len(params) > 30 or any(
            not isinstance(k, str) or k.startswith("_") or not (v is None or isinstance(v, (str, int, float, bool))) or len(str(v)) > 200
            or (isinstance(v, float) and not math.isfinite(v))  # NaN / Infinity would break reading the file back
            for k, v in params.items()):
        raise HTTPException(400, "params: an object of plain settings (text, numbers, true/false)")
    negative = body.get("negative_prompt") or ""
    if not isinstance(negative, str) or len(negative) > 4000:
        raise HTTPException(400, "negative_prompt: text, at most 4000 characters")
    entry = {"label": label.strip(), "prompt": prompt, "negative_prompt": negative, "params": params}
    with _prompts_lock:
        data = _user_prompts()
        presets = data.setdefault("presets", {})
        if not isinstance(presets, dict) or not isinstance(presets.get(kind) or [], list):
            raise HTTPException(409, f'"presets" in {USER_PROMPTS.name} is not an object of lists')
        presets[kind] = [e for e in presets.get(kind) or [] if not (isinstance(e, dict) and e.get("label") == entry["label"])] + [entry]
        _write_user_prompts(data)
    return entry


@app.delete("/api/prompts/presets")
def delete_preset(kind: str, label: str):
    with _prompts_lock:
        data = _user_prompts()
        presets = data.get("presets") if isinstance(data.get("presets"), dict) else {}
        if not isinstance(presets.get(kind) or [], list):
            raise HTTPException(409, f'"presets" in {USER_PROMPTS.name} is not an object of lists')
        keep = [e for e in presets.get(kind) or [] if not (isinstance(e, dict) and e.get("label") == label)]
        if len(keep) == len(presets.get(kind) or []):
            raise HTTPException(404, "no such preset")
        presets[kind] = keep
        _write_user_prompts(data)
    return {"ok": True}


# Its own threads: a call keeps running after the client gives up (Stop, Keep mine) until the helper answers or times
# out, and in the default pool those calls would leave none for uploads and new jobs.
# Enough that calls given up on (each ends at the helper's wait) don't hold back new ones; the Settings test has its own.
_HELPER_POOL = ThreadPoolExecutor(16, thread_name_prefix="prompt-helper")
_STATUS_POOL = ThreadPoolExecutor(2, thread_name_prefix="prompt-helper-status")


@app.get("/api/prompts/helper")
async def prompt_helper_status():
    """The Settings test of the prompt helper: models loaded, or why it can't be used (state + message)."""
    return await asyncio.get_running_loop().run_in_executor(_STATUS_POOL, prompt_helper.status)


@app.post("/api/prompts/enhance")
async def enhance_prompt(request: Request):
    body = await _body(request)
    kind, prompt = body.get("kind"), body.get("prompt")
    if kind not in ("image", "video"):
        raise HTTPException(400, 'kind: "image" or "video"')
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > prompt_helper.MAX_PROMPT:
        raise HTTPException(400, f"prompt: text, at most {prompt_helper.MAX_PROMPT} characters")
    try:
        hint = prompt_helper.check_hint(kind, body.get("hint"))
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    try:  # a slow helper must not stall the event loop
        return await asyncio.get_running_loop().run_in_executor(_HELPER_POOL, prompt_helper.enhance, kind, prompt, hint)
    except prompt_helper.HelperError as e:
        return JSONResponse({"detail": e.message, "state": e.state, **e.extra}, status_code=e.status)


def _restart_soon():
    def _exec():
        time.sleep(0.3)  # let the response reach the UI
        network.stop()  # the next run announces itself again
        queue.stop_unfinished(f"Stopped: {config.DISPLAY_NAME} restarted")
        crashlog.stop()  # exec skips atexit: a restart is a clean end
        os.execv(sys.executable, [sys.executable, "-m", "atelier.app", *sys.argv[1:]])

    threading.Thread(target=_exec, daemon=True).start()


def _refuse_while_running():
    if any(j.state == "running" for j in queue.jobs.values()):
        raise HTTPException(409, "a job is running; cancel it or wait")


@app.post("/api/restart")
def restart():
    _refuse_while_running()
    _restart_soon()
    return {"ok": True}


@app.get("/api/updates")
def get_updates():
    return {"app": updates.status(), "models": models.updates()}


@app.post("/api/updates/check")
async def check_updates():
    app_status = await asyncio.to_thread(updates.check, True)
    try:
        model_news = await asyncio.to_thread(models.check_updates)
    except Exception as e:
        model_news = models.updates() | {"errors": [f"{type(e).__name__}: {e}"]}
    return {"app": app_status, "models": model_news}


@app.post("/api/updates/apply")
async def apply_update():
    _refuse_while_running()
    try:
        await asyncio.to_thread(updates.apply)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    _restart_soon()
    return {"ok": True}


@app.post("/api/engines/unload")
def unload_engines():
    if any(j.state == "running" for j in queue.jobs.values()):
        raise HTTPException(409, "a job is running; cancel it or wait")
    engines.unload_all()
    return {"ok": True}


@app.post("/api/engines/{name}/unload")
def unload_engine(name: str):
    if name in queue._busy_engines(None):
        raise HTTPException(409, "it is running a job. Try again when the job is done")
    if not engines.unload(name):
        raise HTTPException(404, "it is not loaded any more")
    return {"ok": True}


@app.get("/api/hf")
def hf_status():
    try:
        return {"user": whoami()["name"]}
    except Exception:  # not signed in, or offline
        return {"user": None}


@app.post("/api/hf/login")
async def hf_login(request: Request):
    token = str((await _body(request)).get("token") or "").strip()
    if not token.startswith("hf_"):
        raise HTTPException(400, "a Hugging Face token starts with hf_")
    try:
        await asyncio.to_thread(login, token=token, add_to_git_credential=False)
    except Exception as e:
        raise HTTPException(400, f"sign-in failed: {e}")
    return hf_status()


@app.post("/api/hf/logout")
def hf_logout():
    logout()
    return {"user": None}


history: deque = deque(maxlen=180)  # last 3 minutes of monitor snapshots, so graphs are full when the UI opens
_inboxes: set[asyncio.Queue] = set()


async def _sample_forever():
    while True:
        snap = {"type": "system", **await asyncio.to_thread(monitor.snapshot), "at": time.time(), "downloading": models.downloading()}
        history.append(snap)
        for inbox in list(_inboxes):
            inbox.put_nowait(snap)
        await asyncio.sleep(1)


@app.on_event("startup")
async def _start_sampler():
    asyncio.create_task(_sample_forever())
    updates.start_background_checks()
    models.start_background_checks()


@app.on_event("shutdown")
def _stop_jobs():
    """Quit (SIGTERM, Ctrl-C): waiting and running jobs end as stopped, on disk and for every client still listening."""
    queue.stop_unfinished(f"Stopped: {config.DISPLAY_NAME} quit")
    network.stop()  # uvicorn re-raises SIGTERM after this, which skips atexit: phones would list a Mac that is gone


@app.websocket("/api/events")
async def events(ws: WebSocket):
    origin = ws.headers.get("origin")
    if origin and origin != f"http://{ws.headers.get('host')}":  # _same_origin_only is http middleware: it never sees this
        return await ws.close(code=1008)
    await ws.accept()
    loop = asyncio.get_running_loop()
    inbox: asyncio.Queue = asyncio.Queue()

    def on_job(job: dict):  # called from the worker thread
        msg = {"type": "deleted", "id": job["id"]} if job["state"] == "deleted" else {"type": "job", "job": job}
        loop.call_soon_threadsafe(inbox.put_nowait, msg)

    queue.listen(on_job)
    _inboxes.add(inbox)
    try:
        await ws.send_json({"type": "history", "items": list(history)})
        # every job, taken after listening: events queued meanwhile follow it, so a (re)connecting window ends
        # up current without a separate GET racing the live events
        await ws.send_json({"type": "jobs", "items": list_jobs()})
        while True:
            await ws.send_json(await inbox.get())
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        _inboxes.discard(inbox)
        queue.unlisten(on_job)


def _model(model_id: str):
    if not isinstance(model_id, str) or model_id not in models.BY_ID:
        raise HTTPException(404, f"unknown model {model_id}")
    return models.BY_ID[model_id]


def _aspect(path: Path) -> float:
    """Width / height of an uploaded picture as it is shown, after its EXIF rotation (phone photos)."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            w, h = im.size
            turned = im.getexif().get(0x0112) in (5, 6, 7, 8)  # Orientation: rotated a quarter turn
    except Exception:
        raise HTTPException(400, "image: not a picture this app can read") from None
    return h / w if turned else w / h


def _upload(name: str) -> Path:
    if not isinstance(name, str) or len(name) > 255 or "\0" in name:  # Path.exists() raises on these: a 400, not a 500
        raise HTTPException(400, "bad upload name")
    path = (config.UPLOADS / name).resolve()
    if path.parent != config.UPLOADS.resolve():
        raise HTTPException(400, "bad upload name")
    return path


app.mount("/outputs", StaticFiles(directory=config.OUTPUTS), name="outputs")
app.mount("/uploads", StaticFiles(directory=config.UPLOADS), name="uploads")
app.mount("/avatars", StaticFiles(directory=avatars.DIR), name="avatars")
app.mount("/", StaticFiles(directory=UI, html=True), name="ui")
