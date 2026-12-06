"""MCP server: lets any agent (Claude Code, Codex, Cursor, …) generate images and video with the running Atelier.

Run by the agent over stdio:  uv --directory <repo> run atelier-mcp
It is a thin client of the local REST API (see server.py): jobs go into the same queue as the app's, show up live
in the app and its Gallery, and run one at a time. Atelier must be open (or `--server` running); the address is read
from <settings folder>/server.json, which the app writes at every start.
"""

import asyncio
import json
import urllib.error
import urllib.request
from pathlib import Path

from mcp.server import MCPServer
from mcp.server.mcpserver import Context

from . import config

mcp = MCPServer(config.DISPLAY_NAME, instructions=(
    "Local image and video generation on this Mac. Each call waits for the result and returns absolute file paths. "
    "Jobs run one at a time; a video can take a few minutes."
))


def _base() -> str:
    try:
        return json.loads((config.APP_DIR / "server.json").read_text())["url"]
    except (OSError, ValueError, KeyError):
        raise RuntimeError(f"{config.DISPLAY_NAME} is not running: open the app (or `uv run python -m atelier.app --server`).")


def _call(method: str, path: str, body=None, raw: bytes | None = None, timeout: float = 30):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(_base() + path, data=data, method=method,
                                 headers={"Content-Type": "application/octet-stream" if raw else "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(json.loads(e.read() or b"{}").get("detail") or f"HTTP {e.code}") from None
    except urllib.error.URLError:
        raise RuntimeError(f"{config.DISPLAY_NAME} is not running: open the app (or `uv run python -m atelier.app --server`).") from None


async def _upload(path: str) -> str:
    file = Path(path).expanduser()
    if not file.is_file():
        raise ValueError(f"not a file: {path}")
    return (await asyncio.to_thread(_call, "PUT", f"/api/uploads/{file.name}", raw=file.read_bytes(), timeout=600))["name"]


async def _run(kind: str, model: str, params: dict, ctx: Context) -> dict:
    return await _run_existing(await asyncio.to_thread(_call, "POST", "/api/jobs", {"kind": kind, "model": model, "params": params}), ctx)


async def _run_existing(job: dict, ctx: Context) -> dict:
    try:
        while job["state"] in ("queued", "running"):
            job = await asyncio.to_thread(_call, "GET", f"/api/jobs/{job['id']}?wait=2")
            await ctx.report_progress(job["progress"], 1.0, job["stage"] or job["state"])
    except asyncio.CancelledError:  # the agent gave up: don't leave the GPU busy for nobody
        await asyncio.to_thread(_call, "POST", f"/api/jobs/{job['id']}/cancel")
        raise
    if job["state"] != "done":
        raise RuntimeError(job["error"] or f"job {job['state']}")
    return {"job_id": job["id"], "files": job["files"], "seed": job["params"].get("seed"),
            "seconds": round(job["finished"] - job["started"], 1)} | ({"identity": job["params"]["identity"]} if "identity" in job["params"] else {})


@mcp.tool()
async def generate_image(
    prompt: str,
    ctx: Context,
    width: int | None = None,
    height: int | None = None,
    count: int = 1,
    negative_prompt: str = "",
    seed: int | None = None,
    steps: int | None = None,
    model: str = "qwen-image-2.1",
    image_path: str | None = None,
    strength: float | None = None,
    edit_path: str | None = None,
    avatar: str | None = None,
    avatars: list[str] | None = None,
    vary_expression: bool | None = None,
    vary_hair: bool = False,
) -> dict:
    """Generate 1-8 images from a text prompt and return their PNG paths.

    width/height: up to ~2048, snapped to the model's grid (e.g. 1360x768 for 16:9); default 1024x1024, or with
    image_path the start image's own shape at about 1 MP.
    model: "qwen-image-2.1" (best) or "qwen-image-2.1-turbo" (fast, 8 steps); see list_models.
    image_path + strength (0-1): image to image, starting from that local file.
    edit_path: edit that local photo instead; the prompt is the instruction ("change her jacket to a red raincoat")
    and the rest of the photo (person, pose, background) is kept. width/height then follow the photo.
    avatar: an avatar id or name (see list_avatars): the image shows that same person, the prompt is the scene ("on a
    beach at sunset, white linen shirt"). The result also has "identity": each image's face match (0-1, >0.5 = same person).
    avatars: 2-3 avatar ids or names in one picture; name them in the prompt ("Mira and Tomas play chess in a cafe").
    "identity" is then {avatar id: match} per image. With edit_path the avatars are put into that photo.
    vary_expression (one avatar): by default each image gets a random expression and head angle unless the prompt names
    one; True: every image after the first gets its own even then; False: none added. vary_hair: each its own hairstyle.
    """
    params = {"prompt": prompt, "width": width or 1024, "height": height or 1024, "count": count,
              "negative_prompt": negative_prompt, "seed": seed}
    if steps:
        params["steps"] = steps
    if who := await _team(avatar, avatars):
        params |= who | {"vary_expression": vary_expression, "vary_hair": vary_hair}
    if edit_path:
        params["edit_image"] = await _upload(edit_path)
    elif image_path:
        params |= {"image": await _upload(image_path), "strength": strength if strength is not None else 0.6}
        if width is None and height is None:
            params["shape"] = "original"
    return await _run("image", model, params, ctx)


@mcp.tool()
async def generate_video(
    ctx: Context,
    prompt: str = "",
    seconds: int = 5,
    width: int | None = None,
    height: int | None = None,
    fast: bool = False,
    negative_prompt: str = "",
    seed: int | None = None,
    image_path: str | None = None,
    avatar: str | None = None,
    avatars: list[str] | None = None,
) -> dict:
    """Generate a 2-90 s video with sound (MP4) from a prompt, optionally starting from a local image. Longer than
    15 s: clips of up to 15 s made one after another, each starting from the last frame, joined into one MP4
    (a 60 s video takes about four times as long as a 15 s clip).

    prompt: required without image_path. With image_path it may be empty: the photo comes to life with natural,
    subtle motion and a steady camera.

    width/height: 1280x704 (16:9, the default), 704x1280 (9:16) or 960x960 (1:1). With image_path and no
    width/height the video keeps the start image's shape (a 3:4 photo stays portrait) at about the same pixel count.
    fast=True: one pass, quicker, lower quality.
    avatar: an avatar id or name (see list_avatars): the video shows that same person. Without image_path a start frame
    of the avatar in the scene is drawn first (about a minute more). avatars: 2-3 of them, named in the prompt.
    """
    fps = 24
    params = {"prompt": prompt, "width": width or 1280, "height": height or 704, "fps": fps, "frames": max(2, min(90, seconds)) * fps + 1,
              "fast": fast, "negative_prompt": negative_prompt, "seed": seed}
    params |= await _team(avatar, avatars)
    if image_path:
        params["image"] = await _upload(image_path)
        if width is None and height is None:
            params["shape"] = "original"
    return await _run("video", "ltx-2.5", params, ctx)


async def _team(avatar: str | None, avatars: list[str] | None) -> dict:
    names = list(avatars or []) + ([avatar] if avatar else [])
    return {"avatars": [await _avatar_id(n) for n in names]} if names else {}


async def _avatar_id(avatar: str) -> str:
    found = await asyncio.to_thread(_call, "GET", "/api/avatars")
    for a in found:
        if avatar in (a["id"], a["name"]) or avatar.lower() == a["name"].lower():
            return a["id"]
    raise ValueError(f"no avatar {avatar!r}; have: {', '.join(a['name'] for a in found) or 'none'}")


@mcp.tool()
async def list_avatars() -> list[dict]:
    """Avatars: reusable people to put in images and videos (generate_image / generate_video with avatar=...)."""
    found = await asyncio.to_thread(_call, "GET", "/api/avatars")
    return [{"id": a["id"], "name": a["name"], "description": a["description"], "state": a["state"], "error": a["error"]} for a in found]


@mcp.tool()
async def create_avatar(name: str, ctx: Context, description: str = "", photo_paths: list[str] | None = None,
                        person: int | None = None) -> dict:
    """Create an avatar: a fictional person to reuse in images and videos. An avatar is always one person.

    description: what the person looks like (age, face, hair, eyes, marks); the app draws a front portrait, a side view
    and a full body (about a minute or two); it is ready at once.
    photo_paths: 1-4 local photos of a fictional or consenting person (others may be in them too). The app finds the
    people; with more than one it returns {"people": [{index, face_file, photos}]} and draws nothing: show the faces to
    the user, then call again with person=<index>. The chosen person's head is cut out of each photo they are in
    (background removed); that returns a draft with those pictures and their likeness to the photos. Show them to the user and call
    accept_avatar(id) only when they agree; otherwise pick another person, or use clearer photos.
    """
    if not photo_paths:
        made = await asyncio.to_thread(_call, "POST", "/api/avatars", {"name": name, "description": description})
    else:
        photos = [await _upload(p) for p in photo_paths]
        found = await asyncio.to_thread(_call, "POST", "/api/avatars/detect", {"photos": photos})
        people = found["people"]
        if person is None and len(people) > 1:
            return {"people": [{"index": i, "face_file": p["file"], "photos": p["photos"]} for i, p in enumerate(people)],
                    "next": "Ask the user which one is the avatar, then call create_avatar again with person=<index>."}
        pick = people[person or 0] if (person or 0) < len(people) else None
        if pick is None:
            raise ValueError(f"person: 0 to {len(people) - 1}")
        made = await asyncio.to_thread(_call, "POST", "/api/avatars", {"name": name, "detection": found["detection"], "person": pick["id"]})
    await _run_existing(made["job"], ctx)
    a = await asyncio.to_thread(_call, "GET", f"/api/avatars/{made['avatar']['id']}")
    if a["state"] not in ("ready", "draft"):
        raise RuntimeError(a.get("error") or f"avatar {a['state']}")
    out = {"id": a["id"], "name": a["name"], "state": a["state"], "references": a["files"]}
    if a["state"] == "draft":
        out |= {"likeness": a.get("likeness"), "note": a.get("error"),
                "next": "Show the references to the user; call accept_avatar(id) if they are the person, else try again."}
    return out


@mcp.tool()
async def accept_avatar(avatar_id: str) -> dict:
    """Accept an avatar drawn from photos (create_avatar returned it as a draft) once the user agrees it is the person."""
    a = await asyncio.to_thread(_call, "POST", f"/api/avatars/{avatar_id}/accept")
    return {"id": a["id"], "name": a["name"], "state": a["state"]}


@mcp.tool()
async def list_models() -> list[dict]:
    """Models the app knows, with kind (image/video/faceswap) and whether each is installed."""
    found = await asyncio.to_thread(_call, "GET", "/api/models")
    return [{"id": m["id"], "name": m["name"], "kind": m["kind"], "state": m["status"]["state"]} for m in found]


def main():
    mcp.run()


if __name__ == "__main__":
    main()
