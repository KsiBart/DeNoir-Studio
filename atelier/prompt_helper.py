"""Prompt helper: an OpenAI-compatible chat server (Strata, LM Studio, llama.cpp, Ollama's /v1) rewrites a prompt for a
better picture or clip. The owner's text is never changed here: the UI shows the answer beside it.

Settings › Prompt helper: on/off (off by default), the server address (this Mac by default), a model ("" = the first
one the server has loaded) and how long to wait. Only the prompt text is sent, only to that address, never through a
system proxy. A remote address works, and every answer says so (warnings). This module never loads or unloads a model
in the helper server: an empty model list is reported as "no model loaded".
"""

import http.client
import ipaddress
import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request

import psutil

from . import config, safety
from .engines import memory

LOW_MEMORY = 32 * memory.GB  # below this much room, a helper on this Mac and a video model may not both fit
MAX_PROMPT = 4000  # characters the owner's prompt may have
WORDS = {"image": 160, "video": 150}  # the length asked for (Qwen-Image follows long prompts; LTX-2.5 wants under 200 words)
KEEP = {k: n + 40 for k, n in WORDS.items()}  # the longest kept: a small overrun must not cut the last section (a clip's sound)

_RULES = """
- Keep the subject, the action, the setting, the style and every detail the user named. Add no people, animals, text,
  logos or objects that change the idea. Keep text in quotes exactly as written.
- Never make it more sexual, violent or graphic than the user's prompt. People are adults unless the user clearly says
  otherwise, and then nothing about them is sexual.
- Write one paragraph of plain sentences in English (quoted text stays in its language), {words} words at most.
- Answer with the prompt only: no title, no quotes around it, no list, no notes, no "Here is"."""

SYSTEM = {
    "image": """You rewrite prompts for Qwen-Image 2.1, a photoreal text-to-image model that follows long, literal
descriptions. Turn the user's prompt into the one prompt that gives the best picture.
- Add concrete visual detail: materials, colours, clothing, expression, pose, surroundings, time of day.
- Add the light (source, direction, quality) and the camera (shot size, angle, lens, depth of field). If the user asks
  for an illustration, painting or 3D render, describe the medium and technique instead of a camera.
- Prevent the usual flaws by describing them right: people with natural proportions and a relaxed pose, both eyes
  looking the same way, realistic skin texture, hands either clearly visible with five separate fingers or out of
  frame; in a group each person distinct; any text short and spelled exactly; straight lines straight.""" + _RULES,
    "video": """You rewrite prompts for LTX-2.5, a model that makes one short video clip (2 to 10 seconds) with sound.
Turn the user's prompt into the one prompt that gives the best clip.
- Describe one continuous shot in the present tense, in order: the main action in one sentence, then the exact
  movements and gestures, then how the subject and the place look, then the camera (static, slow push-in, pan,
  tracking, handheld) and its angle, then light and colour, then what we hear (ambience and the sounds of the action;
  speech only if the user asked for it, in quotes).
- Only what can happen in a few seconds: one or two simple actions, no cuts, no time jumps, no on-screen text.
- Keep motion smooth and physically plausible: faces and hands stay the same from start to end, no fast spins, no
  crowds of moving people, nothing that appears from nowhere.""" + _RULES,
}


# Video's Enhance chips (Camera, Motion, Sound): each choice the owner can send, and the words the helper reads.
# Not sent = "As written" (the prompt decides).
HINTS = {
    "camera": {"still": "a static camera, no camera move", "slow push-in": "a slow push-in towards the subject",
               "pan": "a slow pan across the scene", "orbit": "a slow orbit around the subject",
               "handheld": "a handheld camera with a slight natural sway"},
    "motion": {"subtle": "subtle, minimal movement", "natural": "natural, moderate movement", "lively": "lively, energetic movement"},
    "sound": {"ambient": "ambient sound and the sounds of the action, no speech, no music",
              "speech": "a short line of speech in quotes that fits the scene", "music": "music that fits the mood",
              "silent": "near silence: describe no sounds"},
}


def chips() -> dict:
    """Video's Camera and Motion chips for a prompt without the helper: {camera: [{value, label, suffix}], motion: [...]}.
    Generate appends a chip's suffix to the prompt it sends (as Image's styles) and records the value as params.camera
    or params.motion; the prompt box keeps what was typed. Sound has no plain suffix: it is a helper-only hint."""
    return {k: [{"value": v, "label": v[:1].upper() + v[1:], "suffix": f", {words}"} for v, words in HINTS[k].items()]
            for k in ("camera", "motion")}


def check_hint(kind: str, hint) -> dict:
    """The hint as sent, or ValueError: only for video, only the fixed choices in HINTS."""
    if hint is None:
        return {}
    if kind != "video":
        raise ValueError("hint: only for video")
    if not isinstance(hint, dict) or any(k not in HINTS or v is not None and v not in HINTS[k] for k, v in hint.items()):
        raise ValueError("hint: {" + ", ".join(f"{k}: {' | '.join(v)}" for k, v in HINTS.items()) + "}")
    return {k: v for k, v in hint.items() if v is not None}


def hint_line(hint: dict) -> str:
    """'The user chose: camera: a slow push-in …' for the system prompt, or '' (nothing chosen)."""
    said = [f"{k}: {HINTS[k][v]}" for k, v in hint.items()]
    return f"\n- The user chose, follow it even over the prompt's own words: {'; '.join(said)}." if said else ""


class HelperError(Exception):
    """A failure the UI shows as it is: status is the HTTP code for the API, state the short machine word."""

    def __init__(self, status: int, state: str, message: str, **extra):
        super().__init__(message)
        self.status, self.state, self.message, self.extra = status, state, message, extra  # extra: more fields for the API


def is_local(address: str) -> bool:
    """On this Mac: localhost, a loopback address or one of this Mac's own addresses (its LAN address too)."""
    host = urllib.parse.urlsplit(address).hostname or ""
    if host == "localhost" or host.lower().removesuffix(".local") == socket.gethostname().lower().removesuffix(".local"):
        return True  # this Mac's own name, as Mac-Studio.local
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    own = {a.address.split("%")[0] for addrs in psutil.net_if_addrs().values() for a in addrs}
    return ip.is_loopback or str(ip) in own


def check_address(value: str) -> str:
    """The stored form of an address, or ValueError with a message for Settings."""
    value = str(value).strip().rstrip("/")
    parts = urllib.parse.urlsplit(value)
    try:
        parts.port  # noqa: B018  ValueError for a port over 65535 or not a number
    except ValueError:
        parts = None
    if (not parts or parts.scheme not in ("http", "https") or not parts.hostname or parts.query or parts.fragment or len(value) > 300
            or any(c.isspace() or not c.isprintable() for c in value)):
        raise ValueError("prompt helper address: a full http:// address, such as http://127.0.0.1:47831/v1")
    if "@" in parts.netloc:  # urllib never sends it as a login, and it would show in every message
        raise ValueError("prompt helper address: without a user name or password (user:password@)")
    return value


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # straight to the address, never via a proxy


def _where(address: str) -> str:
    return urllib.parse.urlsplit(address).netloc.rpartition("@")[2]  # never a password stored before check_address refused it


def _call(address: str, path: str, timeout: float, body: dict | None = None) -> dict:
    req = urllib.request.Request(address + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Accept": "application/json"})
    deadline = time.monotonic() + timeout  # the socket timeout alone restarts with every byte: a slow drip ran on for minutes
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            raw = b""
            while chunk := r.read1(65536):
                raw += chunk
                if time.monotonic() > deadline:
                    raise TimeoutError
            if r.length:  # read1 stops quietly at a closed connection: still an answer cut off partway
                raise http.client.IncompleteRead(raw, r.length)
            data = json.loads(raw or b"{}")
            if not isinstance(data, dict):  # [1, 2], "hello" or null: every caller reads it as an object
                raise ValueError("not a JSON object")
            return data
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read() or b"{}").get("error")
        except (ValueError, AttributeError):
            err = None
        said = (err.get("message") if isinstance(err, dict) else err) or e.reason
        if e.code in (404, 409) and re.search(r"not loaded|no model|model.*not found|load a model", str(said), re.I):
            raise _no_model(address, said) from None
        raise HelperError(502, "error", f"The helper at {_where(address)} answered {e.code}: {str(said)[:200]}") from None
    except (TimeoutError, urllib.error.URLError) as e:
        if isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError):
            raise HelperError(504, "timeout", f"No answer in {timeout:g} s. The helper may be busy or the model slow: try "
                                              "again, or allow more time in Settings › Prompt helper.", wait=timeout) from None
        raise HelperError(502, "unreachable", f"Nothing answers at {_where(address)}. Is the helper server running? Check "
                                              "the address in Settings › Prompt helper.") from None
    except http.client.RemoteDisconnected:  # before the HTTPException and OSError branches: it is both
        raise HelperError(502, "error", f"The helper at {_where(address)} closed the connection without answering. It may "
                                        "have stopped or run out of memory: try again.") from None
    except http.client.InvalidURL:  # an address saved before check_address refused it (a space, a bad port)
        raise HelperError(502, "unreachable", f"The address {_where(address)} can't be used. Check it in Settings › Prompt helper.") from None
    except http.client.HTTPException as e:  # IncompleteRead: the connection closed partway through the answer
        raise HelperError(502, "error", f"The helper at {_where(address)} stopped partway through its answer. Try again.") from None
    except (OSError, ValueError) as e:  # a reset connection, or an answer that is not JSON
        raise HelperError(502, "error", f"The helper at {_where(address)} gave an answer this app cannot read ({e}).") from None


def _no_model(address: str, said=None) -> HelperError:
    quote = f' It says: "{str(said)[:120]}"' if said else ""
    return HelperError(409, "no_model", f"The helper at {_where(address)} answers, but no model is loaded. Load one there, "
                                        f"then try again.{quote}")


def _models(address: str, timeout: float) -> list[str]:
    data = _call(address, "/models", timeout).get("data")
    return [m["id"] for m in data if isinstance(m, dict) and isinstance(m.get("id"), str)] if isinstance(data, list) else []


def _warnings(address: str) -> list[str]:
    if not is_local(address):
        return [f"Remote helper: the prompt was sent to {_where(address)}, another computer. Only the prompt text is sent."]
    room = psutil.virtual_memory().available - memory.RESERVE
    if room < LOW_MEMORY:
        return [f"{max(0, room) / memory.GB:.0f} GB of memory free. The helper's model and a video model may not both fit: "
                "close the helper's model before a long video."]
    return []


def status() -> dict:
    """The Settings test: what the server has loaded, or why it can't be used. Works while the helper is off."""
    s = config.settings()
    address = s["prompt_helper_url"]
    out = {"on": s["prompt_helper"], "address": address, "local": is_local(address), "model": s["prompt_helper_model"],
           "models": [], "warnings": _warnings(address)}
    try:
        out["models"] = _models(address, min(10, s["prompt_helper_timeout"]))
    except HelperError as e:
        return out | {"state": e.state, "message": e.message}
    if not out["models"]:
        return out | {"state": "no_model", "message": _no_model(address).message}
    return out | {"state": "ok", "message": f"{len(out['models'])} model{'s' if len(out['models']) > 1 else ''} loaded: "
                                            + ", ".join(out["models"][:5])}


def clean(text: str, kind: str) -> str:
    """One paragraph of prompt: no reasoning block, wrapping quotes, labels or markdown; cut at a sentence end."""
    text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S | re.I)
    text = re.sub(r"^.*</think>", "", text, flags=re.S | re.I)  # Qwen thinking templates put <think> in the prompt: only </think> comes
    text = re.sub(r"^```\w*|```$", "", text.strip()).strip()
    text = re.sub(r"^((sure|okay|ok|certainly|of course)\b[!.,]?\s*)?(here is|here's)[^:\n]*:\s*", "", text, flags=re.I)
    text = re.sub(r"^\**(enhanced |improved |rewritten )?prompt\**\s*:\s*\**\s*", "", text, flags=re.I)  # **Prompt:** too
    text = re.sub(r"\n\s*[*_]*notes?[*_]*\s*:.*$", "", text, flags=re.S | re.I)  # a notes section after the prompt
    text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.M)  # list bullets
    text = " ".join(text.split()).strip().strip('"“”').strip()
    words = text.split()
    if len(words) > KEEP[kind]:  # shortcut: counts words, not the model's tokens; good enough for both text encoders
        cut = " ".join(words[: KEEP[kind]])
        end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "), cut.rfind("."))
        text = cut[: end + 1] if end > len(cut) // 2 else cut
    return text


def enhance(kind: str, prompt: str, hint: dict | None = None) -> dict:
    """{enhanced, model, ms, address, local, warnings}; raises HelperError (off, unreachable, no model, timeout, empty,
    blocked). The owner's prompt is only read. hint: Video's chips ({camera, motion, sound}, checked by check_hint)."""
    s = config.settings()
    if not s["prompt_helper"]:
        raise HelperError(409, "off", "The prompt helper is off. Turn it on in Settings › Prompt helper.")
    if safety.blocked(prompt):
        raise HelperError(400, "blocked", safety.REFUSAL)
    address, timeout, model = s["prompt_helper_url"], s["prompt_helper_timeout"], s["prompt_helper_model"]
    warnings = _warnings(address)
    start = time.monotonic()
    if not model:
        models = _models(address, min(10, timeout))
        model = models[0] if models else ""  # none listed: ask anyway, a server that loads on demand still answers
    body = {"messages": [{"role": "system", "content": SYSTEM[kind].format(words=WORDS[kind]) + hint_line(hint or {})},
                         {"role": "user", "content": prompt.strip()}],
            "temperature": 0.7, "max_tokens": 1024, "stream": False}
    if model:
        body["model"] = model
    data = _call(address, "/chat/completions", timeout, body)
    try:
        text = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        text = ""
    if isinstance(text, list):  # OpenAI content parts: [{"type": "text", "text": "..."}]
        text = " ".join(p["text"] for p in text if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str))
    enhanced = clean(str(text), kind)
    if not enhanced:
        raise HelperError(502, "empty", "The helper gave an empty answer. Try again.")
    if safety.blocked(enhanced):
        raise HelperError(422, "blocked", "The helper's version asks for something this app never makes, so it is not "
                                          "shown. Your prompt is unchanged.")
    return {"enhanced": enhanced, "model": data.get("model") or model, "ms": round((time.monotonic() - start) * 1000),
            "address": address, "local": is_local(address), "warnings": warnings}
