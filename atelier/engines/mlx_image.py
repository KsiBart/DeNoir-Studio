"""Image generation with mflux (MLX, runs natively on the Apple GPU).

Params (all optional except prompt): prompt, negative_prompt, width, height, steps, guidance, seed, count,
image (an uploaded file name, for image-to-image) and strength (0..1, how much of that image to keep).
edit_image (an uploaded photo) turns the job into an edit: the prompt is an instruction ("change her jacket to a red
raincoat") and Qwen-Image 2.1's edit pipeline keeps the rest of the photo. Same weights, so nothing extra to download;
the output follows the photo's aspect ratio at about 1 megapixel, and width/height are ignored.
_refs (set by avatars.py only, never by a client: absolute paths of an avatar's reference pictures, maybe none) runs
the same edit pipeline with those pictures as images 1..n at width x height; _index offsets the output file numbers.
extend ({"shape": "16:9" | ... | "margin"}, with image an upload) outpaints that picture to the shape with the same
edit pipeline and a mask (engines/outpaint.py); the prompt, optional, says what the new area shows.

Memory (2026-12-05, M5 Ultra, bf16): ~31 GB of weights through the steps, 42.7 GB in use at the VAE decode at 1 MP
(85 GB at 2048²). Uncapped, MLX kept up to 59 GB of freed buffers cached on top (footprint 73 GB at 1024², 92 extend,
126 at 2048²). A job holds that cache to CACHE_GB, so the footprint stays within Model.peak_gb (+ gb_per_mp).
"""

import io
import random
import subprocess
import time
from pathlib import Path

import numpy as np

import mlx.core as mx
from PIL import Image
from mflux.models.common.config import ModelConfig
from mflux.models.common.vae.tiling_config import TilingConfig
from mflux.models.qwen21.latent_creator.qwen_image21_latent_creator import QwenImage21LatentCreator
from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit
from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
from mflux.utils.exif_orientation import open_oriented

from .. import config, crashlog
from . import GRID, PREVIEWS, outpaint, output_path, read_ahead, stream
from ..models import BY_ID
from .memory import GB, cap_mlx, low_plan, release_mlx

CONFIGS = {
    "qwen-image-2.1": ModelConfig.qwen_image_21,
    "qwen-image-2.1-turbo": ModelConfig.qwen_image_21_turbo,
}
# smallest cache that kept every case within ~10% of uncapped speed (2026-12-05: base 1024², Turbo 1360x768 and 2048²,
# edit, extend); 0 made edit and extend steps 45% slower; uncapped, the 2048² decode took 32 s instead of 10
CACHE_GB = 4
NO_CFG = {"qwen-image-2.1-turbo"}  # mflux's Turbo scheduler refuses any guidance but 1: an extend retry there only changes the seed


_FIT = np.load(Path(__file__).with_name("qwen_preview.npz"))  # scripts/fit_preview.py: 64 latent channels -> 4x4 RGB


def preview(latents, width: int, height: int) -> bytes:
    """A soft JPEG of the image so far, straight from the latents (no VAE): 1/4 of the final size."""
    gh, gw, b = height // 16, width // 16, int(_FIT["block"])
    lat = np.array(latents.astype(mx.float32)).reshape(gh * gw, 64)
    px = (lat @ _FIT["weight"] + _FIT["bias"]).reshape(gh, gw, b, b, 3).transpose(0, 2, 1, 3, 4).reshape(gh * b, gw * b, 3)
    buf = io.BytesIO()
    Image.fromarray(((np.clip(px, -1, 1) + 1) * 127.5).astype(np.uint8)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


def _guess(latents, prev, scheduler, t):
    """The model's current guess of the finished image, not the half-noisy latents: each step is an Euler step
    latents = prev + (sigma[t+1] - sigma[t]) * v, and the clean image is latents - sigma[t+1] * v. Early previews
    then show the picture instead of noise. Falls back to the latents when the scheduler has no sigmas."""
    sig = getattr(scheduler, "_sigmas", None)
    if prev is None or sig is None:
        return latents
    now, nxt = float(sig[t]), float(sig[t + 1])
    if nxt == now:
        return latents
    return latents - nxt * (latents - prev) / (nxt - now)


class _Progress:
    """mflux in-loop callback -> job progress and a live preview. Raising here (jobs.Cancelled) stops the loop."""

    def __init__(self, report, index, count, job=None, label=None):
        self.report, self.index, self.count, self.job, self.last, self.prev = report, index, count, job, 0.0, None
        self.label = label or f"Image {index + 1}/{count}"

    def call_in_loop(self, t, seed, prompt, latents, config, time_steps):
        if self.job and time.time() - self.last > 0.3:  # a few per second is plenty to watch
            PREVIEWS[self.job.id] = preview(_guess(latents, self.prev, config.scheduler, t), config.width, config.height)
            self.last = time.time()
        self.prev = latents
        done = (time_steps.n + 1) / max(1, time_steps.total)
        self.report((self.index + done) / self.count, f"{self.label} · step {time_steps.n + 1}/{time_steps.total}")


LOW_CACHE_GB = 1  # low-memory mode: the cache counts against a small Mac's memory; 1 GB kept the speed (2026-12-06)
EDIT_EXTRA_GB = 3  # an edit in low-memory mode peaked 2.7 GB above text to image (q8 16.3 GB, streamed 9.0; 2026-12-06)


class Engine:
    def __init__(self):
        self._models: dict[tuple, QwenImage21] = {}
        self._plan = None  # low-memory plan of the job being run (memory.low_plan): None, "q8" or "stream"
        self._files = None  # open weight files of a streamed model

    def _model(self, model_id: str, progress, edit: bool = False) -> QwenImage21 | QwenImage21Edit:
        precision, plan = config.settings()["image_precision"], self._plan
        key = (model_id, precision, edit, plan)
        cap_mlx()  # before loading and before every job: never take the memory macOS needs (engines/memory.py)
        if key not in self._models:
            # a precision or mode change replaces the loaded copy: the edit pipeline holds its own copy of the same
            # weights (plus the vision tower), and two copies would double the memory
            self.unload()
            quantize = None if precision == "bf16" else int(precision)
            snapshot = _snapshot(BY_ID[model_id].repo)
            if snapshot and not plan:  # low-memory mode reads only what each step needs, when it needs it
                read_ahead(sorted(snapshot.rglob("*.safetensors")), progress)
            # low-memory mode quantizes below itself: mflux's edit pipeline would quantize the (streamed) text encoder too
            qwen = (QwenImage21Edit if edit else QwenImage21)(quantize=None if plan else quantize, model_config=CONFIGS[model_id]())
            if plan:
                if not snapshot:
                    raise RuntimeError(f"{BY_ID[model_id].name} is not installed. Install it from the Models screen.")
                self._files = stream._Files()
                stream.mlx_text_encoder(qwen.text_encoder, snapshot, self._files)  # 14 GB -> one layer at a time
                if plan == "stream":  # read as stored (bf16): the full image, 44 dB (the tiled decode)
                    stream.mlx_transformer(qwen.transformer, snapshot, self._files)
                else:  # 8-bit unless 4-bit was chosen: 37 dB from the full image; 4-bit draws another picture
                    _quantize(qwen, 4 if precision == "4" else 8, progress)
                qwen.tiling_config = TilingConfig()  # the 1 MP decode took ~7 GB more in one piece
            self._models[key] = qwen
        return self._models[key]

    def run(self, job, model, progress):
        p, edit = job.params, job.params.get("edit_image") or job.params.get("extend") or "_refs" in job.params
        mp = 0 if edit else _snap(p.get("width", 1024)) * _snap(p.get("height", 1024)) / 1e6  # as engines.output_megapixels
        self._plan = low_plan(model, mp, EDIT_EXTRA_GB if edit else 0)
        if self._plan:
            job.params["low_memory"] = True  # the gallery and the time estimate tell these runs apart
        previous = mx.set_cache_limit((LOW_CACHE_GB if self._plan else CACHE_GB) * GB)
        try:
            if edit:
                return self._edit(job, model, progress)
            return self._generate(job, model, progress)
        finally:  # a job's freed working buffers stay in MLX's cache otherwise (~60 GB after an edit), under the next job
            mx.set_cache_limit(previous)
            release_mlx()

    def _generate(self, job, model, progress):
        p = job.params
        d = model.defaults
        progress(0, "Loading model")
        qwen = self._model(model.id, progress)
        count = max(1, min(8, int(p.get("count", 1))))
        seed = int(p.get("seed") if p.get("seed") not in (None, "", -1) else random.randrange(2**31))
        image = str(config.UPLOADS / p["image"]) if p.get("image") else None
        outputs = []
        for i in range(count):
            cb = _Progress(progress, i, count, job)
            qwen.callbacks.register(cb)
            try:
                result = qwen.generate_image(
                    seed=seed + i,
                    prompt=p["prompt"],
                    negative_prompt=p.get("negative_prompt") or None,
                    num_inference_steps=int(p.get("steps", d["steps"])),
                    guidance=float(p.get("guidance", d["guidance"])),
                    width=_snap(p.get("width", d["width"])),
                    height=_snap(p.get("height", d["height"])),
                    image_path=image,
                    image_strength=float(p["strength"]) if image and p.get("strength") is not None else None,
                )
            finally:
                qwen.callbacks.in_loop.remove(cb)
            out = output_path(job, "png", i)
            result.image.save(out)
            outputs.append(out)
            job.outputs.append(str(out.relative_to(config.OUTPUTS)))  # shown while the rest render; kept if cancelled
            progress((i + 1) / count, f"Image {i + 1} of {count} ready")
        job.params["seed"] = seed  # so the gallery can show and reuse it
        return outputs

    def _edit(self, job, model, progress):
        """Edit an uploaded photo by instruction; like run(), each result lands in job.outputs as soon as it is saved."""
        p, d = job.params, model.defaults
        prompt, mask, src = p.get("prompt", ""), None, None
        if "_refs" in p:  # an avatar: its references at a small budget (bigger ones pull the picture towards them)
            photos, budget = [Path(r) for r in p["_refs"]], AVATAR_REF_RESOLUTION
            width, height = int(p["width"]), int(p["height"])
        elif p.get("extend"):  # outpaint: the picture on a padded canvas, the model paints only the borders
            with open_oriented(_readable(config.UPLOADS / p["image"])) as im:
                src = im.convert("RGB")
            box = outpaint.canvas(src.width, src.height, p["extend"]["shape"])
            width, height = QwenImage21LatentCreator.dimensions(EDIT_RESOLUTION, box[0] / box[1])
            pad, mask = outpaint.work_canvas(src, box, (width, height))
            photos, budget, prompt = [pad], EDIT_RESOLUTION, outpaint.instruction(prompt)
            job.params["width"], job.params["height"] = box[:2]  # the result's real size: the original stays at its own
        else:
            photos, budget = [_readable(config.UPLOADS / p["edit_image"])], EDIT_RESOLUTION
            with open_oriented(photos[0]) as im:
                width, height = QwenImage21LatentCreator.dimensions(EDIT_RESOLUTION, im.width / im.height)
            job.params["width"], job.params["height"] = width, height  # the real output size, for the live preview and the gallery
        progress(0, "Loading model")
        qwen = self._model(model.id, progress, edit=True)
        count = 1 if src else max(1, min(8, int(p.get("count", 1))))
        tries = outpaint.TRIES if src else 1  # extend: up to 3 seeds, the first that passes outpaint.check wins
        faces = _faces(src) if src else None  # only an original with faces is checked for an extra one
        seed = int(p.get("seed") if p.get("seed") not in (None, "", -1) else random.randrange(2**31))
        guidance = float(p.get("guidance", d["guidance"]))
        outputs = []
        for i in range(count):
            best = None
            for k in range(tries):
                cb = _Progress(progress, i * tries + k, count * tries, job, f"Try {k + 1} of {tries}" if src else None)
                retry = k > 0 and guidance <= 1 and model.id not in NO_CFG
                qwen.callbacks.register(cb)
                try:
                    result = qwen.generate_image(
                        seed=seed + i + k,
                        prompt=prompt,
                        negative_prompt=outpaint.RETRY_NEGATIVE if retry else (p.get("negative_prompt") or "") if guidance > 1 else None,  # the edit pipeline needs one for guidance
                        num_inference_steps=int(p.get("steps", d["steps"])),
                        guidance=outpaint.RETRY_GUIDANCE if retry else guidance,
                        width=width,
                        height=height,
                        image_paths=[str(f) if isinstance(f, Path) else f for f in photos],  # the extend canvas is in memory
                        output_resolution=budget,
                        mask_image=mask,
                    )
                finally:
                    qwen.callbacks.in_loop.remove(cb)
                image = result.image.convert("RGB")  # the edit pipeline returns RGBA; a photo stays opaque
                if not src:
                    best = (image, None, seed)
                    break
                progress((i * tries + k + 1) / (count * tries), f"Checking try {k + 1}")  # also where Cancel lands between tries
                image = outpaint.composite(src, image, box)
                verdict = outpaint.check(image, box, faces and (faces, _faces(image) or 0))
                crashlog.log.info("job %s: extend try %d %s, score %s %s", job.id, k + 1, "passed" if verdict[0] else "failed", verdict[1], verdict[2])
                if best is None or verdict[1] < best[1][1]:
                    best = (image, verdict, seed + i + k)
                if verdict[0]:
                    break
            image, verdict, used = best
            if src:
                job.params["seed"], job.params["extend_tries"] = used, k + 1
                if not verdict[0]:
                    job.params["extend_note"] = f"No try passed the check ({verdict[2]}): kept the best of {tries}"
            out = output_path(job, "png", i + int(p.get("_index", 0)))
            image.save(out)
            outputs.append(out)
            job.outputs.append(str(out.relative_to(config.OUTPUTS)))
            progress((i + 1) / count, f"Edit {i + 1} of {count} ready")
        if not src:
            job.params["seed"] = seed
        return outputs

    def unload(self):
        self._models.clear()
        if getattr(self, "_files", None):  # engines made without __init__ in tests have none
            self._files.close()
            self._files = None
        release_mlx()


def _quantize(qwen, bits: int, progress) -> None:
    """The transformer in `bits`, quantized now one block at a time: left lazy, the first step quantized all of it at
    once (the bf16 copy and the quantized one together) and, under a small Mac's memory limit, took 4x longer."""
    from mlx import nn

    nn.quantize(qwen.transformer, bits=bits)  # the layers mflux quantizes (all Linear), group size 64 as mflux
    blocks = qwen.transformer.transformer_blocks
    for i, block in enumerate(blocks):
        mx.eval(block.parameters())
        progress(0, f"Loading model · {bits}-bit {round(100 * (i + 1) / len(blocks))}%")
    mx.eval(qwen.transformer.parameters())
    qwen.bits = bits  # recorded in the image's metadata, as mflux does


EDIT_RESOLUTION = 1024  # pixel budget of an edit (output ~1 MP); the size mflux validated the edit pipeline at
AVATAR_REF_RESOLUTION = 512  # pixel budget of an avatar's references (docs/AVATARS.md): enough for the face, frees the scene


def _faces(image) -> int | None:
    """Faces in a picture (FaceFusion's detector, a few seconds on the CPU), None without FaceFusion."""
    import tempfile

    from .. import avatars

    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        image.save(f.name)
        found = avatars.embed([Path(f.name)])
    return found[0]["faces"] if found else None


def _readable(path: Path) -> Path:
    """HEIC/HEIF photos (iPhone) are turned into PNG with macOS's own sips: Pillow cannot open them without a plugin."""
    if path.suffix.lower() not in (".heic", ".heif"):
        return path
    png = path.with_suffix(".png")
    if not png.exists():
        if subprocess.run(["sips", "-s", "format", "png", str(path), "--out", str(png)], capture_output=True, timeout=120).returncode:
            raise ValueError("This photo could not be read. Try a JPEG or PNG.")
    return png


def _snap(px) -> int:
    """Qwen-Image 2.1 works on 16 px tiles; round to the nearest multiple of 16 within 256..2048."""
    step, lo, hi = GRID["mlx_image"]
    return max(lo, min(hi, round(int(px) / step) * step))


def _snapshot(repo: str) -> Path | None:
    """The installed snapshot folder of a Hugging Face repo, or None (then mflux finds the files itself)."""
    from huggingface_hub import try_to_load_from_cache

    for probe in ("model_index.json", "config.json"):
        hit = try_to_load_from_cache(repo, probe)
        if isinstance(hit, str):
            return Path(hit).parent
    return None
