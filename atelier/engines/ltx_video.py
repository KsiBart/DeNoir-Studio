"""Video (with sound) from LTX-2.5 through diffusers on the Apple GPU (PyTorch MPS).

LTX-2.5-Diffusers' default `transformer/` is the DISTILLED model. It runs on fixed sigma schedules, unguided
(guidance 1, STG and modality guidance off), as its model card says; a step count or classifier-free guidance
"quietly costs quality". Two modes, both from the model card:

  quality (default)  two-stage: 8 sigmas at half resolution, x2 latent upsample, 3-sigma refine at full resolution
  fast               one stage: 8 sigmas at full resolution

Params: prompt (optional with image: engines.video_prompt), negative_prompt, width, height, frames, fps, seed, fast, image (uploaded start frame: image-to-video),
last_frame (also return the clip's tail for the next clip: long_video.py), tail (an upload: start from the previous
clip's tail, long_video.py), anchor (an upload: the long video's first picture, shown to every later clip as well).
The whole pipeline stays on the GPU: on 128 GB+ Macs no CPU offload is needed.

Do not add the repo's distilled LoRA: it is for the full (SFT) transformer; on the distilled one it gave dark,
blocky frames that ignored the prompt (2026-12-03).
"""

import io
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, LTX2ConditionPipeline, LTX2ImageToVideoPipeline, LTX2LatentUpsamplePipeline, LTX2Pipeline
from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
from diffusers.pipelines.ltx2.latent_upsampler import LTX2LatentUpsamplerModel
from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT, DISTILLED_SIGMA_VALUES, STAGE_2_DISTILLED_SIGMA_VALUES
from diffusers.utils import encode_video, load_image
from huggingface_hub import try_to_load_from_cache
from PIL import Image

from .. import config, crashlog
from . import GRID, MEMORY, PREVIEWS, clip_seconds, opaque, output_path, overlap, read_ahead, stream, video_prompt
from .memory import cap_torch, empty_torch_cache, free_torch_modules, low_plan

# The snapshot folders the pipeline and the upsampler load (others in the repo, like diffusion_decoder, are unused).
PARTS = ("transformer", "text_encoder", "connectors", "vae", "audio_vae", "vocoder", "duration_head", "latent_upsampler")

UNGUIDED = dict(guidance_scale=1.0, audio_guidance_scale=1.0, stg_scale=0.0, audio_stg_scale=0.0,
                modality_scale=1.0, audio_modality_scale=1.0)


class Engine:
    def __init__(self):
        self._t2v = self._i2v = self._cond = self._upsample = None
        self._offload = None
        self._files = None

    def _pipes(self, repo: str, progress, low: bool = False):
        offload = "stream" if low else config.settings()["video_cpu_offload"]
        if self._t2v is None or offload != self._offload:
            self.unload()
            cap_torch()
            # Load from the local snapshot folder, never the repo id: given an id, diffusers downloads the whole 174 GB
            # repo, and with local_files_only it rejects a snapshot missing files we deliberately skip.
            # prompt_enhancer=None: optional component the installer doesn't download.
            index = try_to_load_from_cache(repo, "model_index.json")
            if not isinstance(index, str):
                raise RuntimeError(f"{repo} is not installed. Install it from the Models screen.")
            snapshot = Path(index).parent
            if low:
                pipe = self._streamed(snapshot, progress)
            else:
                read_ahead([f for part in PARTS for f in sorted((snapshot / part).glob("*.safetensors"))], progress)
                progress(0, "Loading model · preparing the GPU")
                # `dtype`, not `torch_dtype`: diffusers 0.43 ignores the old name here and loads float32 (2x memory).
                pipe = LTX2Pipeline.from_pretrained(str(snapshot), dtype=torch.bfloat16, prompt_enhancer=None)
            # Metal has no float64; LTX computes its RoPE frequencies in float64 by default. float32 is plenty there.
            for part in (pipe.transformer, pipe.connectors):
                for module in part.modules():
                    if getattr(module, "double_precision", False):
                        module.double_precision = False
            # Decode in spatial and temporal tiles. Decoding 121 frames at 1280×704 in one piece exhausted 256 GB
            # of memory (2026-12-03); tiles keep the decoder's memory bounded at any length or size.
            pipe.vae.enable_tiling()
            pipe.vae.use_framewise_decoding = True
            upsampler = LTX2LatentUpsamplerModel.from_pretrained(str(snapshot / "latent_upsampler"), dtype=torch.bfloat16)
            if offload == "stream":
                pass  # _streamed put everything in place
            elif offload:  # sub-models visit the GPU only while they run: slower, far less memory
                pipe.enable_model_cpu_offload(device="mps")
            else:
                pipe.to("mps")
            self._upsample = LTX2LatentUpsamplePipeline(vae=pipe.vae, latent_upsampler=upsampler.to("mps"))
            self._t2v, self._offload = pipe, offload
            # Same weights, no second copy. dtype is required: without it from_pipe converts the SHARED modules to
            # float32 in place (66 -> 182 GB, 2026-12-03), which made video slow and ran the Mac out of memory.
            self._i2v = LTX2ImageToVideoPipeline.from_pipe(pipe, dtype=torch.bfloat16)
            self._cond = LTX2ConditionPipeline.from_pipe(pipe, dtype=torch.bfloat16)  # a long video's later clips
            # as the pipeline's own copy of the scheduler, plus the tail (LTX2Pipeline and the image one always copy theirs)
            self._cond.audio_scheduler = SoundScheduler.from_config(pipe.scheduler.config)
        return self._t2v, self._i2v, self._upsample

    def _streamed(self, snapshot: Path, progress):
        """Low-memory mode (docs/LOW_MEMORY.md): the text encoder's layers, the connectors and the transformer's blocks
        (62 of the 66 GB) are read from the drive one block at a time while they run (engines/stream.py); the VAEs,
        vocoder and the small parts load as usual."""
        import accelerate
        import transformers
        from diffusers import LTX2TextConnectors, LTX2VideoTransformer3DModel  # the class from_pipe checks for

        progress(0, "Loading model · low-memory mode")
        pipe = LTX2Pipeline.from_pretrained(str(snapshot), dtype=torch.bfloat16, prompt_enhancer=None,
                                            text_encoder=None, transformer=None, connectors=None)
        pipe.to("mps")
        with accelerate.init_empty_weights():  # no memory: the tensors arrive per block from the files
            te = getattr(transformers, "Gemma4UnifiedForConditionalGeneration")(transformers.AutoConfig.from_pretrained(snapshot / "text_encoder"))
            tr = LTX2VideoTransformer3DModel.from_config(LTX2VideoTransformer3DModel.load_config(snapshot / "transformer"))
            co = LTX2TextConnectors.from_config(LTX2TextConnectors.load_config(snapshot / "connectors"))
        for m in (te, tr, co):
            m.eval()
        self._files = files = stream._Files()
        lm = te.model.language_model  # only the language model runs; the unused vision tower stays empty
        stream.TorchModel(lm, snapshot / "text_encoder", [(lm.embed_tokens, "embed_tokens.")] +
                          [(layer, f"layers.{i}.") for i, layer in enumerate(lm.layers)], files,
                          rename=lambda k: k.removeprefix("model.language_model."))
        stream.TorchModel(tr, snapshot / "transformer", [(b, f"transformer_blocks.{i}.") for i, b in enumerate(tr.transformer_blocks)], files)
        stream.TorchModel(co, snapshot / "connectors", [(co.video_text_proj_in, "video_text_proj_in."), (co.audio_text_proj_in, "audio_text_proj_in.")] +
                          [(b, f"{c}.transformer_blocks.{i}.") for c in ("video_connector", "audio_connector") for i, b in enumerate(getattr(co, c).transformer_blocks)], files)
        pipe.register_modules(text_encoder=te, transformer=tr, connectors=co)
        return pipe

    def run(self, job, model, progress):
        p, d = job.params, model.defaults
        progress(0, "Loading model")
        low = bool(low_plan(model, seconds=clip_seconds(job)))  # as the queue's memory.need decided
        if low:
            job.params["low_memory"] = True  # the gallery and the time estimate tell these runs apart
        t2v, i2v, upsample = self._pipes(model.repo, progress, low)
        cond, sound = self._cond, self._cond.audio_scheduler
        MEMORY["ltx_video"] = torch.mps.current_allocated_memory()
        fast = bool(p.get("fast"))
        seed = int(p.get("seed") if p.get("seed") not in (None, "", -1) else random.randrange(2**31))
        fps = float(p.get("fps", d["fps"]))
        frames = (int(p.get("frames", d["frames"])) - 1) // 8 * 8 + 1  # LTX needs 8n+1 frames
        width, height = _snap(p.get("width", d["width"])), _snap(p.get("height", d["height"]))
        stages = [("", DISTILLED_SIGMA_VALUES)] if fast else [("Draft", DISTILLED_SIGMA_VALUES), ("Refine", STAGE_2_DISTILLED_SIGMA_VALUES)]
        total = sum(len(s) for _, s in stages)
        done = [0]

        def on_step(name, n):
            def cb(pipe, i, t, kwargs):
                torch.mps.synchronize()  # Metal queues work asynchronously: without this the bar races ahead of the GPU
                done[0] += 1
                progress(done[0] / total * 0.95, f"{name + ' · ' if name else ''}step {i + 1}/{n}")
                if low and i + 1 == n:  # the stage's cached buffers go before the decode or the next stage allocates
                    empty_torch_cache()
                return kwargs
            return cb

        image = load_image(opaque(str(config.UPLOADS / p["image"]))) if p.get("image") else None  # a cut-out starts on white
        pipe, start = (i2v, {"image": image}) if image is not None else (t2v, {})
        sound.prefix = None
        if p.get("last_frame"):  # long_video.py: every clip through the condition pipeline, whose sound scheduler keeps the tail
            pipe, start = cond, {"conditions": [LTX2VideoCondition(frames=image, index=0)] if image is not None else None}
        if p.get("tail"):  # long_video.py: the clip opens on the previous clip's last second, picture and sound
            with np.load(config.UPLOADS / Path(p["tail"]).name) as t:
                pipe, start = cond, {"conditions": [LTX2VideoCondition(frames=t["frames"], index=0)]}
            if p.get("anchor"):  # who and where, from the very start: a keyframe inside the repeated second, whose
                # frames the join drops, so it steers the faces and the place without showing (2026-12-06: faces
                # 0.68-0.55 ArcFace to the start image over clips 2-5 instead of 0.59-0.49, saturation 16 not 12).
                # shortcut: measured on a man standing at a ferry railing; check a walking shot before trusting it there
                first = load_image(opaque(str(config.UPLOADS / Path(p["anchor"]).name)))
                start["conditions"].append(LTX2VideoCondition(frames=first, index=(overlap(fps) - 1) // 8 - 1))
                sound.prefix = torch.from_numpy(t["audio"]).to("mps")
                sound.noise = torch.randn(sound.prefix.shape, generator=torch.Generator("mps").manual_seed(seed), device="mps")
        shared = dict(prompt=video_prompt(p.get("prompt")), negative_prompt=p.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT,
                      frame_rate=fps, num_frames=frames, generator=torch.Generator("mps").manual_seed(seed),
                      return_dict=False, **UNGUIDED, **start)
        cap_torch()
        try:
            if fast:
                video, audio = pipe(width=width, height=height, sigmas=DISTILLED_SIGMA_VALUES, output_type="np",
                                    callback_on_step_end=on_step("", len(DISTILLED_SIGMA_VALUES)), **shared)
            else:
                # One generator across both stages, so stage 2 continues the noise stream (model card recipe). Stage 2 is
                # told its size: the condition pipeline sizes its mask from width/height, not from the latents.
                latents, audio_latents = pipe(width=width // 2, height=height // 2, sigmas=DISTILLED_SIGMA_VALUES,
                                              output_type="latent", callback_on_step_end=on_step("Draft", len(DISTILLED_SIGMA_VALUES)), **shared)
                draft_preview(job, pipe, latents)  # before "Upscaling": the Video screen asks for it once the draft is done
                progress(done[0] / total * 0.95, "Upscaling")
                latents = upsample(latents=latents, output_type="latent", return_dict=False)[0]
                video, audio = pipe(width=width, height=height, latents=latents, audio_latents=audio_latents, sigmas=STAGE_2_DISTILLED_SIGMA_VALUES,
                                    noise_scale=STAGE_2_DISTILLED_SIGMA_VALUES[0], output_type="np",
                                    callback_on_step_end=on_step("Refine", len(STAGE_2_DISTILLED_SIGMA_VALUES)), **shared)
        except RuntimeError as e:
            if "out of memory" not in str(e):
                raise
            raise RuntimeError("Not enough memory for this video. Try fewer seconds, a smaller shape, or Fast mode.") from None
        finally:
            empty_torch_cache()  # give the activations back so the next job (or another app) gets the memory
            MEMORY["ltx_video"] = torch.mps.current_allocated_memory()
        progress(0.97, "Encoding video")
        out = output_path(job, "mp4")
        encode_video(video[0], fps=fps, output_path=str(out), audio=audio[0].float().cpu(),
                     audio_sample_rate=t2v.vocoder.config.output_sampling_rate)
        job.params["seed"] = seed
        if p.get("last_frame"):  # long_video.py: the next clip starts from this tail, never through the video codec
            n = overlap(fps)
            per_s = t2v.audio_sampling_rate / t2v.audio_hop_length / t2v.audio_vae_temporal_compression_ratio  # 25 at 16 kHz
            tail = output_path(job, "npz", 1)
            with open(tail, "wb") as f:  # the last n frames and the sound latents from where the first of them is shown
                np.savez(f, frames=(video[0][-n:] * 255).round().clip(0, 255).astype("uint8"),
                         audio=sound.last[:, round((frames - n) / fps * per_s):].float().cpu().numpy())
            return [out, tail]
        return [out]

    def unload(self):
        pipes = [p for p in (self._t2v, self._upsample) if p is not None]  # _i2v and _cond share _t2v's modules
        self._t2v = self._i2v = self._cond = self._upsample = None
        MEMORY.pop("ltx_video", None)
        free_torch_modules(m for p in pipes for m in p.components.values() if isinstance(m, torch.nn.Module))
        if getattr(self, "_files", None):  # engines made without __init__ in tests have none
            self._files.close()
            self._files = None
        import gc

        gc.collect()
        empty_torch_cache()


class SoundScheduler(FlowMatchEulerDiscreteScheduler):
    """The pipelines' audio scheduler, plus a long video's sound continuity. LTX conditions the picture on frames but
    the sound on nothing, so a later clip's first second of sound latents is held on the previous clip's last second:
    after every step they are replaced by the known latents noised to the step's level (RePaint-style). `last` keeps the
    finished latents (packed, normalized), which the next clip's tail is cut from."""

    prefix = noise = last = None

    def step(self, model_output, timestep, sample, *args, **kwargs):
        out = super().step(model_output, timestep, sample, *args, **kwargs)
        x = out[0] if isinstance(out, tuple) else out.prev_sample
        if self.prefix is not None:
            n, sigma = min(self.prefix.shape[1], x.shape[1]), self.sigmas[self.step_index].to(x.device, x.dtype)
            x[:, :n] = (self.prefix[:, :n] * (1 - sigma) + self.noise[:, :n] * sigma).to(x.dtype)
        self.last = x
        return out


def draft_preview(job, pipe, latents) -> None:
    """The draft's first frame (half size) as a JPEG in PREVIEWS, shown on the Video screen while the clip is upscaled
    and refined. One latent frame through the VAE: a second or so. A preview must never fail the job."""
    try:
        vae = pipe.vae
        first = latents[:, :, :1].to(vae.dtype)  # [B, C, F, H, W], denormalized (output_type="latent")
        t = torch.zeros(first.shape[0], device=first.device, dtype=first.dtype) if vae.config.timestep_conditioning else None
        with torch.inference_mode():
            frame = vae.decode(first, t, return_dict=False)[0]  # [B, 3, F, H, W] in -1..1
        px = ((frame[0, :, 0].float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        buf = io.BytesIO()
        Image.fromarray(px).save(buf, "JPEG", quality=82)
        PREVIEWS[job.id] = buf.getvalue()
    except Exception:  # noqa: BLE001
        crashlog.log.warning("video draft preview failed", exc_info=True)


def _snap(px) -> int:
    """64 px blocks: quality mode drafts at half size, and LTX needs multiples of 32 there."""
    step, lo, hi = GRID["ltx_video"]
    return max(lo, min(hi, round(int(px) / step) * step))
