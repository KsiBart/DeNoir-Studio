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

Low-memory mode (memory.low_plan) has two plans. `mlx-q8` (docs/MLX_VIDEO.md, picked first where MLX runs): the
prompt is encoded once per clip by the MLX text encoder and freed, the transformer runs on MLX in 8-bit, its blocks
read per step from files prepared on first use (mlx_video.prequant), and MLX upsamples and decodes; diffusers only
schedules, conditions and keeps the long-video sound tail. `stream` (docs/LOW_MEMORY.md): the torch path with its
weights read block by block; used where MLX can't start.
"""

import collections
import io
import random
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, LTX2ConditionPipeline, LTX2ImageToVideoPipeline, LTX2LatentUpsamplePipeline, LTX2Pipeline
from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
from diffusers.pipelines.ltx2.latent_upsampler import LTX2LatentUpsamplerModel
from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT, DISTILLED_SIGMA_VALUES, LTX2_5_IMAGE_CRF, STAGE_2_DISTILLED_SIGMA_VALUES
from diffusers.utils import encode_video, load_image
from huggingface_hub import try_to_load_from_cache
from PIL import Image

from .. import config, crashlog
from . import GRID, MEMORY, PREVIEWS, clip_seconds, memory, opaque, output_path, overlap, read_ahead, stream, video_prompt
from .memory import cap_torch, empty_torch_cache, free_torch_modules, low_plan

# The snapshot folders the pipeline and the upsampler load (others in the repo, like diffusion_decoder, are unused).
PARTS = ("transformer", "text_encoder", "connectors", "vae", "audio_vae", "vocoder", "duration_head", "latent_upsampler")

UNGUIDED = dict(guidance_scale=1.0, audio_guidance_scale=1.0, stg_scale=0.0, audio_stg_scale=0.0,
                modality_scale=1.0, audio_modality_scale=1.0)

GB = 2**30
QUANT = "q8"  # the MLX plan: 8-bit is as close to torch as unquantized MLX; 4-bit breaks the text encoder (docs/MLX_VIDEO.md)
DECODER_GB = 5.5  # the MLX video decoder's own peak (weights and one tile); its buffer cache gets what the budget has left
ACTIVATIONS_GB = (4.5, 0.6)  # refine-stage activations of the MLX transformer, 1 GB cache included: at 5 s of 1280x704, per second above
PREPARE = (0.64, 0.36)  # the share of "Preparing" each part's files take (18.8 and 10.8 GB written)


def _snapshot(repo: str) -> Path:
    # Load from the local snapshot folder, never the repo id: given an id, diffusers downloads the whole 174 GB
    # repo, and with local_files_only it rejects a snapshot missing files we deliberately skip.
    index = try_to_load_from_cache(repo, "model_index.json")
    if not isinstance(index, str):
        raise RuntimeError(f"{repo} is not installed. Install it from the Models screen.")
    return Path(index).parent


class Engine:
    def __init__(self):
        self._t2v = self._i2v = self._cond = self._upsample = None
        self._offload = None
        self._files = None
        self._mlx = None  # the MLX plan's pipelines (shells around the MLX parts): (snapshot, t2v, i2v, cond)

    def _pipes(self, repo: str, progress, low: bool = False):
        offload = "stream" if low else config.settings()["video_cpu_offload"]
        if self._t2v is None or offload != self._offload:
            self.unload()
            cap_torch()
            # prompt_enhancer=None: optional component the installer doesn't download.
            snapshot = _snapshot(repo)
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

    def _mlx_pipes(self, snapshot: Path):
        """The MLX plan's diffusers pipelines: they schedule, condition and keep the sound tail; the MLX parts do the
        rest. No text encoder, vocoder or upsampler; the transformer, connectors and both VAEs are built without
        weights (their forwards are replaced per clip), except the VAEs' latent statistics and, once a clip starts
        from pictures, the video VAE's encoder (0.6 GB: _vae_encoder)."""
        import accelerate
        from diffusers import AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video, LTX2TextConnectors, LTX2VideoTransformer3DModel
        from safetensors import safe_open

        if self._mlx is None or self._mlx[0] != snapshot:
            self.unload()
            with accelerate.init_empty_weights():  # no memory: nothing of these is ever computed on torch
                vae = AutoencoderKLLTX2Video.from_config(AutoencoderKLLTX2Video.load_config(snapshot / "vae"))
                avae = AutoencoderKLLTX2Audio.from_config(AutoencoderKLLTX2Audio.load_config(snapshot / "audio_vae"))
                tr = LTX2VideoTransformer3DModel.from_config(LTX2VideoTransformer3DModel.load_config(snapshot / "transformer"))
                co = LTX2TextConnectors.from_config(LTX2TextConnectors.load_config(snapshot / "connectors"))
            free_torch_modules([tr, co])  # their buffers too: the pipeline only reads their configs and RoPE helpers
            for m, part in ((vae, "vae"), (avae, "audio_vae")):
                m.to(torch.bfloat16)
                with safe_open(next((snapshot / part).glob("*.safetensors")), "pt", device="mps") as f:
                    m.load_state_dict({k: f.get_tensor(k) for k in ("latents_mean", "latents_std")}, strict=False, assign=True)
            vae.enable_tiling()  # the start image is encoded in the same tiles as on the torch path
            parts = dict(scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(snapshot / "scheduler"), vae=vae, audio_vae=avae,
                         text_encoder=None, tokenizer=None, connectors=co, transformer=tr, vocoder=None)
            cond = _on_mps(LTX2ConditionPipeline)(**parts)
            cond.audio_scheduler = SoundScheduler.from_config(parts["scheduler"].config)
            self._mlx = (snapshot, _on_mps(LTX2Pipeline)(**parts), _on_mps(LTX2ImageToVideoPipeline)(**parts), cond)
        return self._mlx[1:]

    def _vae_encoder(self) -> None:
        """Load the video VAE's encoder into the MLX plan's pipelines (start image, a long video's tail and anchor)."""
        from safetensors import safe_open

        snapshot, vae = self._mlx[0], self._mlx[1].vae
        if any(t.device.type == "meta" for t in vae.encoder.parameters()):
            with safe_open(next((snapshot / "vae").glob("*.safetensors")), "pt", device="mps") as f:
                vae.load_state_dict({k: f.get_tensor(k) for k in f.keys() if k.startswith("encoder.")}, strict=False, assign=True)

    def _mlx_start(self, model, progress):
        """The MLX plan's first stage: its per-layer files written on first use (prequant), then its pipelines.
        None when MLX can't start on this Mac: the torch plan runs instead, and memory.low_plan stops offering it."""
        try:
            from .mlx_video import blocks, decode, prequant, text  # noqa: F401  (mlx and the vendored code import here)
        except Exception:  # noqa: BLE001
            memory.MLX_VIDEO = False
            crashlog.log.warning("the MLX video engine could not start; low-memory video uses the slower torch path", exc_info=True)
            progress(0, FALLBACK)
            return None
        from ..jobs import Cancelled  # jobs imports the engines

        snapshot = _snapshot(model.repo)
        if self._t2v is not None:  # a torch full pipeline (Low-memory mode just turned On): its memory goes before the writes
            self.unload()
        try:
            self._folders, start = [], 0.0
            for part, share in zip((prequant.TRANSFORMER, prequant.TEXT), PREPARE):
                self._folders.append(prequant.ensure(snapshot, QUANT, part=part, log=crashlog.log.info, progress=lambda f, stage, a=start, b=share:
                                                     progress(0, f"{stage} · {round((a + f * b) * 100)}%")))
                start += share
            return snapshot, *self._mlx_pipes(snapshot)
        except Cancelled:
            raise
        except prequant.NoSpace:  # this job only: the next one tries again once there is room
            crashlog.log.warning("no room for the MLX video files; this video uses the slower torch path", exc_info=True)
        except Exception:  # noqa: BLE001  (e.g. a diffusers update the weightless pipelines no longer fit)
            memory.MLX_VIDEO = False
            crashlog.log.warning("the MLX video engine could not start; low-memory video uses the slower torch path", exc_info=True)
        progress(0, FALLBACK)
        return None

    def run(self, job, model, progress):
        p, d = job.params, model.defaults
        progress(0, "Loading model")
        plan = low_plan(model, seconds=clip_seconds(job))  # as the queue's memory.need decided
        if plan:
            job.params["low_memory"] = True  # the gallery and the time estimate tell these runs apart
        mlx = self._mlx_start(model, progress) if plan and plan.startswith("mlx") else None
        if mlx:
            snapshot, t2v, i2v, cond = mlx
            if p.get("image") or p.get("tail"):
                self._vae_encoder()
        else:
            t2v, i2v, upsample = self._pipes(model.repo, progress, bool(plan))
            cond = self._cond
        low, sound = bool(plan), cond.audio_scheduler
        MEMORY["ltx_video"] = torch.mps.current_allocated_memory()
        fast = bool(p.get("fast"))
        seed = int(p.get("seed") if p.get("seed") not in (None, "", -1) else random.randrange(2**31))
        fps = float(p.get("fps", d["fps"]))
        frames = (int(p.get("frames", d["frames"])) - 1) // 8 * 8 + 1  # LTX needs 8n+1 frames
        width, height = _snap(p.get("width", d["width"])), _snap(p.get("height", d["height"]))
        stages = [("", DISTILLED_SIGMA_VALUES)] if fast else [("Draft", DISTILLED_SIGMA_VALUES), ("Refine", STAGE_2_DISTILLED_SIGMA_VALUES)]
        total = sum(len(s) for _, s in stages)
        done = [0]
        share = 0.85 if mlx else 0.95  # of the bar: the steps; MLX decodes with its own progress after them

        def on_step(name, n):
            def cb(pipe, i, t, kwargs):
                torch.mps.synchronize()  # Metal queues work asynchronously: without this the bar races ahead of the GPU
                done[0] += 1
                progress(done[0] / total * share, f"{name + ' · ' if name else ''}step {i + 1}/{n}")
                if (low and i + 1 == n) or (mlx and i == 0):  # the stage's cached buffers go before the decode or the next
                    empty_torch_cache()  # stage allocates; on MLX also the VAE encode's, which torch kept after step 1
                return kwargs
            return cb

        # The MLX plan has no torch text encoder for diffusers to read the start picture's CRF off (it would use 33).
        crf = {"crf": LTX2_5_IMAGE_CRF} if mlx else {}
        image = load_image(opaque(str(config.UPLOADS / p["image"]))) if p.get("image") else None  # a cut-out starts on white
        pipe, start = (i2v, {"image": image} | ({"image_crf": LTX2_5_IMAGE_CRF} if mlx else {})) if image is not None else (t2v, {})
        sound.prefix = None
        if p.get("last_frame"):  # long_video.py: every clip through the condition pipeline, whose sound scheduler keeps the tail
            pipe, start = cond, {"conditions": [LTX2VideoCondition(frames=image, index=0, **crf)] if image is not None else None}
        if p.get("tail"):  # long_video.py: the clip opens on the previous clip's last second, picture and sound
            with np.load(config.UPLOADS / Path(p["tail"]).name) as t:
                pipe, start = cond, {"conditions": [LTX2VideoCondition(frames=t["frames"], index=0)]}
                sound.prefix = torch.from_numpy(t["audio"]).to("mps")
            sound.noise = torch.randn(sound.prefix.shape, generator=torch.Generator("mps").manual_seed(seed), device="mps")
            if p.get("anchor"):  # who and where, from the very start: a keyframe inside the repeated second, whose
                # frames the join drops, so it steers the faces and the place without showing (2026-12-06: faces
                # 0.68-0.55 ArcFace to the start image over clips 2-5 instead of 0.59-0.49, saturation 16 not 12).
                # A 60 s walk (2026-12-06, late) kept walking on through new benches and lamps: no pull back at any join.
                first = load_image(opaque(str(config.UPLOADS / Path(p["anchor"]).name)))
                start["conditions"].append(LTX2VideoCondition(frames=first, index=(overlap(fps) - 1) // 8 - 1, **crf))
        shared = dict(frame_rate=fps, num_frames=frames, generator=torch.Generator("mps").manual_seed(seed),
                      return_dict=False, **UNGUIDED, **start)
        if mlx:
            job.params["seed"] = seed
            return self._clip_mlx(job, snapshot, pipe, shared, width, height, fast, on_step, progress, done, total)
        shared |= dict(prompt=video_prompt(p.get("prompt")), negative_prompt=p.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT)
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
            raise RuntimeError(NO_MEMORY) from None
        finally:
            empty_torch_cache()  # give the activations back so the next job (or another app) gets the memory
            MEMORY["ltx_video"] = torch.mps.current_allocated_memory()
        progress(0.97, "Encoding video")
        out = output_path(job, "mp4")
        with _removed_on_failure(out):
            encode_video(video[0], fps=fps, output_path=str(out), audio=audio[0].float().cpu(),
                         audio_sample_rate=t2v.vocoder.config.output_sampling_rate)
        job.params["seed"] = seed
        if p.get("last_frame"):  # long_video.py: the next clip starts from this tail, never through the video codec
            return [out, _tail(job, t2v, sound, (video[0][-overlap(fps):] * 255).round().clip(0, 255).astype("uint8"), frames, fps)]
        return [out]

    def _clip_mlx(self, job, snapshot: Path, pipe, shared: dict, width: int, height: int, fast: bool, on_step, progress, done, total):
        """One clip on the MLX plan (docs/MLX_VIDEO.md): the prompt once (MLX text encoder, freed before the
        transformer), the denoising steps through diffusers with the MLX transformer streamed from its 8-bit block
        files, the x2 upsample and the decode on MLX, the frames straight into the MP4 a few at a time."""
        import mlx.core as mx

        from .mlx_video import blocks, decode, text
        from .mlx_video import transformer as T

        p, fps, frames = job.params, shared["frame_rate"], shared["num_frames"]
        # 1. the prompt, once for both stages; nothing of the encoder or the connectors stays
        memory.release_mlx()  # a long video's previous clip: its decode buffers go back before anything is sized
        empty_torch_cache()
        _settle()
        before = _footprint()
        enc = text.encode(snapshot, [video_prompt(p.get("prompt"))], QUANT, self._folders[1],
                          log=lambda _: progress(0, "Loading model · reading the prompt"))
        streamer, previous = None, None
        try:  # from here the stand-in, the limits and the prompt are undone however the clip ends
            _settle(before)  # macOS takes freed Metal memory back ~3 s later: the transformer must not load on top of it
            progress(0, "Loading model")
            pipe.connectors.forward = lambda *a, **k: (enc["video"], enc["audio"], enc["mask"])
            shared |= dict(prompt_embeds=enc["video"], prompt_attention_mask=enc["mask"])  # placeholders: the stand-in above ignores them
            # 2. the transformer: as many blocks resident as the budget holds beside the activations, the rest read per step
            budget = memory.cap_mlx() or memory.usable()
            cap_torch()
            folder = self._folders[0]
            seconds = (frames - 1) / fps
            seconds += memory.CONDITION_S if p.get("tail") else 0  # a long video's later clip also carries the previous second
            act = (ACTIVATIONS_GB[0] + ACTIVATIONS_GB[1] * max(0.0, seconds - 5)) * width * height / (1280 * 704) * GB
            layers = len(list(folder.glob("block*.safetensors")))
            resident = blocks.resident_for(budget, _footprint() + (folder / "top.safetensors").stat().st_size, int(act),
                                           (folder / "block00.safetensors").stat().st_size, layers)
            crashlog.log.info("video on MLX: %d of %d blocks resident, budget %.1f GB, activations %.1f GB", resident, layers, budget / GB, act / GB)
            previous = mx.set_cache_limit(1 * GB)  # freed streamed blocks must not pile up in MLX's cache
            streamer = blocks.Streamer(snapshot, folder, QUANT, resident)
            if resident:
                mx.set_wired_limit(min(streamer.resident_bytes() + 2 * GB, budget))
            T.install(pipe.transformer, T.TorchShim(streamer.model, streamer.provider, streamer.after))
            if fast:
                latents, audio = pipe(width=width, height=height, sigmas=DISTILLED_SIGMA_VALUES, output_type="latent",
                                      callback_on_step_end=on_step("", len(DISTILLED_SIGMA_VALUES)), **shared)
            else:
                latents, audio = pipe(width=width // 2, height=height // 2, sigmas=DISTILLED_SIGMA_VALUES, output_type="latent",
                                      callback_on_step_end=on_step("Draft", len(DISTILLED_SIGMA_VALUES)), **shared)
                mx.clear_cache()
                draft_preview_mlx(job, snapshot, latents)
                progress(done[0] / total * 0.85, "Upscaling")
                up = decode.load_upsampler(snapshot / "latent_upsampler")
                latents = decode.upsample(up, latents)
                del up
                mx.clear_cache()
                latents, audio = pipe(width=width, height=height, latents=latents, audio_latents=audio, sigmas=STAGE_2_DISTILLED_SIGMA_VALUES,
                                      noise_scale=STAGE_2_DISTILLED_SIGMA_VALUES[0], output_type="latent",
                                      callback_on_step_end=on_step("Refine", len(STAGE_2_DISTILLED_SIGMA_VALUES)), **shared)
        except RuntimeError as e:
            if not any(s in str(e).lower() for s in ("out of memory", "malloc", "resource limit")):
                raise
            raise RuntimeError(NO_MEMORY) from None
        finally:  # the streamer and the prompt go before the decode, which needs their room (and on cancel or failure)
            for m in (pipe.transformer, pipe.connectors):
                m.__dict__.pop("forward", None)
            del streamer, enc
            shared.pop("prompt_embeds", None)
            shared.pop("prompt_attention_mask", None)
            mx.set_wired_limit(0)
            if previous is not None:
                mx.set_cache_limit(previous)
            mx.clear_cache()
            empty_torch_cache()
        # 3. sound first (small), then the picture a few frames at a time straight into the MP4
        progress(0.85, "Decoding video")
        wave, rate = _sound_mlx(snapshot, audio)
        dec = decode.load_video_decoder(snapshot / "vae")
        # the decoder's buffer cache gets what is left of the budget: 2 GB is 4x slower than unbounded (docs/MLX_VIDEO.md)
        cache = max(0.5, (budget - _footprint() - DECODER_GB * GB) / GB)
        crashlog.log.info("video on MLX: decode cache %.1f GB", cache)
        keep = overlap(fps) if p.get("last_frame") else 0
        tail: collections.deque = collections.deque()

        def chunks():
            sent = 0
            for chunk in decode.decode_video(dec, latents, cache):
                sent += len(chunk)
                progress(0.85 + 0.14 * sent / frames, f"Decoding video · {sent * 100 // frames}%")  # Cancel stops here
                if keep:  # the last `keep` frames, for the next clip of a long video
                    _keep_last(tail, chunk, keep)
                yield chunk

        out = output_path(job, "mp4")
        try:
            with _removed_on_failure(out):
                encode_video(chunks(), fps=fps, output_path=str(out), audio=wave, audio_sample_rate=rate)
        finally:
            del dec
            mx.clear_cache()
            MEMORY["ltx_video"] = torch.mps.current_allocated_memory() + mx.get_active_memory()
        if keep:
            return [out, _tail(job, pipe, pipe.audio_scheduler, torch.cat(list(tail))[-keep:].numpy(), frames, fps)]
        return [out]

    def unload(self):
        pipes = [p for p in (self._t2v, self._upsample) if p is not None]  # _i2v and _cond share _t2v's modules
        if getattr(self, "_mlx", None):  # engines made without __init__ in tests have none
            pipes.append(self._mlx[1])  # the VAE's encoder and statistics; the rest holds no weights
        self._t2v = self._i2v = self._cond = self._upsample = self._mlx = None
        MEMORY.pop("ltx_video", None)
        free_torch_modules(m for p in pipes for m in p.components.values() if isinstance(m, torch.nn.Module))
        if getattr(self, "_files", None):  # engines made without __init__ in tests have none
            self._files.close()
            self._files = None
        import gc
        import sys

        gc.collect()
        empty_torch_cache()
        if "mlx.core" in sys.modules:
            sys.modules["mlx.core"].clear_cache()


NO_MEMORY = "Not enough memory for this video. Try fewer seconds, a smaller shape, or Fast mode."
FALLBACK = "Loading model · using the slower low-memory engine"


def _on_mps(cls):
    """cls for pipelines whose modules hold no weights (meta device): diffusers would read its device off them."""
    return type(cls.__name__, (cls,), {"_execution_device": property(lambda self: torch.device("mps"))})


def _footprint() -> int:
    import psutil

    return memory._footprint(psutil.Process())


def _settle(before: int = 0, timeout: float = 5.0) -> None:
    """Wait until this process's footprint is back near `before`, or stops falling (freed Metal memory returns to
    macOS ~3 s late), at most `timeout` seconds."""
    start, last = time.monotonic(), _footprint()
    while last > before + GB and time.monotonic() < start + timeout:
        time.sleep(0.5)
        if (now := _footprint()) > last - GB // 8 and time.monotonic() > start + 3:  # the lag is over, no longer falling
            return
        last = now


class _removed_on_failure:
    """The MP4 being written is deleted if writing it fails or is cancelled: no half file in outputs."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        return self.path

    def __exit__(self, kind, *_):
        if kind is not None:
            self.path.unlink(missing_ok=True)
        return False


def _tail(job, pipe, sound, frames, n_frames: int, fps: float) -> Path:
    """long_video.py: the last frames (uint8) and the sound latents from where the first of them is shown, as .npz."""
    per_s = pipe.audio_sampling_rate / pipe.audio_hop_length / pipe.audio_vae_temporal_compression_ratio  # 25 at 16 kHz
    tail = output_path(job, "npz", 1)
    with open(tail, "wb") as f:
        np.savez(f, frames=frames, audio=sound.last[:, round((n_frames - len(frames)) / fps * per_s):].float().cpu().numpy())
    return tail


def _keep_last(tail: collections.deque, chunk, keep: int) -> None:
    """Add a decoded chunk to `tail` and drop the oldest chunks the last `keep` frames no longer reach: torch.cat(tail)[-keep:]
    is then the stream's last `keep` frames, holding only a chunk or two in memory."""
    tail.append(chunk)
    while sum(map(len, tail)) - len(tail[0]) >= keep:
        tail.popleft()


def _sound_mlx(snapshot: Path, latents) -> tuple:
    """The clip's sound from its (denormalized) audio latents on MLX: (waveform [2, samples] float32, sample rate)."""
    import mlx.core as mx

    from .mlx_video import decode

    aud, voc = decode.load_audio_decoder(snapshot / "audio_vae"), decode.load_vocoder(snapshot / "vocoder")
    try:
        return decode.decode_audio(aud, voc, latents)[0], voc.sample_rate
    finally:
        del aud, voc
        mx.clear_cache()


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


def draft_preview_mlx(job, snapshot: Path, latents) -> None:
    """draft_preview on the MLX plan: the first latent frame through the MLX video decoder, loaded for it and freed."""
    try:
        import mlx.core as mx

        from .mlx_video import decode

        dec = decode.load_video_decoder(snapshot / "vae")
        try:
            buf = io.BytesIO()
            Image.fromarray(decode.first_frame(dec, latents)).save(buf, "JPEG", quality=82)
            PREVIEWS[job.id] = buf.getvalue()
        finally:  # the decoder's memory goes back before the refine stage, also when the preview fails
            del dec
            mx.clear_cache()
    except Exception:  # noqa: BLE001
        crashlog.log.warning("video draft preview failed", exc_info=True)


def _snap(px) -> int:
    """64 px blocks: quality mode drafts at half size, and LTX needs multiples of 32 there."""
    step, lo, hi = GRID["ltx_video"]
    return max(lo, min(hi, round(int(px) / step) * step))
