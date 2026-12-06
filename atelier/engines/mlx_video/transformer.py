"""LTX-2.5's denoising transformer on MLX, loading the installed diffusers weights (docs/MLX_VIDEO.md).

The blocks, attention, RoPE and AdaLN are ltx-core-mlx's (dgrauet/ltx-2-mlx, MIT): a maintained MLX port of the
Lightricks reference. This file adds what it lacks for DeNoir: the key map from the diffusers files the app already
has (no download, no conversion), diffusers' forward semantics (timestep scaling, cross-modality timesteps, coords),
8-/4-bit and mixed quantization at load, and a shim so the diffusers pipeline calls it like its torch transformer.
"""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from .vendor.ltx_core_mlx.model.transformer.adaln import PerTokenAdaLNParams
from .vendor.ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig
from .vendor.ltx_core_mlx.model.transformer.rope import precompute_rope_freqs
from .vendor.ltx_core_mlx.model.transformer.timestep_embedding import get_timestep_embedding
from mlx.utils import tree_flatten, tree_unflatten

from .. import stream

DT = mx.bfloat16

# diffusers top-level module -> ltx-core (= Lightricks reference) name; the inverse of diffusers'
# convert_ltx2_transformer_to_diffusers
TOP = {"proj_in": "patchify_proj", "audio_proj_in": "audio_patchify_proj",
       "time_embed": "adaln_single", "audio_time_embed": "audio_adaln_single",
       "prompt_adaln": "prompt_adaln_single", "audio_prompt_adaln": "audio_prompt_adaln_single",
       "av_cross_attn_video_scale_shift": "av_ca_video_scale_shift_adaln_single",
       "av_cross_attn_audio_scale_shift": "av_ca_audio_scale_shift_adaln_single",
       "av_cross_attn_video_a2v_gate": "av_ca_a2v_gate_adaln_single",
       "av_cross_attn_audio_v2a_gate": "av_ca_v2a_gate_adaln_single"}
INNER = [(".linear_1.", ".linear1."), (".linear_2.", ".linear2."), (".norm_q.", ".q_norm."), (".norm_k.", ".k_norm."),
         (".to_out.0.", ".to_out."), ("ff.net.0.proj.", "ff.proj_in."), ("ff.net.2.", "ff.proj_out."),
         ("video_a2v_cross_attn_scale_shift_table", "scale_shift_table_a2v_ca_video"),
         ("audio_a2v_cross_attn_scale_shift_table", "scale_shift_table_a2v_ca_audio")]


def rename(key: str) -> str:
    head, _, rest = key.partition(".")
    if head in TOP:
        key = f"{TOP[head]}.{rest}"
    for a, b in INNER:
        key = key.replace(a, b)
    return key


def config(snapshot: Path) -> LTXModelConfig:
    c = json.loads((Path(snapshot) / "transformer" / "config.json").read_text())
    return LTXModelConfig(
        num_layers=c["num_layers"], video_dim=c["num_attention_heads"] * c["attention_head_dim"],
        audio_dim=c["audio_num_attention_heads"] * c["audio_attention_head_dim"],
        video_num_heads=c["num_attention_heads"], audio_num_heads=c["audio_num_attention_heads"],
        video_head_dim=c["attention_head_dim"], audio_head_dim=c["audio_attention_head_dim"],
        av_cross_num_heads=c["num_attention_heads"], av_cross_head_dim=c["audio_cross_attention_dim"] // c["num_attention_heads"],
        video_patch_channels=c["in_channels"], audio_patch_channels=c["audio_in_channels"],
        timestep_scale_multiplier=c["timestep_scale_multiplier"], av_ca_timestep_scale_multiplier=c["cross_attn_timestep_scale_multiplier"],
        rope_theta=c["rope_theta"], rope_type=c["rope_type"],
        positional_embedding_max_pos=(c["pos_embed_max_pos"], c["base_height"], c["base_width"]),
        audio_positional_embedding_max_pos=(c["audio_pos_embed_max_pos"],), norm_eps=c["norm_eps"],
        ff_bias=c["ff_bias"], audio_ff_bias=c["audio_ff_bias"], use_prompt_adaln_single=c["use_prompt_adaln_single"],
        use_keyframes_abs_pos_embedding=c["use_keyframes_abs_pos_embedding"],
        double_precision_rope=False)  # as the app runs the torch transformer (Metal has no float64)


# --- quantization -----------------------------------------------------------------------------------------------

def predicate(quant: str, layers: int, block: int | None):
    """nn.quantize class_predicate for one block (block=i) or the top level (block=None).
    bf16: none. q8 / q4: every Linear, top level included. mixed: 4-bit middle blocks; the first and last two blocks
    8-bit; the top level (timestep modulation, input/output projections) bf16 (Strata's per-layer precision)."""
    def pred(path, m):
        if not isinstance(m, nn.Linear) or m.weight.shape[-1] % 64:
            return False
        if quant in ("q8", "q4"):
            return {"bits": int(quant[1]), "group_size": 64}
        if quant == "mixed" and block is not None:
            return {"bits": 8 if block < 2 or block >= layers - 2 else 4, "group_size": 64}
        return False
    return pred


def quantize_top(model: LTXModel, quant: str) -> None:
    pred = predicate(quant, model.config.num_layers, None)
    nn.quantize(model, class_predicate=lambda p, m: not p.startswith("transformer_blocks") and pred(p, m))


def quantize_block(model: LTXModel, i: int, quant: str) -> None:
    nn.quantize(model.transformer_blocks[i], class_predicate=predicate(quant, model.config.num_layers, i))


def _array(entry, raw) -> mx.array:
    dt, shape = entry[3], entry[4]
    if dt == "BF16":
        return mx.array(np.frombuffer(raw, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
    return mx.array(np.frombuffer(raw, dtype={"F16": np.float16, "F32": np.float32}[dt]).reshape(shape)).astype(DT)


def skeleton(snapshot: Path) -> tuple[LTXModel, dict]:
    """The model with lazy (never evaluated, so never allocated) init weights, and the renamed file index."""
    model = LTXModel(config(snapshot))
    idx = {rename(k): v for k, v in stream.index(Path(snapshot) / "transformer").items()}
    have = {k for k, _ in tree_flatten(model.parameters())}
    if have != set(idx):
        raise RuntimeError(f"weights do not match the MLX model: {sorted(have ^ set(idx))[:6]}")
    return model, idx


def load_part(model, idx, files, prefix: str | None) -> None:
    """Read the tensors under `prefix` (None: everything outside the blocks) from the diffusers files into the model."""
    keys = [k for k in idx if (k.startswith(prefix) if prefix else not k.startswith("transformer_blocks."))]
    model.update(tree_unflatten([(k, _array(idx[k], files.read(idx[k]))) for k in keys]))


def load(snapshot: Path, quant: str = "bf16", log=print) -> LTXModel:
    """The whole transformer resident, quantized block by block as it loads (peak: the result plus one bf16 block)."""
    model, idx = skeleton(snapshot)
    files = stream._Files()
    try:
        load_part(model, idx, files, None)
        quantize_top(model, quant)
        mx.eval([v for k, v in tree_flatten(model.parameters()) if not k.startswith("transformer_blocks.")])
        for i, block in enumerate(model.transformer_blocks):
            load_part(model, idx, files, f"transformer_blocks.{i}.")
            quantize_block(model, i, quant)
            mx.eval(block.parameters())
            mx.clear_cache()
            if i % 8 == 0:
                log(f"load {quant}: block {i}")
    finally:
        files.close()
    return model


def nbytes(module) -> int:
    return sum(v.nbytes for _, v in tree_flatten(module.parameters()))


# --- forward with diffusers' semantics --------------------------------------------------------------------------

def _per_token(module, t: np.ndarray, batch: int, tokens: int):
    """AdaLN of per-token timesteps without materialising (B, N, P*D): the distinct rows plus an index (ltx-core)."""
    u, inv = np.unique(t.reshape(-1), return_inverse=True)
    p, e = module(get_timestep_embedding(mx.array(u.astype(np.float32)), 256).astype(DT))
    inv = mx.array(inv.astype(np.int32))
    return (PerTokenAdaLNParams(p, inv, batch, tokens, module.num_params), PerTokenAdaLNParams(e, inv, batch, tokens, 1))


def _ada(module, t, batch: int):
    """diffusers LTX2AdaLayerNormSingle on (B,) timesteps: params (B, 1, P*D), embedded (B, 1, D). The sinusoid goes
    in as bfloat16 like diffusers' hidden_dtype."""
    p, e = module(get_timestep_embedding(mx.array(np.asarray(t, np.float32).reshape(-1)), 256).astype(DT))
    return p.reshape(batch, -1, p.shape[-1]), e.reshape(batch, -1, e.shape[-1])


def forward(model: LTXModel, hidden_states, audio_hidden_states, encoder_hidden_states, audio_encoder_hidden_states,
            timestep, audio_timestep=None, sigma=None, audio_sigma=None, encoder_attention_mask=None,
            audio_encoder_attention_mask=None, video_coords=None, audio_coords=None, use_cross_timestep=True,
            video_keyframes_mask=None, block_provider=None, after_block=None):
    """LTX2VideoTransformer3DModel.forward (diffusers 0.43) for the arguments the LTX-2 pipelines pass on the
    unguided distilled path. Arrays are mx except timesteps/sigmas (numpy, already ×1000 as diffusers takes them)."""
    c = model.config
    B = hidden_states.shape[0]
    audio_timestep = timestep if audio_timestep is None else audio_timestep
    audio_sigma = sigma if audio_sigma is None else audio_sigma
    timestep = np.asarray(timestep, np.float32)

    def bias(mask):  # multiplicative (B, Nt) -> additive like diffusers' -10000
        return None if mask is None else ((1 - mask.astype(DT)) * -10000.0)[:, None, None, :]

    # 1. timestep modulation
    if timestep.ndim == 2 and len(np.unique(timestep)) > 1:  # image to video: the start frame's tokens are at t=0
        temb, emb_ts = _per_token(model.adaln_single, timestep, B, timestep.shape[1])
    else:
        temb, emb_ts = _ada(model.adaln_single, timestep.reshape(B, -1)[:, 0], B)
    temb_a, emb_ts_a = _ada(model.audio_adaln_single, audio_timestep, B)
    tp, _ = _ada(model.prompt_adaln_single, sigma, B)
    tpa, _ = _ada(model.audio_prompt_adaln_single, audio_sigma, B)
    f = c.av_ca_timestep_scale_multiplier / c.timestep_scale_multiplier
    vca = np.asarray(audio_sigma if use_cross_timestep else timestep, np.float32)
    aca = np.asarray(sigma if use_cross_timestep else audio_timestep, np.float32)
    if vca.ndim == 2:
        raise NotImplementedError("per-token cross-attention timesteps (use_cross_timestep=False with image)")
    v_ss, _ = _ada(model.av_ca_video_scale_shift_adaln_single, vca, B)
    v_gate, _ = _ada(model.av_ca_a2v_gate_adaln_single, vca * f, B)
    a_ss, _ = _ada(model.av_ca_audio_scale_shift_adaln_single, aca, B)
    a_gate, _ = _ada(model.av_ca_v2a_gate_adaln_single, aca * f, B)

    # 2. RoPE from diffusers' patch-boundary coords [B, axes, N, 2] -> midpoints [B, N, axes]
    vpos = video_coords.astype(mx.float32).mean(-1).transpose(0, 2, 1)
    apos = audio_coords.astype(mx.float32).mean(-1).transpose(0, 2, 1)
    rope = dict(theta=c.rope_theta, rope_type=c.rope_type, double_precision=c.double_precision_rope)
    cross_max = [max(c.positional_embedding_max_pos[0], c.audio_positional_embedding_max_pos[0])]
    cross_dim = c.av_cross_num_heads * c.av_cross_head_dim
    vrope = precompute_rope_freqs(vpos, c.video_dim, c.video_num_heads, max_pos=list(c.positional_embedding_max_pos), **rope)
    arope = precompute_rope_freqs(apos, c.audio_dim, c.audio_num_heads, max_pos=list(c.audio_positional_embedding_max_pos), **rope)
    vcross = precompute_rope_freqs(vpos[:, :, :1], cross_dim, c.av_cross_num_heads, max_pos=cross_max, **rope)
    across = precompute_rope_freqs(apos[:, :, :1], cross_dim, c.av_cross_num_heads, max_pos=cross_max, **rope)

    # 3. blocks
    vh = model.patchify_proj(hidden_states.astype(DT))
    if video_keyframes_mask is not None and c.use_keyframes_abs_pos_embedding:
        vh = vh + (video_keyframes_mask > 0).astype(DT) * model.keyframes_abs_pos_embedding.astype(DT)
    ah = model.audio_patchify_proj(audio_hidden_states.astype(DT))
    text, atext = encoder_hidden_states.astype(DT), audio_encoder_hidden_states.astype(DT)
    vbias, abias = bias(encoder_attention_mask), bias(audio_encoder_attention_mask)
    for i in range(c.num_layers):
        block = block_provider(i) if block_provider else model.transformer_blocks[i]
        vh, ah = block(video_hidden=vh, audio_hidden=ah, video_adaln_params=temb, audio_adaln_params=temb_a,
                       video_prompt_adaln_params=tp, audio_prompt_adaln_params=tpa, av_ca_video_params=v_ss,
                       av_ca_audio_params=a_ss, av_ca_a2v_gate_params=v_gate, av_ca_v2a_gate_params=a_gate,
                       video_text_embeds=text, audio_text_embeds=atext, video_rope_freqs=vrope, audio_rope_freqs=arope,
                       video_cross_rope_freqs=vcross, audio_cross_rope_freqs=across,
                       video_cross_attention_mask=vbias, audio_cross_attention_mask=abias, block_idx=i)
        if after_block:
            after_block(i, vh, ah)
    # 4. output
    return (model._output_block(vh, emb_ts, model.scale_shift_table, model.proj_out),
            model._output_block(ah, emb_ts_a, model.audio_scale_shift_table, model.audio_proj_out))


# --- the diffusers pipeline calls it as its transformer ---------------------------------------------------------

def to_mx(t):
    import torch

    t = t.detach().to("cpu")
    if t.dtype == torch.bfloat16:
        return mx.array(t.view(torch.int16).numpy()).view(mx.bfloat16)
    return mx.array(t.numpy())


def to_torch(a, device="mps"):
    import torch

    a = a.astype(mx.bfloat16)  # what diffusers' transformer returns
    mx.eval(a)
    return torch.from_numpy(np.array(a.view(mx.uint16))).view(torch.bfloat16).to(device)


class TorchShim:
    """Callable with the signature of diffusers' LTX2VideoTransformer3DModel.forward: torch in, MLX inside, torch out.
    Install with `install(pipe.transformer, shim)` on a transformer built on the meta device."""

    TIMES = ("timestep", "audio_timestep", "sigma", "audio_sigma")
    ARRAYS = ("hidden_states", "audio_hidden_states", "encoder_hidden_states", "audio_encoder_hidden_states",
              "encoder_attention_mask", "audio_encoder_attention_mask", "video_coords", "audio_coords", "video_keyframes_mask")

    def __init__(self, model: LTXModel, block_provider=None, after_block=None, on_call=None):
        self.model, self.block_provider, self.after_block, self.on_call = model, block_provider, after_block, on_call

    def __call__(self, return_dict=True, isolate_modalities=False, spatio_temporal_guidance_blocks=None,
                 perturbation_mask=None, video_self_attention_mask=None, attention_kwargs=None, **kw):
        if isolate_modalities or spatio_temporal_guidance_blocks or video_self_attention_mask is not None:
            raise NotImplementedError("guided / masked LTX paths are not ported (the app runs the distilled model unguided)")
        args = {k: to_mx(v) for k, v in kw.items() if k in self.ARRAYS and v is not None}
        args |= {k: v.detach().float().cpu().numpy() for k, v in kw.items() if k in self.TIMES and v is not None}
        args["use_cross_timestep"] = kw.get("use_cross_timestep", False)
        if self.on_call:
            self.on_call(kw)
        v, a = forward(self.model, **args, block_provider=self.block_provider, after_block=self.after_block)
        return to_torch(v), to_torch(a)


def install(torch_transformer, shim: TorchShim) -> None:
    """Route the (meta-device) diffusers transformer's forward to the shim; its config, RoPE coordinate helpers and
    cache_context stay as the pipeline expects."""
    torch_transformer.forward = shim
