"""LTX-2.5's text encoder (the Gemma-4 12B text tower) and its text connectors on MLX, from the installed diffusers
files (docs/MLX_VIDEO.md, step 2 · text).

The layers are ltx-core-mlx's (dgrauet/ltx-2-mlx, MIT): `Gemma4DecoderLayer` and the rotary/mask helpers of its
Gemma-4 port, and `TextEncoderConnector` (projections + the two 1-D connector transformers). This file adds what
DeNoir needs: the key maps from the diffusers files, diffusers' semantics (`LTX2Pipeline._get_gemma_prompt_embeds`
and `LTX2TextConnectors.forward`), 8-/4-bit, and staging: the encoder is read layer by layer (each layer once per
encode, every prompt of the call through it together) and freed before the connectors load; both are freed before
`encode` returns, so the transformer never shares memory with them.

Exact shortcut: with left padding and causal attention, the real tokens never see the padding, so the tower runs only
on the last L columns (L = the longest prompt's tokens) at their original positions (RoPE is relative; the sliding
window is wider than the prompt). The padding rows, which the connectors zero anyway, come back as zeros.
"""

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from .vendor.ltx_core_mlx.model.transformer.rope import apply_rope_split
from .vendor.ltx_core_mlx.text_encoders.gemma.embeddings_connector import ConnectorAttention
from .vendor.ltx_core_mlx.text_encoders.gemma.encoders.gemma4_encoder import TOKENIZER_MAX_LENGTH
from .vendor.ltx_core_mlx.text_encoders.gemma.feature_extractor import TextEncoderConnector
from .vendor.ltx_core_mlx.text_encoders.gemma.gemma4 import Gemma4TextModel, build_attention_mask
from .vendor.ltx_core_mlx.text_encoders.gemma.gemma4_config import Gemma4TextConfig
from mlx.utils import tree_flatten, tree_unflatten

from .. import stream
from .transformer import to_mx, to_torch

DT = mx.bfloat16
LM = "model.language_model."


def _array(entry, raw) -> mx.array:
    return mx.array(np.frombuffer(raw, dtype=np.uint16).reshape(entry[4])).view(DT)  # the LTX-2.5 files are all bf16


def predicate(quant: str):
    """nn.quantize class_predicate: bf16 none; q8 / q4 every Linear whose input splits into groups of 64."""
    bits = {"q8": 8, "q4": 4}.get(quant)
    return lambda path, m: bool(bits) and isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0 and \
        {"bits": bits, "group_size": 64}


def tokenize(snapshot: Path, prompts: list[str], max_length: int = TOKENIZER_MAX_LENGTH):
    """Token ids and mask (numpy, (B, max_length)) exactly as LTX2Pipeline._get_gemma_prompt_embeds makes them."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(Path(snapshot) / "tokenizer"))
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t = tok([p.strip() for p in prompts], padding="max_length", max_length=max_length, truncation=True,
            add_special_tokens=True, return_tensors="np")
    return t["input_ids"], t["attention_mask"]


# --- the Gemma-4 text tower, streamed ---------------------------------------------------------------------------

class Gemma:
    """The text tower read layer by layer: from the installed bf16 files (quantized as each layer arrives) or, with
    `folder`, from pre-quantized per-layer files (`export`). Peak: the embedding rows of the prompt, a layer or two,
    and the 49 hidden states of the prompt's tokens. One instance per encode: it keeps nothing after `run`."""

    def __init__(self, snapshot: Path, quant: str = "q8", folder: Path | None = None):
        snapshot = Path(snapshot)
        self.cfg = Gemma4TextConfig.from_text_encoder_config(json.loads((snapshot / "text_encoder" / "config.json").read_text()))
        self.quant, self.folder = quant, Path(folder) if folder else None
        self.model = Gemma4TextModel(self.cfg)  # lazy init weights: never evaluated, never allocated
        self.idx = stream.index(snapshot / "text_encoder")
        self.files = stream._Files()
        # shortcut: MLXUnits' read-ahead wraps to layer 0 after the last layer (one wasted 0.45 GB read per encode);
        # fine while the encoder streams once per clip, give MLXUnits a no-wrap option if it ever runs per step
        self.units = None if self.folder else stream.MLXUnits(snapshot / "text_encoder", LM + "layers.{}.", self.cfg.num_hidden_layers, self.files)
        self.stats = {"bytes": 0}
        self._next: dict = {}

    def _rows(self, ids: np.ndarray) -> mx.array:
        """embed_tokens for these ids only: their rows read from the file (the 1.9 GB table is never loaded)."""
        f, off, _, _, (vocab, dim) = self.idx[LM + "embed_tokens.weight"]
        uniq, inv = np.unique(ids, return_inverse=True)
        row = dim * 2
        raw = b"".join(bytes(self.files.read((f, off + int(t) * row, row))) for t in uniq)
        table = mx.array(np.frombuffer(raw, dtype=np.uint16).reshape(len(uniq), dim)).view(DT)
        return table[mx.array(inv.reshape(ids.shape).astype(np.int32))]

    def _layer(self, i: int):
        layer = self.model.layers[i]
        if self.folder:
            nn.quantize(layer, class_predicate=predicate(self.quant))  # structure only; the weights come from the file
            w = self._next.pop(i) if i in self._next else mx.load(str(self.folder / f"layer{i:02d}.safetensors"))
            if i + 1 < self.cfg.num_hidden_layers:  # read the next layer on MLX's CPU stream while this one computes
                nxt = mx.load(str(self.folder / f"layer{i + 1:02d}.safetensors"))
                mx.async_eval(list(nxt.values()))
                self._next = {i + 1: nxt}
            layer.update(tree_unflatten(list(w.items())))
            self.stats["bytes"] += (self.folder / f"layer{i:02d}.safetensors").stat().st_size
        else:
            self.units.check(layer, i)
            self.units.load(layer, i)
            nn.quantize(layer, class_predicate=predicate(self.quant))
            self.stats["bytes"] += sum(e[2] for e in self.units.units[i].values())
        return layer

    def run(self, ids: np.ndarray, mask: np.ndarray, log=None) -> tuple[list[mx.array], np.ndarray]:
        """The 49 hidden states of `output_hidden_states=True` (scaled embeddings, each layer's output, the last one
        through the final norm), (B, L, D) each, for the last L columns of the left-padded batch, and their mask."""
        T = ids.shape[1]
        L = max(int(mask.sum(1).max()), 1)
        ids, mask = ids[:, T - L:], mask[:, T - L:]
        try:
            h = self._rows(ids)
            h = h * mx.array(math.sqrt(self.cfg.hidden_size), dtype=DT)
            pos = mx.broadcast_to(mx.arange(T - L, T)[None], ids.shape)
            rope = {t: r(pos) for t, r in self.model._rotary_by_type.items()}
            pad = mx.array(mask)
            masks = {t: build_attention_mask(L, sliding_window=self.cfg.sliding_window if t == "sliding_attention" else None,
                                             padding_mask=pad, dtype=DT) for t in rope}
            out = [h]
            for i in range(self.cfg.num_hidden_layers):
                t = self.cfg.layer_types[i]
                h = self._layer(i)(h, *rope[t], masks[t])
                mx.eval(h)
                out.append(h)
                self.model.layers[i] = None  # this layer's weights go now
                mx.clear_cache()
                if log and i % 8 == 0:
                    log(f"text encoder: layer {i}")
            norm = self.model.norm
            norm.update({"weight": _array(self.idx[LM + "norm.weight"], self.files.read(self.idx[LM + "norm.weight"]))})
            out[-1] = norm(out[-1])
            mx.eval(out[-1])
        finally:
            self.files.close()
        return out, mask


def export(snapshot: Path, quant: str, out: Path, log=print, progress=None) -> Path:
    """One pre-quantized safetensors file per layer (a conversion of the installed weights; peak one bf16 layer).
    Embeddings and the final norm stay in the installed files. progress(done, total) after each file; it may raise
    to stop. The app goes through prequant.ensure(..., part=prequant.TEXT) (manifest, disk check, clean-up)."""
    out.mkdir(parents=True, exist_ok=True)
    g = Gemma(snapshot, quant)
    n = g.cfg.num_hidden_layers
    try:
        if progress:
            progress(0, n)
        for i in range(n):
            layer = g._layer(i)
            mx.save_safetensors(str(out / f"layer{i:02d}.safetensors"), dict(tree_flatten(layer.parameters())))
            g.model.layers[i] = None
            mx.clear_cache()
            if i % 8 == 0:
                log(f"export text encoder {quant}: layer {i}")
            if progress:
                progress(i + 1, n)
    finally:
        g.files.close()
    return out


def pack(hidden: list[mx.array]) -> mx.array:
    """torch.stack(hidden_states, -1).flatten(2, 3): (B, L, D * 49), hidden-major like diffusers' prompt_embeds."""
    x = mx.stack(hidden, axis=-1)
    return x.reshape(*x.shape[:2], -1)


# --- the connectors ---------------------------------------------------------------------------------------------

class _Attention(ConnectorAttention):
    """ltx-core's connector attention with its softmax in fused SDPA (float32 inside) instead of a bfloat16
    matmul + softmax, like diffusers' SDPA on MPS."""

    def __call__(self, x, rope_freqs=None, attention_mask=None):
        B, N, _ = x.shape
        q, k, v = (t.reshape(B, N, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
                   for t in (self.q_norm(self.to_q(x)), self.k_norm(self.to_k(x)), self.to_v(x)))
        if rope_freqs is not None:
            q, k = (apply_rope_split(t, rope_freqs[0], rope_freqs[1]) for t in (q, k))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=attention_mask)
        if self.to_gate_logits is not None:
            out = out * (2.0 * mx.sigmoid(self.to_gate_logits(x))).transpose(0, 2, 1)[:, :, :, None]
        return self.to_out[0](out.transpose(0, 2, 1, 3).reshape(B, N, -1))


CONNECTOR_KEYS = [("video_text_proj_in.", "text_embedding_projection.video_aggregate_embed."),
                  ("audio_text_proj_in.", "text_embedding_projection.audio_aggregate_embed."),
                  ("video_connector.", "video_embeddings_connector."), ("audio_connector.", "audio_embeddings_connector."),
                  (".transformer_blocks.", ".transformer_1d_blocks."), (".norm_q.", ".q_norm."), (".norm_k.", ".k_norm.")]


def connector_key(key: str) -> str:
    for a, b in CONNECTOR_KEYS:
        key = key.replace(a, b)
    return key


def connectors(snapshot: Path, quant: str = "q8") -> TextEncoderConnector:
    """LTX2TextConnectors on MLX, loaded part by part (each projection, each block) and quantized as it arrives."""
    c = json.loads((Path(snapshot) / "connectors" / "config.json").read_text())
    if not c["per_modality_projections"] or c["causal_temporal_positioning"] or c["rope_type"] != "split":
        raise NotImplementedError("only LTX-2.3/2.5 connectors (per-modality projections, split RoPE) are ported")
    model = TextEncoderConnector(
        caption_channels=c["caption_channels"], num_gemma_layers=c["text_proj_in_factor"],
        video_dim=c["video_hidden_dim"], audio_dim=c["audio_hidden_dim"], num_heads=c["video_connector_num_attention_heads"],
        video_head_dim=c["video_connector_attention_head_dim"], audio_head_dim=c["audio_connector_attention_head_dim"],
        num_layers=c["video_connector_num_layers"], num_registers=c["video_connector_num_learnable_registers"],
        max_pos=c["connector_rope_base_seq_len"], double_precision_rope=False)  # as the app runs it (Metal has no float64)
    if (c["audio_connector_num_attention_heads"], c["audio_connector_num_layers"], c["audio_connector_num_learnable_registers"]) != \
            (c["video_connector_num_attention_heads"], c["video_connector_num_layers"], c["video_connector_num_learnable_registers"]):
        raise NotImplementedError("ltx-core's connector shares heads, layers and registers between video and audio")
    model.text_embedding_projection.embedding_dim = c["caption_channels"]  # ltx-core leaves its 3840 default
    for _, m in model.named_modules():
        if isinstance(m, nn.RMSNorm):
            m.eps = 1e-6  # diffusers' LTX2Attention norm_q / norm_k (MLX's default is 1e-5)
        if isinstance(m, ConnectorAttention):
            m.__class__ = _Attention
    idx = {connector_key(k): v for k, v in stream.index(Path(snapshot) / "connectors").items()}
    have = {k for k, _ in tree_flatten(model.parameters())}
    if have != set(idx):
        raise RuntimeError(f"connector weights do not match the MLX model: {sorted(have ^ set(idx))[:6]}")
    # by path, not module: a kept reference to a replaced bf16 Linear would keep its weights alive
    parts = ["text_embedding_projection.video_aggregate_embed", "text_embedding_projection.audio_aggregate_embed"]
    for name in ("video_embeddings_connector", "audio_embeddings_connector"):
        parts += [f"{name}.transformer_1d_blocks.{i}" for i in range(len(getattr(model, name).transformer_1d_blocks))]
        parts.append(f"{name}.learnable_registers")
    files = stream._Files()
    try:
        for prefix in parts:
            keys = [k for k in idx if k == prefix or k.startswith(prefix + ".")]
            model.update(tree_unflatten([(k, _array(idx[k], files.read(idx[k]))) for k in keys]))
            if not prefix.endswith("learnable_registers"):
                nn.quantize(model, class_predicate=lambda p, m, _p=prefix: (p == _p or p.startswith(_p + ".")) and predicate(quant)(p, m))
            mx.eval([v for k, v in tree_flatten(model.parameters()) if k == prefix or k.startswith(prefix + ".")])
            mx.clear_cache()
    finally:
        files.close()
    return model


def connect(model: TextEncoderConnector, packed: mx.array, mask, seq_len: int | None = None):
    """LTX2TextConnectors.forward (per-modality projections): (B, L, D*49) prompt embeds and their (B, L) mask ->
    video (B, T, Dv), audio (B, T, Da) text embeddings and the (B, T) mask (all ones: registers fill the padding).
    `seq_len` = the padded length T the pipeline uses (1024); L <= T are its last columns."""
    B, L, _ = packed.shape
    T = seq_len or L
    mask = mx.array(np.asarray(mask)).astype(mx.int32)
    proj = model.text_embedding_projection
    x = packed.reshape(B, L, proj.embedding_dim, -1).astype(mx.float32)
    x = x * mx.rsqrt(mx.mean(x * x, axis=2, keepdims=True) + 1e-6)  # per_token_rms_norm
    x = (x.reshape(B, L, -1) * mask[:, :, None]).astype(DT)
    v = proj.video_aggregate_embed(x * math.sqrt(_out(proj.video_aggregate_embed) / proj.embedding_dim))
    a = proj.audio_aggregate_embed(x * math.sqrt(_out(proj.audio_aggregate_embed) / proj.embedding_dim))
    mx.eval(v, a)
    if T > L:  # back to the pipeline's padded length: the registers take the padding's place
        v = mx.concatenate([mx.zeros((B, T - L, v.shape[-1]), v.dtype), v], axis=1)
        a = mx.concatenate([mx.zeros((B, T - L, a.shape[-1]), a.dtype), a], axis=1)
        mask = mx.concatenate([mx.zeros((B, T - L), mx.int32), mask], axis=1)
    v = model.video_embeddings_connector(v, attention_mask=mask)
    a = model.audio_embeddings_connector(a, attention_mask=mask)
    return v, a, mx.ones((B, T), mx.int32)


def _out(linear) -> int:
    return linear.weight.shape[0]  # QuantizedLinear packs the input axis; the output axis keeps its size


# --- torch in, MLX inside, torch out ----------------------------------------------------------------------------

def prompt_embeds(snapshot: Path, prompts: list[str], quant: str = "q8", folder: Path | None = None, device="mps", log=None):
    """LTX2Pipeline._get_gemma_prompt_embeds on MLX: (prompt_embeds (B, 1024, D*49) bf16, attention mask (B, 1024)
    int64), torch on `device`. The encoder is gone when it returns."""
    import torch

    ids, mask = tokenize(snapshot, prompts)
    hidden, m = Gemma(snapshot, quant, folder).run(ids, mask, log)
    packed = pack(hidden)
    del hidden
    B, L, F = packed.shape
    if L < ids.shape[1]:
        packed = mx.concatenate([mx.zeros((B, ids.shape[1] - L, F), DT), packed], axis=1)
    out = to_torch(packed, device), torch.from_numpy(mask.astype(np.int64)).to(device)
    del packed
    _release()
    return out


def encode(snapshot: Path, prompts: list[str], quant: str = "q8", folder: Path | None = None, device="mps", log=None) -> dict:
    """Prompts -> what LTX2Pipeline hands its transformer after `self.connectors(...)`: {"video": (B, 1024, 4096),
    "audio": (B, 1024, 2048) bf16, "mask": (B, 1024) int64}, torch on `device`. Staged: the encoder streams and is
    freed, then the connectors load, run and are freed; nothing of either stays in memory."""
    import torch

    ids, mask = tokenize(snapshot, prompts)
    hidden, m = Gemma(snapshot, quant, folder).run(ids, mask, log)
    packed = pack(hidden)
    mx.eval(packed)
    del hidden
    mx.clear_cache()
    model = connectors(snapshot, quant)
    v, a, mm = connect(model, packed, m, seq_len=ids.shape[1])
    mx.eval(v, a)
    del model, packed
    out = {"video": to_torch(v, device), "audio": to_torch(a, device), "mask": torch.from_numpy(np.array(mm).astype(np.int64)).to(device)}
    del v, a
    _release()
    return out


def _release():
    """Give the freed Metal memory back: MLX's cache, and torch's MPS cache, which otherwise kept 2-4 GB of the
    process footprint after an encode (measured, docs/MLX_VIDEO.md)."""
    import torch

    mx.clear_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


class ConnectorsShim:
    """Callable with LTX2TextConnectors.forward's signature: torch prompt embeds in, MLX connectors inside, torch out.
    Install with `pipe.connectors.forward = ConnectorsShim(connectors(snapshot, quant))`."""

    def __init__(self, model: TextEncoderConnector, device="mps"):
        self.model, self.device = model, device

    def __call__(self, text_encoder_hidden_states, attention_mask, padding_side="left", scale_factor=8):
        import torch

        if padding_side != "left":
            raise NotImplementedError("Gemma pads on the left")
        mask = attention_mask.detach().cpu().numpy()
        T = mask.shape[1]
        L = max(int(mask.sum(1).max()), 1)
        x = to_mx(text_encoder_hidden_states[:, T - L:].reshape(mask.shape[0], L, -1))
        v, a, m = connect(self.model, x, mask[:, T - L:], seq_len=T)
        return to_torch(v, self.device), to_torch(a, self.device), torch.from_numpy(np.array(m).astype(np.int64)).to(self.device)

