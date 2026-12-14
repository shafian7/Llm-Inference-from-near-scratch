"""Qwen2 forward pass in NumPy float32. Phase 3: naive, no KV cache.

The whole model, as data flows through it:

    ids ─► embed ─► x                                   x: [T, 896]  the "residual stream"
                    │
                    ├─ 24 × decoder layer:
                    │     x = x + Attention(RMSNorm(x))   tokens exchange information
                    │     x = x + MLP(RMSNorm(x))         each token is processed on its own
                    │
                    ├─ RMSNorm
                    └─ x @ embed.T ─► logits             [T, 151936]  (tied embeddings)

Each sublayer *adds* to x rather than replacing it. The residual stream is a shared
scratchpad every layer reads from and writes to, and the reason 24 layers train at all.

Linear weights are stored [out_features, in_features] (PyTorch convention), so
y = x @ W.T (+ b). NumPy passes the transposed view to BLAS without copying.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from engine.config import Qwen2Config
from engine.quant import QuantWeight, embed_rows, from_tensors, linear, quantize, tensor_quant
from engine.safetensors import SafeTensorsFile


Weight = np.ndarray | QuantWeight  # float32, or INT8/INT4 since phase 6 (engine/quant.py)


@dataclass
class Layer:
    in_norm: np.ndarray    # [896]
    wq: Weight             # [896, 896]   14 heads x 64
    bq: np.ndarray         # [896]
    wk: Weight             # [128, 896]   2 KV heads x 64
    bk: np.ndarray         # [128]
    wv: Weight             # [128, 896]
    bv: np.ndarray         # [128]
    wo: Weight             # [896, 896]
    post_norm: np.ndarray  # [896]
    w_gate: Weight         # [4864, 896]
    w_up: Weight           # [4864, 896]
    w_down: Weight         # [896, 4864]


# --- building blocks ----------------------------------------------------------


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """Scale each row to unit root-mean-square, then apply a learned per-channel gain.

    Unlike LayerNorm there's no mean subtraction and no bias: cheaper, and works as well.
    """
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


def silu(x: np.ndarray) -> np.ndarray:
    """x * sigmoid(x). Smooth, slightly non-monotonic ReLU alternative."""
    return x / (1.0 + np.exp(-x))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    # Subtracting the row max doesn't change the result (it cancels in the ratio) but
    # stops exp() overflowing. Masked entries are -inf, and exp(-inf) = 0 exactly.
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def rope_cos_sin(positions: np.ndarray, head_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Cos/sin tables for rotary position embeddings, shape [T, head_dim].

    Dimension pair i rotates at frequency theta^(-2i/d): pair 0 spins once per token,
    the last pair barely moves over 32K tokens. theta = 1e6 here (Llama 2 used 1e4);
    a bigger base stretches the slow end for long contexts.
    """
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))  # [d/2]
    angles = positions.astype(np.float64)[:, None] * inv_freq[None, :]                    # [T, d/2]
    angles = np.concatenate([angles, angles], axis=-1)                                    # [T, d]
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Rotate q or k by position. x: [heads, T, head_dim].

    CONVENTION MATTERS. Qwen2 (like GPT-NeoX and HF Llama) uses "rotate half": dimension j
    is paired with dimension j + d/2. The original Meta Llama / GPT-J code pairs
    *adjacent* dims (2j, 2j+1) instead. Same idea, incompatible layouts: the wrong one
    still gives fluent-looking garbage. For a pair (a, b) at angle θ:
        a' = a·cosθ - b·sinθ
        b' = b·cosθ + a·sinθ
    which is exactly x*cos + rotate_half(x)*sin with rotate_half([a, b]) = [-b, a].
    """
    half = x.shape[-1] // 2
    rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos + rotated * sin


# --- the model ----------------------------------------------------------------


class Qwen2Model:
    def __init__(self, model_dir: str | Path, quant: str = "f32", from_file: bool = True):
        """quant: "f32", "int8" or "int4" for the 7 projections per layer and the
        embedding/output matrix, or "int4+int8head" for INT4 layers with an INT8
        embedding/output matrix.

        If scripts/quantize.py has written model-<quant>.safetensors, the small tensors
        are read straight from it. Otherwise each tensor is quantized from the original
        checkpoint as it is read. That works too, but the float32 temporaries it creates
        stay counted against the process even after they're freed (macOS keeps freed
        large blocks), so memory measurements need the file.
        """
        model_dir = Path(model_dir)
        self.cfg = cfg = Qwen2Config.from_file(model_dir / "config.json")
        self.quant = quant
        qfile = model_dir / f"model-{quant}.safetensors"
        self.loaded_from = qfile if (quant != "f32" and from_file and qfile.exists()) \
            else model_dir / "model.safetensors"
        with SafeTensorsFile(self.loaded_from) as st:
            if self.loaded_from == qfile:
                if st.metadata.get("quant") != quant:
                    raise ValueError(f"{qfile} says quant={st.metadata.get('quant')!r}, expected {quant!r}")

                def g(name: str) -> Weight:
                    return from_tensors(st, name)
            else:
                def g(name: str) -> Weight:  # bf16 -> f32 copy, then quantized if it's a big matrix
                    return quantize(st.get(name), tensor_quant(name, quant))

            self.embed = g("model.embed_tokens.weight")  # [V, 896], also the output projection
            self.final_norm = g("model.norm.weight")
            self.layers = []
            for i in range(cfg.num_hidden_layers):
                p = f"model.layers.{i}."
                self.layers.append(Layer(
                    in_norm=g(p + "input_layernorm.weight"),
                    wq=g(p + "self_attn.q_proj.weight"), bq=g(p + "self_attn.q_proj.bias"),
                    wk=g(p + "self_attn.k_proj.weight"), bk=g(p + "self_attn.k_proj.bias"),
                    wv=g(p + "self_attn.v_proj.weight"), bv=g(p + "self_attn.v_proj.bias"),
                    wo=g(p + "self_attn.o_proj.weight"),
                    post_norm=g(p + "post_attention_layernorm.weight"),
                    w_gate=g(p + "mlp.gate_proj.weight"),
                    w_up=g(p + "mlp.up_proj.weight"),
                    w_down=g(p + "mlp.down_proj.weight"),
                ))

    def attention(self, L: Layer, x: np.ndarray, cos: np.ndarray, sin: np.ndarray,
                  cache: "KVCache | None" = None, layer_idx: int = 0, start: int = 0) -> np.ndarray:
        """Causal grouped-query self-attention over T new tokens at positions start..start+T-1.

        x: [T, 896], already normalized. Without a cache, start is 0 and the T tokens attend
        only to each other.
        """
        cfg = self.cfg
        T, hd = x.shape[0], cfg.head_dim
        n_q, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads

        # Project, then split the feature dim into heads: [T, H*64] -> [H, T, 64].
        q = (linear(x, L.wq) + L.bq).reshape(T, n_q, hd).transpose(1, 0, 2)
        k = (linear(x, L.wk) + L.bk).reshape(T, n_kv, hd).transpose(1, 0, 2)
        v = (linear(x, L.wv) + L.bv).reshape(T, n_kv, hd).transpose(1, 0, 2)

        # Position enters ONLY here, by rotating q and k. v is not rotated.
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # KV cache: K and V for a token never change once computed (they depend only on
        # that token and its position, and the causal mask stops later tokens affecting
        # earlier ones). So store them, and attend over [cached past + new] keys.
        # Keys go in AFTER RoPE: rotated once, at their own position, never again.
        if cache is not None:
            cache.k[layer_idx, :, start : start + T] = k
            cache.v[layer_idx, :, start : start + T] = v
            k = cache.k[layer_idx, :, : start + T]  # [2, S, 64], S = start + T
            v = cache.v[layer_idx, :, : start + T]
        S = k.shape[1]

        # GQA without copying K/V: view the 14 query heads as [2 groups, 7, T, 64] and let
        # broadcasting pair each group of 7 with its one KV head. (np.repeat would copy the
        # whole cache 7x on every step.) Query head h still reads KV head h // 7.
        group = n_q // n_kv
        q = q.reshape(n_kv, group, T, hd)                    # [2, 7, T, 64]
        k, v = k[:, None], v[:, None]                        # [2, 1, S, 64]

        # scores[.., i, j] = how much new token i attends to token j.
        # Scale by 1/sqrt(64) so score variance doesn't grow with head size.
        # A plain Python float: np.sqrt() would return a float64 *scalar*, and under NumPy 2
        # promotion rules f32_array / np.float64 silently becomes a float64 array.
        scores = (q @ k.swapaxes(-1, -2)) * (1.0 / hd**0.5)  # [2, 7, T, S]
        # Causal mask in ABSOLUTE positions: new token i sits at position start + i and may
        # see keys j <= start + i. The diagonal stays visible (a token attends to itself).
        # With a cache, forgetting the `start +` offset is the classic off-by-one.
        future = np.arange(S)[None, :] > (start + np.arange(T))[:, None]  # [T, S]
        scores = np.where(future, -np.inf, scores)
        out = softmax(scores) @ v                            # [2, 7, T, 64]

        # Merge heads back: [14, T, 64] -> [T, 896], then mix them with o_proj (no bias).
        return linear(out.reshape(n_q, T, hd).transpose(1, 0, 2).reshape(T, n_q * hd), L.wo)

    @staticmethod
    def mlp(L: Layer, x: np.ndarray) -> np.ndarray:
        """SwiGLU: the gate (through SiLU) decides how much of each 'up' feature passes."""
        return linear(silu(linear(x, L.w_gate)) * linear(x, L.w_up), L.w_down)

    def forward(self, ids: list[int] | np.ndarray, last_only: bool = False,
                hidden_states: list | None = None, cache: "KVCache | None" = None) -> np.ndarray:
        """Logits for every position ([T, V]), or just the last ([V]) if last_only.

        Without a cache, `ids` is the whole sequence. With one, `ids` are only the NEW
        tokens: they are placed after the cache.length tokens already stored, their K/V
        are appended, and the cache length advances. Prefill = one call with the prompt;
        each decode step = one call with one token.

        If `hidden_states` is a list, the residual stream is appended to it after the
        embedding and after every layer (for debugging against a reference).
        """
        cfg = self.cfg
        ids = np.asarray(ids)
        T = len(ids)
        start = cache.length if cache is not None else 0
        if cache is not None and start + T > cache.max_len:
            raise ValueError(f"KV cache full: {start} + {T} > {cache.max_len}")

        x = embed_rows(self.embed, ids)  # [T, 896]: embedding lookup is just row indexing
        # RoPE angles for the ABSOLUTE positions of the new tokens, not 0..T-1.
        cos, sin = rope_cos_sin(np.arange(start, start + T), cfg.head_dim, cfg.rope_theta)
        if hidden_states is not None:
            hidden_states.append(x.copy())

        for i, L in enumerate(self.layers):
            h = rms_norm(x, L.in_norm, cfg.rms_norm_eps)
            x = x + self.attention(L, h, cos, sin, cache=cache, layer_idx=i, start=start)
            x = x + self.mlp(L, rms_norm(x, L.post_norm, cfg.rms_norm_eps))
            if hidden_states is not None:
                hidden_states.append(x.copy())
        if cache is not None:
            cache.length += T  # only after every layer has written its K/V

        if last_only:
            x = x[-1:]  # the other positions' logits aren't needed to pick the next token
        x = rms_norm(x, self.final_norm, cfg.rms_norm_eps)
        logits = linear(x, self.embed)  # tied: reuse the embedding matrix as the output layer
        return logits[0] if last_only else logits


class KVCache:
    """Per-layer keys and values for every token processed so far, preallocated.

    Shape [layers, kv_heads, max_len, head_dim] for each of K and V. For this model that's
    2 (K,V) x 24 layers x 2 heads x 64 dims x 4 bytes = 24 KiB per token in float32,
    or 768 MiB at the full 32K context. GQA is why it's that small: with 14 KV heads
    (one per query head) it would be 7x bigger.
    """

    def __init__(self, cfg: Qwen2Config, max_len: int):
        shape = (cfg.num_hidden_layers, cfg.num_key_value_heads, max_len, cfg.head_dim)
        self.k = np.zeros(shape, dtype=np.float32)
        self.v = np.zeros(shape, dtype=np.float32)
        self.max_len = max_len
        self.length = 0  # tokens stored so far = position of the next token

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes


def generate_cached(model: Qwen2Model, prompt_ids: list[int], max_new_tokens: int,
                    stop_ids: set[int] | frozenset[int] = frozenset(), pick=None):
    """Decoding with a KV cache. `pick(logits, seen_ids) -> id` chooses each token;
    the default is argmax (greedy). Phase 5 passes a Sampler.

    Prefill: one forward over the whole prompt fills the cache and gives the first token.
    Decode: each later step feeds ONLY the token just produced. Per-step cost is now
    constant in the matmuls (1 token through every weight) and linear in attention
    (one query against the cached keys), instead of reprocessing everything.
    """
    cache = KVCache(model.cfg, len(prompt_ids) + max_new_tokens)
    seen = list(prompt_ids)  # the repetition penalty looks at prompt + output
    logits = model.forward(prompt_ids, last_only=True, cache=cache)  # prefill
    for step in range(max_new_tokens):
        nxt = int(np.argmax(logits)) if pick is None else pick(logits, seen)
        yield nxt
        if nxt in stop_ids or step == max_new_tokens - 1:
            return
        seen.append(nxt)
        logits = model.forward([nxt], last_only=True, cache=cache)  # decode: one token


def generate_greedy_cached(model: Qwen2Model, prompt_ids: list[int], max_new_tokens: int,
                           stop_ids: set[int] | frozenset[int] = frozenset()):
    """Greedy decoding with a KV cache (phase 4)."""
    return generate_cached(model, prompt_ids, max_new_tokens, stop_ids)


def generate_greedy(model: Qwen2Model, prompt_ids: list[int], max_new_tokens: int,
                    stop_ids: set[int] | frozenset[int] = frozenset()):
    """Naive greedy decoding: re-run the WHOLE sequence for every new token.

    Step n costs a forward pass over prompt+n tokens, so total work grows quadratically.
    Kept as the baseline that generate_greedy_cached must reproduce exactly.
    """
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        nxt = int(np.argmax(model.forward(ids, last_only=True)))
        yield nxt
        if nxt in stop_ids:
            return
        ids.append(nxt)
