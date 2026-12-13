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
from engine.safetensors import SafeTensorsFile


@dataclass
class Layer:
    in_norm: np.ndarray    # [896]
    wq: np.ndarray         # [896, 896]   14 heads x 64
    bq: np.ndarray         # [896]
    wk: np.ndarray         # [128, 896]   2 KV heads x 64
    bk: np.ndarray         # [128]
    wv: np.ndarray         # [128, 896]
    bv: np.ndarray         # [128]
    wo: np.ndarray         # [896, 896]
    post_norm: np.ndarray  # [896]
    w_gate: np.ndarray     # [4864, 896]
    w_up: np.ndarray       # [4864, 896]
    w_down: np.ndarray     # [896, 4864]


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
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self.cfg = cfg = Qwen2Config.from_file(model_dir / "config.json")
        with SafeTensorsFile(model_dir / "model.safetensors") as st:
            g = st.get  # bf16 -> f32 copy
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

    def attention(self, L: Layer, x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        """Causal grouped-query self-attention. x: [T, 896] (already normalized)."""
        cfg = self.cfg
        T, hd = x.shape[0], cfg.head_dim
        n_q, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads

        # Project, then split the feature dim into heads: [T, H*64] -> [H, T, 64].
        q = (x @ L.wq.T + L.bq).reshape(T, n_q, hd).transpose(1, 0, 2)
        k = (x @ L.wk.T + L.bk).reshape(T, n_kv, hd).transpose(1, 0, 2)
        v = (x @ L.wv.T + L.bv).reshape(T, n_kv, hd).transpose(1, 0, 2)

        # Position enters ONLY here, by rotating q and k. v is not rotated.
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # GQA: 14 query heads share 2 KV heads. Query head h reads KV head h // 7.
        group = n_q // n_kv
        k = np.repeat(k, group, axis=0)  # [14, T, 64]
        v = np.repeat(v, group, axis=0)

        # scores[h, i, j] = how much token i attends to token j.
        # Scale by 1/sqrt(64) so score variance doesn't grow with head size.
        # A plain Python float: np.sqrt() would return a float64 *scalar*, and under NumPy 2
        # promotion rules f32_array / np.float64 silently becomes a float64 array.
        scores = (q @ k.transpose(0, 2, 1)) * (1.0 / hd**0.5)  # [14, T, T]
        # Causal mask: token i may only see tokens j <= i. The diagonal stays visible
        # (a token attends to itself); k=1 is where off-by-one bugs live.
        scores = np.where(np.triu(np.ones((T, T), dtype=bool), k=1), -np.inf, scores)
        out = softmax(scores) @ v  # [14, T, 64]

        # Merge heads back: [14, T, 64] -> [T, 896], then mix them with o_proj (no bias).
        return out.transpose(1, 0, 2).reshape(T, n_q * hd) @ L.wo.T

    @staticmethod
    def mlp(L: Layer, x: np.ndarray) -> np.ndarray:
        """SwiGLU: the gate (through SiLU) decides how much of each 'up' feature passes."""
        return (silu(x @ L.w_gate.T) * (x @ L.w_up.T)) @ L.w_down.T

    def forward(self, ids: list[int] | np.ndarray, last_only: bool = False,
                hidden_states: list | None = None) -> np.ndarray:
        """Logits for every position ([T, V]), or just the last ([V]) if last_only.

        If `hidden_states` is a list, the residual stream is appended to it after the
        embedding and after every layer (for debugging against a reference).
        """
        cfg = self.cfg
        ids = np.asarray(ids)
        x = self.embed[ids]  # [T, 896]: embedding lookup is just row indexing
        cos, sin = rope_cos_sin(np.arange(len(ids)), cfg.head_dim, cfg.rope_theta)
        if hidden_states is not None:
            hidden_states.append(x.copy())

        for L in self.layers:
            x = x + self.attention(L, rms_norm(x, L.in_norm, cfg.rms_norm_eps), cos, sin)
            x = x + self.mlp(L, rms_norm(x, L.post_norm, cfg.rms_norm_eps))
            if hidden_states is not None:
                hidden_states.append(x.copy())

        if last_only:
            x = x[-1:]  # the other positions' logits aren't needed to pick the next token
        x = rms_norm(x, self.final_norm, cfg.rms_norm_eps)
        logits = x @ self.embed.T  # tied: reuse the embedding matrix as the output layer
        return logits[0] if last_only else logits


def generate_greedy(model: Qwen2Model, prompt_ids: list[int], max_new_tokens: int,
                    stop_ids: set[int] | frozenset[int] = frozenset()):
    """Naive greedy decoding: re-run the WHOLE sequence for every new token.

    Step n costs a forward pass over prompt+n tokens, so total work grows quadratically.
    That's the waste the KV cache removes in phase 4.
    """
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        nxt = int(np.argmax(model.forward(ids, last_only=True)))
        yield nxt
        if nxt in stop_ids:
            return
        ids.append(nxt)
