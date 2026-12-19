"""Phase 6: weight-only quantization, INT8 and INT4.

The idea: a weight matrix is ~4.9 million float32 numbers per MLP projection, but it
doesn't need 32 bits of precision each. Store each weight as a small integer q and keep
one float scale s for a block of them; the weight is then approximately q * s.

    INT8, per row         every output row of W gets one scale: s = max|row| / 127,
                          q = round(w / s) in [-127, 127]. 8 bits + 32/896 bits for the
                          scale = 8.04 bits per weight. 4x smaller than float32.
    INT4, groups of 32    a row's 896 weights are cut into 28 groups of 32, each with its
                          own scale. As in llama.cpp's Q4_0, the group's largest-magnitude
                          weight m (with its sign) sets s = m / -8, so m itself lands
                          exactly on q = -8 and all 16 levels [-8, 7] are used. Two q's
                          per byte.
                          The scale is stored as float16, like llama.cpp's Q4_0:
                          4 + 16/32 = 4.5 bits per weight. 7.1x smaller than float32.

Why groups for INT4? With only 16 levels, one scale per 896-weight row would be set by
the row's single largest weight, and every small weight would round to 0. A scale per 32
weights follows the local magnitude. INT8 has 255 levels, so a per-row scale is enough.

Symmetric (no zero point): weights are centred on 0, so q = 0 means w = 0 exactly.

Only the big matrices are quantized: the 7 projections in each layer and the embedding
(which is also the output head, tied). Norm gains and Q/K/V biases stay float32; they
are 0.03% of the parameters.

Computing with them, in NumPy
-----------------------------
NumPy has no int8 or int4 matrix multiply, so each matmul first rebuilds (dequantizes)
float32 weights and then calls BLAS. That costs more time than it saves in memory
traffic, so a quantized model is SMALLER here but SLOWER at decode. (A real engine reads
the small integers directly in its kernel; see docs/phase6-quantization.md.) To keep the
cost down, rows are dequantized in chunks that stay in cache, on several threads
(NumPy releases the GIL inside these array operations).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

QUANT_TYPES = ("f32", "int8", "int4", "int4+int8head")
GROUP = 32  # INT4 group size along the input dimension

_THREADS = int(os.environ.get("LLM_QUANT_THREADS", "6"))  # measured best on M4 (4P + 6E)
_pool = ThreadPoolExecutor(_THREADS) if _THREADS > 1 else None
_HEAD_CHUNK = 4096  # rows per piece for the 151,936-row output head


class QuantWeight:
    """A [rows, cols] weight stored in a compact form. Subclasses supply _deq(a, b)."""

    shape: tuple[int, int]

    def _deq(self, a: int, b: int) -> np.ndarray:
        raise NotImplementedError

    def _chunk_matmul(self, x: np.ndarray, a: int, b: int) -> np.ndarray:
        return x @ self._deq(a, b).T

    def dequantize(self) -> np.ndarray:
        """The float32 matrix this stands for: what the model effectively computes with."""
        return self._deq(0, self.shape[0])

    def rows(self, ids: np.ndarray) -> np.ndarray:
        """Embedding lookup: dequantize just the requested rows."""
        raise NotImplementedError

    def matmul(self, x: np.ndarray) -> np.ndarray:
        """x @ W.T for x: [T, cols] -> [T, rows]."""
        R = self.shape[0]
        if _pool is None or R < 1024:
            return self._chunk_matmul(x, 0, R)
        step = _HEAD_CHUNK if R > 20_000 else -(-R // _THREADS)
        out = np.empty((x.shape[0], R), dtype=np.float32)

        def job(a: int) -> None:
            b = min(R, a + step)
            out[:, a:b] = self._chunk_matmul(x, a, b)

        list(_pool.map(job, range(0, R, step)))
        return out

    @property
    def nbytes(self) -> int:
        raise NotImplementedError

    @property
    def bits_per_weight(self) -> float:
        return 8 * self.nbytes / (self.shape[0] * self.shape[1])


class Int8Weight(QuantWeight):
    """Symmetric INT8, one float32 scale per output row."""

    def __init__(self, q: np.ndarray, scale: np.ndarray):
        assert q.dtype == np.int8 and scale.dtype == np.float32 and scale.shape == (q.shape[0],)
        self.q, self.scale, self.shape = q, scale, q.shape

    @classmethod
    def quantize(cls, w: np.ndarray) -> "Int8Weight":
        w = np.asarray(w, dtype=np.float32)
        amax = np.abs(w).max(axis=1)
        scale = (amax / 127.0).astype(np.float32)
        safe = np.where(scale > 0, scale, np.float32(1.0))  # an all-zero row: q = 0, any scale
        q = np.clip(np.round(w / safe[:, None]), -127, 127).astype(np.int8)
        return cls(q, scale)

    def _deq(self, a: int, b: int) -> np.ndarray:
        return self.q[a:b].astype(np.float32) * self.scale[a:b, None]

    def _chunk_matmul(self, x: np.ndarray, a: int, b: int) -> np.ndarray:
        # One scale per OUTPUT row, so it factors out of the dot product:
        #   y_j = sum_i (q_ji * s_j) x_i = s_j * sum_i q_ji x_i
        # Apply it to the [T, rows] result instead of the [rows, cols] weights: one
        # multiply pass over the matrix saved.
        return (x @ self.q[a:b].astype(np.float32).T) * self.scale[a:b]

    def rows(self, ids: np.ndarray) -> np.ndarray:
        return self.q[ids].astype(np.float32) * self.scale[ids, None]

    @property
    def nbytes(self) -> int:
        return self.q.nbytes + self.scale.nbytes


class Int4Weight(QuantWeight):
    """INT4 in groups of 32 along each row, float16 scale per group, no zero point.

    Scale: s = m / -8 where m is the group's largest-magnitude weight, sign included. The
    scale can be negative; q * s still reproduces m exactly at q = -8, and the opposite
    side of zero gets levels down to 7 * |s|. The first version used s = max|w| / 7 with
    q in [-7, 7]: 15 levels, steps 8/7 coarser, 12% more weight error, and WikiText-2
    perplexity 18.90 instead of 18.17 (found by comparing against llama.cpp; see
    docs/stretch-llama-cpp.md).

    Packing, as in llama.cpp's Q4_0: within a group of 32, byte k holds element k in its
    low nibble and element k+16 in its high nibble. Unpacking is then two shifts writing
    into the two halves of the group, with no interleaving:

        low  = (byte << 4) >> 4     arithmetic shift on int8: sign-extends the low nibble
        high =  byte >> 4           arithmetic shift: sign-extends the high nibble
    """

    def __init__(self, packed: np.ndarray, scale: np.ndarray, cols: int):
        assert packed.dtype == np.uint8 and scale.dtype == np.float16
        assert packed.shape == (scale.shape[0], cols // GROUP, GROUP // 2) and scale.shape[1] == cols // GROUP
        self.packed, self.scale, self.shape = packed, scale, (packed.shape[0], cols)

    @classmethod
    def quantize(cls, w: np.ndarray) -> "Int4Weight":
        w = np.asarray(w, dtype=np.float32)
        R, C = w.shape
        if C % GROUP:
            raise ValueError(f"cols {C} not a multiple of the group size {GROUP}")
        g = w.reshape(R, C // GROUP, GROUP)
        m = np.take_along_axis(g, np.abs(g).argmax(axis=2)[:, :, None], axis=2)[:, :, 0]
        scale = (m / -8.0).astype(np.float16)
        # Quantize with the scale exactly as it will be stored (float16), not the float32
        # one it was computed from: dequantization will only ever see the stored value.
        s = scale.astype(np.float32)
        safe = np.where(s != 0, s, np.float32(1.0))  # an all-zero group: q = 0
        q = np.clip(np.round(g / safe[:, :, None]), -8, 7).astype(np.int8)
        lo = q[:, :, : GROUP // 2].view(np.uint8) & 0x0F
        hi = q[:, :, GROUP // 2 :].view(np.uint8) & 0x0F
        return cls((lo | (hi << 4)).astype(np.uint8), scale, C)

    def _unpack(self, packed: np.ndarray) -> np.ndarray:
        """uint8 [n, G, 16] -> int8 [n, G, 32] in [-8, 7]."""
        p = packed.view(np.int8)
        h = GROUP // 2
        q = np.empty(p.shape[:-1] + (GROUP,), dtype=np.int8)
        np.left_shift(p, 4, out=q[..., :h])
        np.right_shift(q[..., :h], 4, out=q[..., :h])
        np.right_shift(p, 4, out=q[..., h:])
        return q

    def _deq_packed(self, packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
        w = self._unpack(packed).astype(np.float32)
        w *= scale.astype(np.float32)[..., None]
        return w.reshape(packed.shape[0], self.shape[1])

    def _deq(self, a: int, b: int) -> np.ndarray:
        return self._deq_packed(self.packed[a:b], self.scale[a:b])

    def rows(self, ids: np.ndarray) -> np.ndarray:
        return self._deq_packed(self.packed[ids], self.scale[ids])

    @property
    def nbytes(self) -> int:
        return self.packed.nbytes + self.scale.nbytes


def split_quant(quant: str) -> tuple[str, str]:
    """"int4+int8head" -> ("int4", "int8"): (format for the layer projections, format
    for the embedding/output matrix). Plain "int8" -> ("int8", "int8")."""
    if quant not in QUANT_TYPES:
        raise ValueError(f"unknown quant {quant!r}; expected one of {QUANT_TYPES}")
    if "+" in quant:
        layer_q, head = quant.split("+")
        return layer_q, head.removesuffix("head")
    return quant, quant


def tensor_quant(name: str, quant: str) -> str:
    """Which format one tensor of the checkpoint gets under `quant`."""
    layer_q, head_q = split_quant(quant)
    if name == "model.embed_tokens.weight":
        return head_q
    if name.endswith("proj.weight"):  # q/k/v/o and gate/up/down: the 7 big matrices per layer
        return layer_q
    return "f32"  # norm gains and biases


def to_tensors(name: str, w: np.ndarray | QuantWeight) -> dict[str, np.ndarray]:
    """How a weight is stored in a quantized .safetensors file."""
    if isinstance(w, Int8Weight):
        return {name + ".q": w.q, name + ".scale": w.scale}
    if isinstance(w, Int4Weight):
        return {name + ".packed": w.packed, name + ".scale": w.scale}
    return {name: w}


def from_tensors(st, name: str) -> np.ndarray | QuantWeight:
    """Read one weight back from a file written with to_tensors. Each array is copied
    into memory in one allocation at its final (small) size: no float32 detour."""
    get = lambda n: np.array(st.raw(n))  # noqa: E731
    if name + ".q" in st.tensors:
        return Int8Weight(get(name + ".q"), get(name + ".scale"))
    if name + ".packed" in st.tensors:
        packed = get(name + ".packed")
        return Int4Weight(packed, get(name + ".scale"), packed.shape[1] * GROUP)
    return get(name)


def quantize(w: np.ndarray, quant: str) -> np.ndarray | QuantWeight:
    if quant == "f32":
        return w
    if quant == "int8":
        return Int8Weight.quantize(w)
    if quant == "int4":
        return Int4Weight.quantize(w)
    raise ValueError(f"unknown quant {quant!r}; expected one of {QUANT_TYPES}")


def linear(x: np.ndarray, w: np.ndarray | QuantWeight) -> np.ndarray:
    """y = x @ W.T for a float32 array or a quantized weight."""
    return x @ w.T if isinstance(w, np.ndarray) else w.matmul(x)


def embed_rows(w: np.ndarray | QuantWeight, ids: np.ndarray) -> np.ndarray:
    return w[ids] if isinstance(w, np.ndarray) else w.rows(ids)


def weight_bytes(w: np.ndarray | QuantWeight) -> int:
    return w.nbytes
