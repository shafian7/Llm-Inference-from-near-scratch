"""Stretch goal: the decode step on the Apple GPU, with hand-written Metal kernels.

The NumPy engine stays the reference. This module runs the same model on the GPU for
one token at a time, which is where quantization pays off: decode reads every weight
once per token, so its speed is set by bytes moved.

How a step runs:
    CPU: write (token, position) into a small shared buffer
    GPU: one command buffer, ~290 dispatches, in order:
           embed -> 24 x [rmsnorm, q/k/v matvec, rope + cache write, attention,
                          o matvec (+= x), rmsnorm, gate, up, swiglu, down matvec (+= x)]
           -> rmsnorm -> output matvec -> logits
    CPU: read the logits (same memory: no copy) and pick the next token

The list of dispatches never changes: position and token come from the shared buffer,
so it's recorded once ("plan") and replayed every token.

Unified memory: every buffer here is MTLResourceStorageModeShared, which on Apple silicon
is ordinary RAM both processors address. NumPy views wrap the same bytes.
"""

from __future__ import annotations

import ctypes
import struct
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np

from engine.config import Qwen2Config
from engine.model import rope_cos_sin
from engine.safetensors import SafeTensorsFile

HERE = Path(__file__).parent / "metal"
SHIM, KERNELS = HERE / "shim.m", HERE / "kernels.metal"
LIB = HERE / "build" / "libmetalshim.dylib"
KERNEL_NAMES = ["matvec_f32", "matvec_q8", "matvec_q4", "embed_f32", "embed_q8", "embed_q4",
                "rmsnorm", "rope_cache", "attention", "swiglu"]
MAX_CTX = 4096  # attention keeps one score per position in threadgroup memory
FLAG_BIAS, FLAG_ACCUMULATE = 1, 2
ROWS_PER_TG = 8  # simdgroups per threadgroup
ROWS_PER_SIMDGROUP = {"f32": 1, "q8": 1, "q4": 2}  # NR8 / NR4 in kernels.metal

_lib = None


def lib() -> ctypes.CDLL:
    """Build the Objective-C shim with the system clang if needed, then load it."""
    global _lib
    if _lib is not None:
        return _lib
    if not LIB.exists() or LIB.stat().st_mtime < SHIM.stat().st_mtime:
        LIB.parent.mkdir(exist_ok=True)
        subprocess.run(["clang", "-O2", "-fobjc-arc", "-dynamiclib", "-framework", "Metal",
                        "-framework", "Foundation", str(SHIM), "-o", str(LIB)], check=True)
    L = ctypes.CDLL(str(LIB))
    vp, cp, ui = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint
    L.mtl_ctx_new.restype = vp
    L.mtl_ctx_new.argtypes = [cp, ctypes.POINTER(cp), ctypes.c_int, cp, ctypes.c_int]
    L.mtl_release.argtypes = [vp]
    L.mtl_buf_new.restype = vp
    L.mtl_buf_new.argtypes = [ctypes.c_size_t]
    L.mtl_buf_ptr.restype = vp
    L.mtl_buf_ptr.argtypes = [vp]
    L.mtl_plan_new.restype = vp
    L.mtl_plan_add.argtypes = [vp, ctypes.c_int, ctypes.c_int, ctypes.POINTER(vp), cp, ctypes.c_int,
                               ui, ui, ui, ui, ui, ui]
    L.mtl_plan_len.restype = ctypes.c_int
    L.mtl_plan_len.argtypes = [vp]
    L.mtl_run.restype = ctypes.c_double
    L.mtl_run.argtypes = [vp, ctypes.POINTER(vp), ctypes.c_int, cp, ctypes.c_int]
    L.mtl_device_name.argtypes = [cp, ctypes.c_int]
    _lib = L
    return L


def device_name() -> str:
    out = ctypes.create_string_buffer(256)
    lib().mtl_device_name(out, 256)
    return out.value.decode()


class Buffer:
    """GPU-visible memory with a NumPy view of the same bytes."""

    def __init__(self, nbytes: int):
        self.nbytes = nbytes
        self.handle = lib().mtl_buf_new(nbytes)
        if not self.handle:
            raise MemoryError(f"Metal buffer of {nbytes} bytes")
        ptr = lib().mtl_buf_ptr(self.handle)
        self._raw = (ctypes.c_uint8 * max(nbytes, 1)).from_address(ptr)

    def view(self, dtype, shape) -> np.ndarray:
        return np.frombuffer(self._raw, dtype=dtype, count=int(np.prod(shape))).reshape(shape)

    @classmethod
    def of(cls, arr: np.ndarray) -> "Buffer":
        arr = np.ascontiguousarray(arr)
        b = cls(arr.nbytes)
        b.view(arr.dtype, arr.shape)[...] = arr
        return b

    def __del__(self):
        if getattr(self, "handle", None) and _lib is not None:
            _lib.mtl_release(self.handle)
            self.handle = None


class Metal:
    """Compiled kernels plus a command queue. `source` can be swapped (tests plant bugs)."""

    def __init__(self, source: str | None = None):
        source = KERNELS.read_text() if source is None else source
        names = (ctypes.c_char_p * len(KERNEL_NAMES))(*[n.encode() for n in KERNEL_NAMES])
        err = ctypes.create_string_buffer(4096)
        self.ctx = lib().mtl_ctx_new(source.encode(), names, len(KERNEL_NAMES), err, 4096)
        if not self.ctx:
            raise RuntimeError(f"Metal kernel compile failed: {err.value.decode()}")

    def run(self, *plans: "Plan") -> float:
        """Run plans back to back in one command buffer; returns GPU milliseconds."""
        arr = (ctypes.c_void_p * len(plans))(*[p.handle for p in plans])
        err = ctypes.create_string_buffer(1024)
        ms = lib().mtl_run(self.ctx, arr, len(plans), err, 1024)
        if ms < 0:
            raise RuntimeError(f"Metal command buffer failed: {err.value.decode()}")
        return ms

    def __del__(self):
        if getattr(self, "ctx", None) and _lib is not None:
            _lib.mtl_release(self.ctx)


class Plan:
    """A recorded list of dispatches."""

    def __init__(self):
        self.handle = lib().mtl_plan_new()
        self._keep: list[Buffer] = []  # buffers must outlive the plan

    def add(self, kernel: str, buffers: list[Buffer], args: bytes, grid: int, group: int) -> None:
        self._keep += buffers
        hs = (ctypes.c_void_p * len(buffers))(*[b.handle for b in buffers])
        lib().mtl_plan_add(self.handle, KERNEL_NAMES.index(kernel), len(buffers), hs, args, len(args),
                           grid, 1, 1, group, 1, 1)

    def __len__(self) -> int:
        return lib().mtl_plan_len(self.handle)

    def __del__(self):
        if getattr(self, "handle", None) and _lib is not None:
            _lib.mtl_release(self.handle)


# --- weights on the GPU ----------------------------------------------------------------


class GPUWeight:
    """One weight matrix in GPU buffers: f32 [W], q8 [q, scale] or q4 [packed, scale]."""

    def __init__(self, kind: str, bufs: list[Buffer], rows: int, cols: int):
        self.kind, self.bufs, self.rows, self.cols = kind, bufs, rows, cols

    @property
    def nbytes(self) -> int:
        return sum(b.nbytes for b in self.bufs)

    @classmethod
    def from_weight(cls, w) -> "GPUWeight":
        """From a CPU weight (float32 array, Int8Weight or Int4Weight); used by the tests."""
        from engine.quant import Int4Weight, Int8Weight

        if isinstance(w, Int8Weight):
            return cls("q8", [Buffer.of(w.q), Buffer.of(w.scale)], *w.shape)
        if isinstance(w, Int4Weight):
            return cls("q4", [Buffer.of(w.packed), Buffer.of(w.scale)], *w.shape)
        return cls("f32", [Buffer.of(np.asarray(w, np.float32))], *w.shape)


def add_matvec(plan: Plan, W: GPUWeight, x: Buffer, y: Buffer, bias: Buffer | None = None,
               accumulate: bool = False, dummy: Buffer | None = None) -> None:
    """y = W x (+ bias) (+ y)."""
    flags = (FLAG_BIAS if bias is not None else 0) | (FLAG_ACCUMULATE if accumulate else 0)
    bias = bias if bias is not None else (dummy or Buffer(4))
    args = struct.pack("III", W.rows, W.cols, flags)
    grid = -(-W.rows // (ROWS_PER_TG * ROWS_PER_SIMDGROUP[W.kind]))
    plan.add(f"matvec_{W.kind}", W.bufs + [x, y, bias], args, grid, 32 * ROWS_PER_TG)


def add_rmsnorm(plan: Plan, x: Buffer, w: Buffer, out: Buffer, n: int, eps: float) -> None:
    plan.add("rmsnorm", [x, w, out], struct.pack("If", n, eps), 1, 256)


# --- the model -------------------------------------------------------------------------


class GPUModel:
    """Qwen2 decode on the GPU. Weights come straight from the checkpoint file into GPU
    buffers (float32: widened from bf16 in place; INT8/INT4: from model-<quant>.safetensors),
    so no CPU copy of the model is ever made."""

    def __init__(self, model_dir: str | Path, quant: str = "f32", max_len: int = 2048,
                 metal: Metal | None = None):
        if max_len > MAX_CTX:
            raise ValueError(f"max_len {max_len} > {MAX_CTX}: attention keeps scores in threadgroup memory")
        model_dir = Path(model_dir)
        self.cfg = cfg = Qwen2Config.from_file(model_dir / "config.json")
        self.quant, self.max_len, self.pos = quant, max_len, 0
        self.metal = metal or Metal()
        if quant == "f32":
            path = model_dir / "model.safetensors"
        else:
            path = model_dir / f"model-{quant}.safetensors"
            if not path.exists():
                raise FileNotFoundError(f"{path.name} missing: run scripts/quantize.py {quant}")

        with SafeTensorsFile(path) as st:
            W = lambda n: self._load(st, n)  # noqa: E731
            V = lambda n: self._load(st, n).bufs[0]  # noqa: E731  (a float32 vector)
            self.embed = W("model.embed_tokens.weight")
            self.final_norm = V("model.norm.weight")
            self.layers = []
            for i in range(cfg.num_hidden_layers):
                p = f"model.layers.{i}."
                self.layers.append(dict(
                    in_norm=V(p + "input_layernorm.weight"), post_norm=V(p + "post_attention_layernorm.weight"),
                    wq=W(p + "self_attn.q_proj.weight"), bq=V(p + "self_attn.q_proj.bias"),
                    wk=W(p + "self_attn.k_proj.weight"), bk=V(p + "self_attn.k_proj.bias"),
                    wv=W(p + "self_attn.v_proj.weight"), bv=V(p + "self_attn.v_proj.bias"),
                    wo=W(p + "self_attn.o_proj.weight"), w_gate=W(p + "mlp.gate_proj.weight"),
                    w_up=W(p + "mlp.up_proj.weight"), w_down=W(p + "mlp.down_proj.weight")))
        self._build()

    @staticmethod
    def _load(st: SafeTensorsFile, name: str) -> GPUWeight:
        def raw_into(n: str) -> Buffer:
            info = st.tensors[n]
            b = Buffer(info.nbytes * (2 if info.dtype == "BF16" else 1))
            if info.dtype == "BF16":  # widen in place: bf16 is the top half of a float32
                u = b.view(np.uint32, info.shape)
                u[...] = st.raw(n)
                u <<= 16
            else:
                b.view(st.raw(n).dtype, info.shape)[...] = st.raw(n)
            return b

        if name + ".q" in st.tensors:
            rows, cols = st.tensors[name + ".q"].shape
            return GPUWeight("q8", [raw_into(name + ".q"), raw_into(name + ".scale")], rows, cols)
        if name + ".packed" in st.tensors:
            rows, g, _ = st.tensors[name + ".packed"].shape
            return GPUWeight("q4", [raw_into(name + ".packed"), raw_into(name + ".scale")], rows, g * 32)
        shape = st.tensors[name].shape
        return GPUWeight("f32", [raw_into(name)], shape[0], shape[1] if len(shape) > 1 else 1)

    def _build(self) -> None:
        cfg = self.cfg
        D, F, V = cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size
        nq, nkv, hd, L = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.num_hidden_layers
        f32 = lambda n: Buffer(4 * n)  # noqa: E731
        self.step_buf = Buffer(8)  # struct Step { uint token; uint pos; }
        self.step_view = self.step_buf.view(np.uint32, (2,))
        x, h, q, k, v, att = f32(D), f32(D), f32(nq * hd), f32(nkv * hd), f32(nkv * hd), f32(nq * hd)
        g, u, a = f32(F), f32(F), f32(F)
        self.logits_buf = f32(V)
        self.logits = self.logits_buf.view(np.float32, (V,))
        cache_shape = (L, nkv, self.max_len, hd)
        self.cache_k, self.cache_v = f32(int(np.prod(cache_shape))), f32(int(np.prod(cache_shape)))
        cos, sin = rope_cos_sin(np.arange(self.max_len), hd, cfg.rope_theta)  # same tables as NumPy
        self.cos, self.sin = Buffer.of(cos), Buffer.of(sin)
        dummy = Buffer(4)
        self._x = x  # for tests

        body = Plan()
        e = self.embed
        body.add(f"embed_{e.kind}", e.bufs + [x, self.step_buf], struct.pack("I", D), -(-D // 256), 256)
        for i, Ly in enumerate(self.layers):
            add_rmsnorm(body, x, Ly["in_norm"], h, D, cfg.rms_norm_eps)
            add_matvec(body, Ly["wq"], h, q, bias=Ly["bq"], dummy=dummy)
            add_matvec(body, Ly["wk"], h, k, bias=Ly["bk"], dummy=dummy)
            add_matvec(body, Ly["wv"], h, v, bias=Ly["bv"], dummy=dummy)
            geo = struct.pack("IIII", i, self.max_len, nq, nkv)
            body.add("rope_cache", [q, k, v, self.cos, self.sin, self.cache_k, self.cache_v, self.step_buf],
                     geo, nq + nkv, 32)
            body.add("attention", [q, self.cache_k, self.cache_v, att, self.step_buf], geo, nq, 256)
            add_matvec(body, Ly["wo"], att, x, accumulate=True, dummy=dummy)  # x += o_proj(att)
            add_rmsnorm(body, x, Ly["post_norm"], h, D, cfg.rms_norm_eps)
            add_matvec(body, Ly["w_gate"], h, g, dummy=dummy)
            add_matvec(body, Ly["w_up"], h, u, dummy=dummy)
            body.add("swiglu", [g, u, a], struct.pack("I", F), -(-F // 256), 256)
            add_matvec(body, Ly["w_down"], a, x, accumulate=True, dummy=dummy)  # x += down(...)
        head = Plan()
        add_rmsnorm(head, x, self.final_norm, h, D, cfg.rms_norm_eps)
        add_matvec(head, self.embed, h, self.logits_buf, dummy=dummy)  # tied output head
        self.body, self.head = body, head
        self.last_gpu_ms = 0.0

    @property
    def weight_bytes(self) -> int:
        ws = [self.embed] + [w for Ly in self.layers for w in Ly.values() if isinstance(w, GPUWeight)]
        return sum(w.nbytes for w in ws)

    def reset(self) -> None:
        """Forget the sequence. The cache needn't be cleared: attention only reads 0..pos."""
        self.pos = 0

    def step(self, token: int, want_logits: bool = True) -> np.ndarray | None:
        """Feed one token at the next position; return its next-token logits (a copy)."""
        if self.pos >= self.max_len:
            raise ValueError(f"KV cache full: {self.max_len} positions")
        self.step_view[0], self.step_view[1] = token, self.pos
        self.last_gpu_ms = self.metal.run(self.body, self.head) if want_logits else self.metal.run(self.body)
        self.pos += 1
        return self.logits.copy() if want_logits else None


def generate_gpu(gm: GPUModel, prompt_ids: list[int], max_new_tokens: int,
                 stop_ids: set[int] | frozenset[int] = frozenset(),
                 pick: Callable[[np.ndarray, list[int]], int] | None = None):
    """Same contract as engine.model.generate_cached, on the GPU.

    Prefill feeds the prompt one token at a time through the decode kernels (no batched
    matmul kernel yet), skipping the 151,936-row output head until the last prompt token.
    """
    gm.reset()
    for t in prompt_ids[:-1]:
        gm.step(t, want_logits=False)
    logits = gm.step(prompt_ids[-1])
    seen = list(prompt_ids)
    for step in range(max_new_tokens):
        nxt = int(np.argmax(logits)) if pick is None else pick(logits, seen)
        yield nxt
        if nxt in stop_ids or step == max_new_tokens - 1:
            return
        seen.append(nxt)
        logits = gm.step(nxt)
