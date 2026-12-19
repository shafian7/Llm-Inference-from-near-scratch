"""Stretch: the Metal decode path must compute what the NumPy engine computes.

The NumPy engine is the reference here; it was itself verified against transformers in
phases 3, 4 and 6. Kernel by kernel first (where a bug shows up first), then the whole
decode step at every position, then greedy text. Planted kernel bugs check that these
comparisons can fail.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Metal is macOS-only")

from engine import gpu  # noqa: E402
from engine.gpu import Buffer, GPUModel, GPUWeight, Plan, add_matvec, add_rmsnorm, generate_gpu  # noqa: E402
from engine.model import KVCache, Qwen2Model, generate_greedy_cached, rms_norm  # noqa: E402
from engine.quant import Int4Weight, Int8Weight  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402

MODEL_DIR = ROOT / "models" / "qwen2.5-0.5b-instruct"
WIKI = ROOT / "data" / "wikitext-2" / "wikitext-2-raw" / "wiki.test.raw"
needs_model = pytest.mark.skipif(not (MODEL_DIR / "model.safetensors").exists(), reason="model not downloaded")
needs_quantized = pytest.mark.skipif(not (MODEL_DIR / "model-int4.safetensors").exists(),
                                     reason="run scripts/quantize.py int8 int4")

# Measured: GPU vs NumPy logits differ by <= ~1e-4 (different float32 summation order);
# planted kernel bugs differ by > 1 or produce NaN. Same tolerance as phases 3 and 4.
TOL = 1e-3
CHAT = "<|im_start|>user\nExplain how a CPU cache works.<|im_end|>\n<|im_start|>assistant\n"
QUANTS = ["f32", "int8", "int4"]


@pytest.fixture(scope="module")
def metal():
    return gpu.Metal()


# ------------------------------------------------------------------ kernel by kernel

def make_weight(kind, rows, cols, seed):
    w = np.random.default_rng(seed).normal(0, 0.05, (rows, cols)).astype(np.float32)
    return {"f32": w, "int8": Int8Weight.quantize(w), "int4": Int4Weight.quantize(w)}[kind]


def dense(w):
    return w.astype(np.float64) if isinstance(w, np.ndarray) else w.dequantize().astype(np.float64)


@pytest.mark.parametrize("kind", QUANTS)
@pytest.mark.parametrize("rows,cols", [(1, 896), (13, 896), (128, 896), (4864, 896), (896, 4864), (30_001, 896)])
@pytest.mark.parametrize("bias,accumulate", [(False, False), (True, False), (False, True)])
def test_matvec(metal, kind, rows, cols, bias, accumulate):
    rng = np.random.default_rng(rows + cols)
    w = make_weight(kind, rows, cols, rows)
    x = rng.normal(0, 1, cols).astype(np.float32)
    b = rng.normal(0, 1, rows).astype(np.float32)
    y0 = rng.normal(0, 1, rows).astype(np.float32)
    xb, yb, bb = Buffer.of(x), Buffer.of(y0), Buffer.of(b)
    p = Plan()
    add_matvec(p, GPUWeight.from_weight(w), xb, yb, bias=bb if bias else None, accumulate=accumulate)
    metal.run(p)
    want = dense(w) @ x.astype(np.float64) + (b if bias else 0) + (y0 if accumulate else 0)
    np.testing.assert_allclose(yb.view(np.float32, (rows,)), want, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("kind", QUANTS)
def test_embed_lookup(metal, kind):
    w = make_weight(kind, 50, 896, 1)
    W = GPUWeight.from_weight(w)
    out, step = Buffer(4 * 896), Buffer(8)
    p = Plan()
    import struct
    p.add(f"embed_{W.kind}", W.bufs + [out, step], struct.pack("I", 896), 4, 256)
    for token in (0, 17, 49):
        step.view(np.uint32, (2,))[:] = (token, 0)
        metal.run(p)
        want = w[token] if isinstance(w, np.ndarray) else w.rows(np.array([token]))[0]
        np.testing.assert_array_equal(out.view(np.float32, (896,)), want)


def test_rmsnorm(metal):
    rng = np.random.default_rng(0)
    x = (rng.normal(0, 1, 896) * 300).astype(np.float32)  # residual-stream scale, see phase 3
    w = rng.normal(1, 0.1, 896).astype(np.float32)
    xb, wb, out = Buffer.of(x), Buffer.of(w), Buffer(4 * 896)
    p = Plan()
    add_rmsnorm(p, xb, wb, out, 896, 1e-6)
    metal.run(p)
    np.testing.assert_allclose(out.view(np.float32, (896,)), rms_norm(x, w, 1e-6), rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------- the whole decode step

@pytest.fixture(scope="module")
def tok():
    return Tokenizer(MODEL_DIR / "tokenizer.json")


@needs_model
@needs_quantized
@pytest.mark.parametrize("quant", QUANTS)
def test_every_step_matches_cpu(tok, quant):
    """Logits at every one of 16 prompt + 40 generated positions vs the NumPy KV-cache path."""
    cpu = Qwen2Model(MODEL_DIR, quant)
    gm = GPUModel(MODEL_DIR, quant, max_len=128)
    ids = tok.encode(CHAT)
    cache = KVCache(cpu.cfg, 128)
    seq, worst = list(ids), 0.0
    for i, t in enumerate(seq):
        want = cpu.forward([t], last_only=True, cache=cache)
        got = gm.step(t)
        worst = max(worst, float(np.abs(got - want).max()))
        assert np.abs(got - want).max() < TOL, f"{quant} position {i}"
        assert got.argmax() == want.argmax(), f"{quant} position {i}"
        if i == len(seq) - 1 and len(seq) < len(ids) + 40:
            seq.append(int(want.argmax()))
    print(f"\n{quant}: worst |Δlogit| over {len(seq)} positions {worst:.1e}")


@needs_model
@needs_quantized
@pytest.mark.parametrize("quant", QUANTS)
def test_greedy_text_matches_cpu(tok, quant):
    ids = tok.encode(CHAT)
    want = list(generate_greedy_cached(Qwen2Model(MODEL_DIR, quant), ids, 64))
    got = list(generate_gpu(GPUModel(MODEL_DIR, quant, max_len=128), ids, 64))
    assert got == want


@needs_model
@needs_quantized
@pytest.mark.skipif(not WIKI.exists(), reason="WikiText-2 not downloaded")
def test_long_context(tok):
    """600 positions: attention's loops over positions wrap many times (256 threads)."""
    ids = tok.encode(WIKI.read_text(encoding="utf-8")[:4000])[:600]
    gm = GPUModel(MODEL_DIR, "int8", max_len=600)
    for t in ids[:-1]:
        gm.step(t, want_logits=False)
    got = gm.step(ids[-1])
    want = Qwen2Model(MODEL_DIR, "int8").forward(ids, last_only=True)
    assert np.abs(got - want).max() < TOL


@needs_model
def test_limits():
    with pytest.raises(ValueError):
        GPUModel(MODEL_DIR, "f32", max_len=gpu.MAX_CTX + 1)


@needs_model
@needs_quantized
def test_cache_full_raises():
    gm = GPUModel(MODEL_DIR, "int8", max_len=2)
    gm.step(1)
    gm.step(2)
    with pytest.raises(ValueError, match="cache full"):
        gm.step(3)


# ------------------------------------------------- would these tests catch a bug?

PLANTED_BUGS = {
    # INT4 nibbles read as unsigned 0..15: every negative weight becomes large and positive
    "q4_no_sign_extension": ("int4", "acc[r] += float(scale[at]) * (d - 8.0f * xsum);",
                             "acc[r] += float(scale[at]) * d;"),
    # the new token doesn't attend to itself (at position 0: nothing to attend to -> NaN)
    "attention_skips_self": ("int8", "uint S = st.pos + 1;", "uint S = st.pos;"),
    # queries rotated the wrong way, keys right: relative positions come out wrong
    "rope_q_wrong_direction": ("int8", "h[j] = x0 * c - x1 * s;", "h[j] = x0 * c + x1 * s;"),
    # the 1/sqrt(64) attention scale forgotten
    "attention_unscaled": ("int8", "d *= 0.125f;", "d *= 1.0f;"),
}


@needs_model
@needs_quantized
@pytest.mark.parametrize("bug", PLANTED_BUGS)
def test_planted_kernel_bug_is_caught(tok, bug):
    quant, old, new = PLANTED_BUGS[bug]
    src = gpu.KERNELS.read_text()
    assert src.count(old) == 1, "bug pattern no longer matches kernels.metal; update it"
    gm = GPUModel(MODEL_DIR, quant, max_len=64, metal=gpu.Metal(src.replace(old, new)))
    ids = tok.encode(CHAT)
    with np.errstate(invalid="ignore"):
        got = np.stack([gm.step(t) for t in ids])
        want = Qwen2Model(MODEL_DIR, quant).forward(ids)
        diff = float(np.abs(got - want).max())
    print(f"\n{bug}: max |Δlogit| {diff:.1f}")
    assert np.isnan(diff) or diff > 100 * TOL
