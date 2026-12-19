"""Phase 6: INT8 / INT4 weight quantization.

Three separate claims, three kinds of test:

1. The FORMAT is right: every weight comes back within half a quantization step,
   |w - dequant(w)| <= scale / 2, nibbles are packed and sign-extended correctly, and the
   storage is the advertised size. This is the only place format bugs can be caught:
   the reference comparison below loads OUR dequantized weights, so a format bug would
   be on both sides of it.
2. The COMPUTE PATH is right: our quantized forward pass (chunked, threaded, scale
   applied after the matmul for INT8) matches transformers in float64 running the very
   same dequantized weights, within phase 3's tolerance. What's left between the
   quantized model and the original is then quantization error alone.
3. The MEASUREMENT is right: our perplexity on a window equals the reference model's
   own cross-entropy on that window.

How much accuracy quantization costs is a measurement, not a test:
scripts/perplexity.py, written up in docs/phase6-quantization.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine.quant as qm  # noqa: E402
from engine import perplexity as P  # noqa: E402
from engine.model import Qwen2Model, generate_greedy_cached  # noqa: E402
from engine.quant import GROUP, Int4Weight, Int8Weight, quantize  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402

MODEL_DIR = ROOT / "models" / "qwen2.5-0.5b-instruct"
WIKI = ROOT / "data" / "wikitext-2" / "wikitext-2-raw" / "wiki.test.raw"
needs_model = pytest.mark.skipif(not (MODEL_DIR / "model.safetensors").exists(), reason="model not downloaded")

LOGIT_TOL = 1e-3  # phase 3's tolerance, re-measured here (see test docstrings)
CHAT = "<|im_start|>user\nExplain how a CPU cache works.<|im_end|>\n<|im_start|>assistant\n"
LONG = ("<|im_start|>system\nYou are a careful assistant.<|im_end|>\n<|im_start|>user\n"
        "Here is some code:\n\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n"
        "    return a\n\nWhat does fib(10) return, and what is its time complexity? Also translate "
        "'the cache is warm' into French, Japanese (日本語) and Arabic (العربية).<|im_end|>\n"
        "<|im_start|>assistant\n")


def weights(seed=0, shape=(300, 896)):
    """Realistic-ish weights: roughly normal, a few outliers, one all-zero row."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.02, shape).astype(np.float32)
    w[rng.integers(0, shape[0], 20), rng.integers(0, shape[1], 20)] = 0.5  # outliers
    w[7] = 0.0
    return w


def step_ratio(W, w: np.ndarray) -> float:
    """max over all weights of |w - dequant| / allowed, where allowed is half a step,
    |scale| / 2 (plus float16 slack for INT4). <= 1 for correct rounding.

    One INT4 exception, inherent to Q4_0's range [-8, 7]: when the group's largest
    weight is negative it sets the scale on the -8 side, and a weight on the other side
    beyond 7.5 steps (it can reach 8) clips to +7, so it is allowed one full step.
    """
    err = np.abs(w - W.dequantize())
    if isinstance(W, Int8Weight):
        s = np.broadcast_to(W.scale[:, None], w.shape)
        allowed = np.abs(s) / 2
    else:
        s = np.repeat(W.scale.astype(np.float32), GROUP, axis=1)
        safe = np.where(s != 0, s, 1)
        clipped = (w / safe) > 7.5
        allowed = np.where(clipped, np.abs(s), np.abs(s) / 2)
        # The scale is stored in float16 (relative rounding <= 2^-11), so a weight up to
        # 8 steps out can land up to 8 * 2^-11 of a step further than the ideal scale says.
        allowed = allowed + np.abs(s) * 8 * 2.0**-11
    ok = allowed > 0
    assert (err[~ok] == 0).all(), "a zero scale must mean an exactly-zero block"
    return float((err[ok] / allowed[ok]).max())


# --------------------------------------------------------------------- 1. the format

@pytest.mark.parametrize("cls", [Int8Weight, Int4Weight])
def test_roundtrip_within_half_a_step(cls):
    w = weights()
    W = cls.quantize(w)
    assert step_ratio(W, w) <= 1.0 + 1e-5


def test_int8_values_and_scale():
    w = weights()
    W = Int8Weight.quantize(w)
    assert W.q.dtype == np.int8 and W.q.min() >= -127 and W.q.max() <= 127
    # the largest |w| in each nonzero row maps to exactly +-127
    nz = np.abs(w).max(1) > 0
    assert (np.abs(W.q[nz]).max(1) == 127).all()
    assert (W.q[7] == 0).all() and W.scale[7] == 0


def test_int8_exactly_representable_weights_roundtrip_exactly():
    s = np.float32(0.01)
    q = np.arange(-127, 128, dtype=np.int8)[None, :].repeat(3, 0)
    W = Int8Weight.quantize(q.astype(np.float32) * s)
    np.testing.assert_array_equal(W.q, q)


def test_int4_nibble_unpacking_all_256_bytes():
    """Every possible byte: low nibble -> element k, high nibble -> element k+16, both
    sign-extended from 4 bits (0..7 stay, 8..15 become -8..-1)."""
    b = np.arange(256, dtype=np.uint8)
    packed = np.zeros((1, 16, 16), np.uint8)
    packed.flat[:256] = b
    W = Int4Weight(packed, np.ones((1, 16), np.float16), 16 * GROUP)
    q = W._unpack(packed).reshape(256 // 16, GROUP)
    signed = lambda n: np.where(n >= 8, n.astype(int) - 16, n)  # noqa: E731
    np.testing.assert_array_equal(q[:, :16].ravel(), signed(b & 0x0F))
    np.testing.assert_array_equal(q[:, 16:].ravel(), signed(b >> 4))


def test_int4_layout_pairs_k_with_k_plus_16():
    q = np.arange(-8, 8)                      # all 16 levels, twice
    w = np.resize(q, GROUP).astype(np.float32)[None, :]  # one group: 32 known weights
    W = Int4Weight.quantize(w)                # largest |w| is -8, so the scale is -8 / -8 = 1
    assert W.scale[0, 0] == 1.0
    k = 3
    byte = int(W.packed[0, 0, k])
    lo, hi = byte & 0xF, byte >> 4
    assert (lo if lo < 8 else lo - 16) == int(w[0, k])
    assert (hi if hi < 8 else hi - 16) == int(w[0, k + 16])
    np.testing.assert_array_equal(W.dequantize(), w)


def test_int4_scale_is_float16_and_q_in_range():
    w = weights()
    W = Int4Weight.quantize(w)
    assert W.scale.dtype == np.float16
    q = W._unpack(W.packed)
    assert q.min() >= -8 and q.max() <= 7


def test_int4_largest_weight_lands_on_minus_8():
    """Q4_0's rule: each group's largest-magnitude weight (either sign) maps to q = -8,
    so it is represented exactly, up to the float16 rounding of the scale."""
    w = weights()
    W = Int4Weight.quantize(w)
    g = w.reshape(w.shape[0], -1, GROUP)
    q = W._unpack(W.packed).reshape(g.shape)
    top = np.abs(g).argmax(axis=2)[:, :, None]
    nonzero = np.abs(g).max(axis=2) > 0
    assert (np.take_along_axis(q, top, 2)[:, :, 0][nonzero] == -8).all()
    deq = W.dequantize().reshape(g.shape)
    np.testing.assert_allclose(np.take_along_axis(deq, top, 2), np.take_along_axis(g, top, 2), rtol=2**-10)


def test_storage_size():
    w = weights(shape=(64, 896))
    assert Int8Weight.quantize(w).bits_per_weight == pytest.approx(8 + 32 / 896)
    assert Int4Weight.quantize(w).bits_per_weight == pytest.approx(4 + 16 / GROUP)
    assert quantize(w, "f32") is w


@pytest.mark.parametrize("cls", [Int8Weight, Int4Weight])
@pytest.mark.parametrize("rows,T", [(128, 1), (4864, 1), (4864, 7), (30_000, 1), (30_000, 5)])
def test_matmul_equals_dequantized_matmul(cls, rows, T):
    """The chunked, threaded matmul (and INT8's scale-after trick) computes x @ W.T for
    exactly the matrix dequantize() returns. 30,000 rows takes the output-head chunking."""
    rng = np.random.default_rng(rows + T)
    W = cls.quantize(rng.normal(0, 0.02, (rows, 896)).astype(np.float32))
    x = rng.normal(0, 1, (T, 896)).astype(np.float32)
    got = W.matmul(x)
    assert got.dtype == np.float32 and got.shape == (T, rows)
    want = x.astype(np.float64) @ W.dequantize().astype(np.float64).T
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("cls", [Int8Weight, Int4Weight])
def test_rows_equals_dequantized_rows(cls):
    W = cls.quantize(weights())
    ids = np.array([0, 7, 7, 299, 5])
    np.testing.assert_array_equal(W.rows(ids), W.dequantize()[ids])


# ------------------------------------------- would the format tests catch a bug?

def _unpack_no_sign_extension(self, packed):
    h = GROUP // 2
    q = np.empty(packed.shape[:-1] + (GROUP,), np.int8)
    q[..., :h] = packed & 0x0F            # 0..15: negative weights come back as +9..+15
    q[..., h:] = packed >> 4
    return q


def _unpack_adjacent_pairs(self, packed):
    lo = ((packed.view(np.int8) << 4) >> 4)
    hi = packed.view(np.int8) >> 4
    return np.stack([lo, hi], axis=-1).reshape(packed.shape[:-1] + (GROUP,))  # k, k+1 layout


def _int8_floor(cls, w):
    w = np.asarray(w, np.float32)
    scale = (np.abs(w).max(1) / 127).astype(np.float32)
    safe = np.where(scale > 0, scale, np.float32(1))
    return cls(np.floor(w / safe[:, None]).astype(np.int8), scale)  # floor, not round


def _int4_one_scale_per_row(cls, w):
    """Per-row INT4 (no groups): legal, but loses the bound the groups give each block."""
    R, C = w.shape
    amax = np.abs(w).max(1, keepdims=True)
    s = np.repeat((amax / 7).astype(np.float16), C // GROUP, axis=1)
    safe = np.where(s > 0, s.astype(np.float32), 1)
    q = np.clip(np.round(w.reshape(R, C // GROUP, GROUP) / safe[..., None]), -7, 7).astype(np.int8)
    lo, hi = q[..., :16].view(np.uint8) & 15, q[..., 16:].view(np.uint8) & 15
    return cls((lo | (hi << 4)).astype(np.uint8), s, C)


PLANTED_BUGS = {
    "int4_no_sign_extension": (Int4Weight, "_unpack", _unpack_no_sign_extension),
    "int4_adjacent_pairs": (Int4Weight, "_unpack", _unpack_adjacent_pairs),
    "int8_floor_not_round": (Int8Weight, "quantize", classmethod(_int8_floor)),
}


@pytest.mark.parametrize("bug", PLANTED_BUGS)
def test_planted_format_bug_is_caught(monkeypatch, bug):
    cls, attr, fn = PLANTED_BUGS[bug]
    monkeypatch.setattr(cls, attr, fn)
    w = weights()
    ratio = step_ratio(cls.quantize(w), w)
    print(f"\n{bug}: worst error = {ratio:.1f} half-steps")
    assert ratio > 1.5


def test_per_row_int4_error_is_much_larger():
    """Not a bug test: shows why INT4 uses groups. Same 4 bits, one scale per row instead
    of per 32 weights. In a row with one outlier (0.5 among weights of ~0.02), the row
    scale is 0.5/7 = 0.07, so nearly every ordinary weight rounds to 0."""
    w = weights()
    outlier_rows = np.unique(np.flatnonzero((np.abs(w) >= 0.5).any(1)))
    err = lambda W: np.abs(w - W.dequantize())[outlier_rows].mean()  # noqa: E731
    good = err(Int4Weight.quantize(w))
    per_row = err(_int4_one_scale_per_row(Int4Weight, w))
    print(f"\nmean |error| in rows with an outlier: groups of 32 {good:.2e}, one scale per row {per_row:.2e}")
    assert per_row > 5 * good


# ------------------------------------------- the quantized file (scripts/quantize.py)

def test_writer_roundtrips_through_official_library(tmp_path):
    """Our safetensors writer produces files the official library reads back exactly,
    and our own reader too."""
    safetensors_numpy = pytest.importorskip("safetensors.numpy")
    from engine.safetensors import SafeTensorsFile, save_safetensors

    rng = np.random.default_rng(3)
    tensors = {"a.scale": rng.normal(size=(5,)).astype(np.float32),
               "b.packed": rng.integers(0, 256, (3, 2, 16), dtype=np.uint8),
               "c.q": rng.integers(-127, 128, (7, 9), dtype=np.int8),
               "d.scale": rng.normal(size=(3, 2)).astype(np.float16)}
    path = tmp_path / "t.safetensors"
    save_safetensors(path, tensors, {"quant": "int4"})
    official = safetensors_numpy.load_file(str(path))
    with SafeTensorsFile(path) as st:
        assert st.metadata == {"quant": "int4"}
        for k, v in tensors.items():
            np.testing.assert_array_equal(official[k], v)
            assert official[k].dtype == v.dtype
            np.testing.assert_array_equal(st.raw(k), v)
            assert (st.data_start + st.tensors[k].begin) % v.dtype.itemsize == 0  # aligned


@needs_model
@pytest.mark.parametrize("quant", ["int8", "int4", "int4+int8head"])
def test_quantized_file_loads_identical_weights(tmp_path, quant):
    """A model loaded from model-<quant>.safetensors holds bit-identical weights to one
    quantized on the fly from the original checkpoint."""
    import shutil

    sys.path.insert(0, str(ROOT / "scripts"))
    from quantize import write_quantized

    d = tmp_path / "m"
    d.mkdir()
    for f in ("config.json", "model.safetensors"):
        (d / f).symlink_to(MODEL_DIR / f)
    write_quantized(d, quant)
    a = Qwen2Model(d, quant)
    b = Qwen2Model(d, quant, from_file=False)
    assert a.loaded_from.name == f"model-{quant}.safetensors" and b.loaded_from.name == "model.safetensors"

    def same(x, y):
        assert type(x) is type(y)
        if isinstance(x, np.ndarray):
            np.testing.assert_array_equal(x, y)
            return
        for f in ("q", "packed", "scale"):
            if hasattr(x, f):
                np.testing.assert_array_equal(getattr(x, f), getattr(y, f))
                assert getattr(x, f).dtype == getattr(y, f).dtype

    same(a.embed, b.embed)
    same(a.final_norm, b.final_norm)
    for La, Lb in zip(a.layers, b.layers):
        for f in La.__dataclass_fields__:
            same(getattr(La, f), getattr(Lb, f))
    shutil.rmtree(d)


# ------------------------------------------------------- 2. the compute path

@pytest.fixture(scope="module")
def tok():
    return Tokenizer(MODEL_DIR / "tokenizer.json")


@pytest.fixture(scope="module")
def models():
    return {q: Qwen2Model(MODEL_DIR, q) for q in ("f32", "int8", "int4")}


@pytest.fixture(scope="module")
def ref():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    m = transformers.AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float64, attn_implementation="eager")
    return m.eval()


def load_into_reference(ref, model: Qwen2Model) -> None:
    """Overwrite the reference's big matrices with what `model` actually computes with
    (its dequantized weights; for f32, the original weights). Norms and biases are
    float32 on both sides already."""
    import torch

    def put(param, w):
        w = w if isinstance(w, np.ndarray) else w.dequantize()
        with torch.no_grad():
            param.copy_(torch.from_numpy(w.astype(np.float64)))

    put(ref.model.embed_tokens.weight, model.embed)  # tied: lm_head shares this tensor
    assert ref.lm_head.weight.data_ptr() == ref.model.embed_tokens.weight.data_ptr()
    for L, R in zip(model.layers, ref.model.layers):
        a, m = R.self_attn, R.mlp
        for param, w in ((a.q_proj.weight, L.wq), (a.k_proj.weight, L.wk), (a.v_proj.weight, L.wv),
                         (a.o_proj.weight, L.wo), (m.gate_proj.weight, L.w_gate),
                         (m.up_proj.weight, L.w_up), (m.down_proj.weight, L.w_down)):
            put(param, w)


def ref_logits(ref, ids):
    import torch

    with torch.no_grad():
        return ref(torch.tensor([ids]), use_cache=False).logits[0].numpy()


@needs_model
@pytest.mark.parametrize("quant", ["int8", "int4"])
@pytest.mark.parametrize("prompt", ["chat", "long"])
def test_quantized_forward_matches_reference(tok, models, ref, quant, prompt):
    ids = tok.encode({"chat": CHAT, "long": LONG}[prompt])
    load_into_reference(ref, models[quant])
    want = ref_logits(ref, ids)
    got = models[quant].forward(ids)
    assert got.dtype == np.float32
    diff = float(np.abs(got - want).max())
    print(f"\n{quant}/{prompt}: max |Δlogit| vs float64 reference with the same weights {diff:.1e}")
    assert diff < LOGIT_TOL
    assert (got.argmax(-1) == want.argmax(-1)).all()


@needs_model
@pytest.mark.parametrize("quant", ["int8", "int4"])
def test_quantized_greedy_matches_reference(tok, models, ref, quant):
    """32 greedy steps through the KV-cache path, against the reference re-run on the
    growing sequence."""
    ids = tok.encode(CHAT)
    load_into_reference(ref, models[quant])
    mine = list(generate_greedy_cached(models[quant], ids, 32))
    seq = list(ids)
    for _ in range(32):
        seq.append(int(ref_logits(ref, seq)[-1].argmax()))
    assert mine == seq[len(ids):]


# ------------------------------------------------------- 3. the measurement

@needs_model
@pytest.mark.skipif(not WIKI.exists(), reason="WikiText-2 not downloaded")
def test_perplexity_matches_reference_cross_entropy(tok, models, ref):
    """Our per-token NLL on a WikiText-2 window == torch cross_entropy of the reference
    (float64, original weights) on the same window and the same scored positions."""
    import torch

    load_into_reference(ref, models["f32"])
    ids = np.array(tok.encode(WIKI.read_text(encoding="utf-8")[:20_000]))
    win = P.windows(ids, 512, 1)[0]
    mine = P.nll(P.window_logprobs(models["f32"], win), P.targets(win))

    logits = torch.from_numpy(ref_logits(ref, win.tolist()))
    n = len(win)
    want = torch.nn.functional.cross_entropy(logits[n // 2 - 1 : n - 1], torch.from_numpy(win[n // 2 :]),
                                             reduction="none").numpy()
    assert mine.shape == want.shape == (256,)
    print(f"\nmax |Δnll| {np.abs(mine - want).max():.1e}, mean nll {mine.mean():.4f} vs {want.mean():.4f}")
    assert np.abs(mine - want).max() < LOGIT_TOL
    assert abs(mine.mean() - want.mean()) < 1e-4


def test_kl_and_nll_basics():
    rng = np.random.default_rng(0)
    lp = P.log_softmax_rows(rng.normal(0, 3, (4, 50)).astype(np.float32))
    np.testing.assert_allclose(np.exp(lp).sum(-1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(P.kl_divergence(lp, lp), 0.0, atol=1e-12)
    assert (P.kl_divergence(lp, P.log_softmax_rows(np.zeros((4, 50)))) > 0).all()
    tgt = np.array([0, 1, 2, 3])
    np.testing.assert_allclose(P.nll(lp, tgt), -lp[np.arange(4), tgt])
