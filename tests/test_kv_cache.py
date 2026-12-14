"""Phase 4: the KV cache must not change the model's output.

"Identical" here means identical tokens and logits within a tight tolerance, not
identical bits. Cached decoding multiplies [1, 896] rows where uncached multiplies
[T, 896] blocks, and BLAS uses different kernels (different summation order) for
those shapes. See docs/phase3-forward-pass.md, "Wrong turn 3".
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.model import KVCache, Qwen2Model, generate_greedy, generate_greedy_cached  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402

MODEL_DIR = ROOT / "models" / "qwen2.5-0.5b-instruct"
pytestmark = pytest.mark.skipif(not (MODEL_DIR / "model.safetensors").exists(), reason="model not downloaded")

# Chosen from measurements, not guessed. Correct code: max |Δlogit| <= 2.3e-4 (shape-
# dependent float32 summation order). Deliberately planted cache bugs: 20 to 25, or NaN
# (mask without the start offset, mask hiding the diagonal, RoPE restarting at 0, keys
# cached before RoPE). 1e-3 sits 4x above the noise and ~20,000x below the smallest bug.
TOL = 1e-3
STOP = {151645, 151643}

CHAT = "<|im_start|>user\nExplain how a CPU cache works.<|im_end|>\n<|im_start|>assistant\n"
STORY = "<|im_start|>user\nWrite a short story about a lighthouse keeper.<|im_end|>\n<|im_start|>assistant\n"


@pytest.fixture(scope="module")
def tok():
    return Tokenizer(MODEL_DIR / "tokenizer.json")


@pytest.fixture(scope="module")
def model():
    return Qwen2Model(MODEL_DIR)


def test_every_step_matches_uncached(tok, model):
    """At each of 48 decode steps, cached logits == full recompute of the whole sequence."""
    ids = tok.encode(CHAT)
    cache = KVCache(model.cfg, len(ids) + 48)
    logits = model.forward(ids, last_only=True, cache=cache)
    seq = list(ids)
    worst = 0.0
    for step in range(48):
        full = model.forward(seq, last_only=True)  # no cache: recompute everything
        diff = float(np.abs(logits - full).max())
        worst = max(worst, diff)
        assert diff < TOL, f"step {step}: max |Δlogit| {diff:.2e}"
        nxt = int(np.argmax(full))
        assert int(np.argmax(logits)) == nxt, f"step {step}: different token"
        seq.append(nxt)
        logits = model.forward([nxt], last_only=True, cache=cache)
    print(f"worst |Δlogit| over 48 steps: {worst:.2e}")


@pytest.mark.parametrize("prompt", [CHAT, STORY])
def test_long_greedy_generation_identical(prompt, tok, model):
    """200 greedy tokens: any drift in cached attention would eventually flip a token."""
    ids = tok.encode(prompt)
    cached = list(generate_greedy_cached(model, ids, 200, STOP))
    naive = list(generate_greedy(model, ids, 200, STOP))
    assert cached == naive, f"\ncached: {tok.decode(cached)!r}\nnaive:  {tok.decode(naive)!r}"


@pytest.mark.parametrize("chunk", [1, 3, 7])
def test_chunked_prefill_matches(chunk, tok, model):
    """Feed the prompt in chunks. Chunks with T > 1 AND start > 0 are where the absolute-
    position mask (`j > start + i`) and RoPE offsets have to be right: a plain decode step
    has T = 1 (no masking needed) and a plain prefill has start = 0 (no offset)."""
    ids = tok.encode(STORY)
    want = model.forward(ids)  # all positions, no cache

    cache = KVCache(model.cfg, len(ids))
    rows = [model.forward(ids[i : i + chunk], cache=cache) for i in range(0, len(ids), chunk)]
    got = np.concatenate(rows)
    assert cache.length == len(ids)
    np.testing.assert_allclose(got, want, rtol=0, atol=TOL)


def test_cache_contents_match_fresh_computation(tok, model):
    """Keys stored step by step equal keys computed in one pass (stored post-RoPE, right slots)."""
    ids = tok.encode(CHAT)
    a = KVCache(model.cfg, len(ids))
    model.forward(ids, cache=a)
    b = KVCache(model.cfg, len(ids))
    for t in ids:
        model.forward([t], cache=b)
    np.testing.assert_allclose(b.k, a.k, rtol=0, atol=TOL)
    np.testing.assert_allclose(b.v, a.v, rtol=0, atol=TOL)


def test_overflow_raises(model):
    cache = KVCache(model.cfg, 4)
    model.forward([1, 2, 3], cache=cache)
    with pytest.raises(ValueError, match="KV cache full"):
        model.forward([4, 5], cache=cache)


def test_cache_size(model):
    # 2 (K,V) * 24 layers * 2 kv heads * 64 dims * 4 bytes = 24 KiB per token
    assert KVCache(model.cfg, 1000).nbytes == 1000 * 24 * 1024


# --- the tests must be able to fail ------------------------------------------------
# Plant each classic cache bug into a copy of engine/model.py and check the chunked-
# prefill comparison catches it by a wide margin. A test that can't fail proves nothing.

PLANTED_BUGS = {
    "mask_ignores_start": ("(start + np.arange(T))[:, None]", "(np.arange(T))[:, None]"),
    "mask_hides_diagonal": ("np.arange(S)[None, :] > (start", "np.arange(S)[None, :] >= (start"),
    "rope_restarts_at_0": ("np.arange(start, start + T)", "np.arange(T)"),
    "keys_cached_before_rope": ("        k = apply_rope(k, cos, sin)\n", ""),
}


@pytest.mark.parametrize("bug", list(PLANTED_BUGS))
def test_planted_bug_is_caught(bug, tok, model, monkeypatch):
    import types

    import engine.model as em

    old, new = PLANTED_BUGS[bug]
    src = Path(em.__file__).read_text()
    assert src.count(old) == 1, "bug pattern no longer matches engine/model.py; update it"
    # A real (temporary) module, not a bare dict: @dataclass looks its module up in
    # sys.modules to resolve unqualified annotations such as `Weight`.
    mod = types.ModuleType(f"buggy_{bug}")
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    exec(compile(src.replace(old, new), em.__file__, "exec"), mod.__dict__)
    g = mod.__dict__
    buggy = g["Qwen2Model"].__new__(g["Qwen2Model"])
    buggy.__dict__.update(model.__dict__)  # same weights, buggy code

    ids = tok.encode(STORY)
    want = model.forward(ids)
    cache = g["KVCache"](model.cfg, len(ids))
    with np.errstate(invalid="ignore"):  # the diagonal bug produces NaN on purpose
        got = np.concatenate([buggy.forward(ids[i : i + 3], cache=cache) for i in range(0, len(ids), 3)])
        diff = np.abs(got - want).max()
    assert np.isnan(diff) or diff > 100 * TOL, f"{bug}: only {diff:.2e} off, would slip under the tolerance"
