"""Phase 3: the NumPy float32 forward pass must match Hugging Face transformers.

The referee runs in FLOAT64, as ground truth. Why not compare float32 to float32?
Because the reference's own float32 error is almost the whole budget: on the 100-token
prompt, transformers-f32 is 9.5e-4 from the f64 truth, while ours is 2.5e-4. Comparing
two f32 implementations measures the SUM of two rounding errors. Comparing to f64
measures ours. (Qwen's large Q/K biases give layer-0 queries up to ~80 and keys up to
~130, so attention scores are big and the softmax amplifies tiny rounding differences.)

transformers is used here and only here. We call the reference model's forward()
directly, never generate(), so both sides run the same plain greedy loop.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.model import Qwen2Model, generate_greedy, rms_norm  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402

MODEL_DIR = ROOT / "models" / "qwen2.5-0.5b-instruct"
pytestmark = pytest.mark.skipif(not (MODEL_DIR / "model.safetensors").exists(), reason="model not downloaded")

LOGIT_TOL = 1e-3
STOP = {151645, 151643}

PROMPTS = {
    "chat": "<|im_start|>user\nExplain how a CPU cache works.<|im_end|>\n<|im_start|>assistant\n",
    "one_token": "Hello",
    # ~150 tokens: exercises RoPE at more positions and a bigger causal mask.
    "long": (
        "<|im_start|>system\nYou are a careful assistant.<|im_end|>\n<|im_start|>user\n"
        "Here is some code:\n\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n"
        "    return a\n\nWhat does fib(10) return, and what is its time complexity? Also translate "
        "'the cache is warm' into French, Japanese (日本語) and Arabic (العربية).<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
}


@pytest.fixture(scope="module")
def tok():
    return Tokenizer(MODEL_DIR / "tokenizer.json")


@pytest.fixture(scope="module")
def mine():
    return Qwen2Model(MODEL_DIR)


@pytest.fixture(scope="module")
def ref():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    m = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.float64, attn_implementation="eager"
    )
    return m.eval()


def ref_forward(ref, ids):
    import torch

    with torch.no_grad():
        out = ref(torch.tensor([ids]), output_hidden_states=True, use_cache=False)
    return out.logits[0].numpy(), [h[0].numpy() for h in out.hidden_states]


@pytest.mark.parametrize("name", list(PROMPTS))
def test_hidden_states_layer_by_layer(name, tok, mine, ref):
    """Not the pass/fail criterion, but where a bug shows up first: the first layer that diverges."""
    ids = tok.encode(PROMPTS[name])
    mine_hs: list[np.ndarray] = []
    mine.forward(ids, hidden_states=mine_hs)
    _, ref_hs = ref_forward(ref, ids)
    assert len(ref_hs) == len(mine_hs) == mine.cfg.num_hidden_layers + 1
    # transformers applies the final norm to the last hidden state it reports.
    mine_hs[-1] = rms_norm(mine_hs[-1], mine.final_norm, mine.cfg.rms_norm_eps)
    for i, (a, b) in enumerate(zip(mine_hs, ref_hs)):
        assert a.dtype == np.float32, f"layer {i} leaked into {a.dtype}"
        # Relative to the stream's magnitude, which jumps from ~3 to ~1700 at layer 3.
        # A real bug (mask, RoPE, GQA mapping) gives rel ~1e-1 or worse; f32 rounding ~1e-5.
        rel = np.abs(a - b).max() / (np.abs(b).max() + 1e-12)
        assert rel < 1e-4, f"layer {i}: relative max diff {rel:.2e}"


@pytest.mark.parametrize("name", list(PROMPTS))
def test_logits_match_within_tolerance(name, tok, mine, ref):
    """The phase 3 criterion: every logit at every position within 1e-3."""
    ids = tok.encode(PROMPTS[name])
    got = mine.forward(ids)
    assert got.dtype == np.float32, f"engine leaked into {got.dtype}"
    want, _ = ref_forward(ref, ids)
    assert got.shape == want.shape == (len(ids), mine.cfg.vocab_size)
    diff = np.abs(got - want)
    assert diff.max() < LOGIT_TOL, f"max |Δlogit| {diff.max():.2e} at position {np.unravel_index(diff.argmax(), diff.shape)[0]}"
    # last_only must give the same last row. Not bit-identical: a [1, 896] @ [896, V] product
    # and a [T, 896] @ [896, V] product go through different BLAS kernels that sum in a
    # different order, so the last float32 digits differ (~1e-6 relative).
    np.testing.assert_allclose(mine.forward(ids, last_only=True), got[-1], rtol=0, atol=1e-4)


@pytest.mark.parametrize("name", ["chat", "long"])
def test_greedy_decode_matches(name, tok, mine, ref):
    """32 greedy steps must pick the same token every time."""
    import torch

    ids = tok.encode(PROMPTS[name])
    got = list(generate_greedy(mine, ids, 32, STOP))

    want, seq = [], list(ids)
    with torch.no_grad():
        for _ in range(32):
            nxt = int(ref(torch.tensor([seq]), use_cache=False).logits[0, -1].argmax())
            want.append(nxt)
            if nxt in STOP:
                break
            seq.append(nxt)
    assert got == want, f"\nmine: {tok.decode(got)!r}\nref:  {tok.decode(want)!r}"
