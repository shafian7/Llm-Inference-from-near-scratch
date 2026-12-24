"""C++ port, stages 3 and 4: the float32 forward pass and KV cache must match Hugging
Face transformers, with any number of threads.

As in test_model.py, the referee runs in float64, so the difference measured is our
rounding error alone and not the sum of two.
"""

from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from conftest import BREW_CLANG, build  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402
from test_model import LOGIT_TOL, MODEL_DIR, PROMPTS, STOP, ref_forward  # noqa: E402

needs_model = pytest.mark.skipif(not (MODEL_DIR / "model.safetensors").exists(), reason="model not downloaded")


def frame(data: bytes) -> bytes:
    return struct.pack("<I", len(data)) + data


class Harness:
    """A running model_harness process (cpp/tests/model_harness.cpp)."""

    def __init__(self, build: Path, threads: int = 0):
        self.p = subprocess.Popen([build / "model_harness", MODEL_DIR, str(threads)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def __call__(self, command: str, ids: list[int], dtype="<f4") -> np.ndarray:
        self.p.stdin.write(frame(command.encode()) + frame(np.asarray(ids, "<i4").tobytes()))
        self.p.stdin.flush()
        head = self.p.stdout.read(4)
        assert len(head) == 4, "the harness exited early"
        return np.frombuffer(self.p.stdout.read(struct.unpack("<I", head)[0]), dtype)

    def close(self) -> int:
        self.p.stdin.close()
        return self.p.wait(timeout=30)


@pytest.fixture(scope="module")
def cpp(release):
    h = Harness(release)
    yield h
    assert h.close() == 0


@pytest.fixture(scope="module")
def prompts():
    tok = Tokenizer(MODEL_DIR / "tokenizer.json")
    return {name: tok.encode(text) for name, text in PROMPTS.items()}


@pytest.fixture(scope="module")
def ref():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    return transformers.AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.float64, attn_implementation="eager").eval()


@pytest.fixture(scope="module")
def truth(ref, prompts):
    return {name: ref_forward(ref, ids) for name, ids in prompts.items()}


def test_matmul_every_shape(sanitized):
    """All the block sizes and leftovers of the kernel: every combination of small t and
    rows, over lengths that do and don't divide by the vector width."""
    rng = np.random.default_rng(0)
    cases, stdin = [], b""
    for t in range(1, 10):
        for rows in range(1, 10):
            for n in (1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 33, 64, 896):
                x = rng.standard_normal((t, n), dtype=np.float32)
                w = rng.standard_normal((rows, n), dtype=np.float32)
                cases.append((x, w))
                stdin += frame(np.array([t, rows, n], "<u4").tobytes()) + frame(x.tobytes()) + frame(w.tobytes())
    r = subprocess.run([sanitized / "kernel_harness"], input=stdin, capture_output=True, timeout=60)
    assert r.returncode == 0, r.stderr.decode()
    pos = 0
    for x, w in cases:
        want = x.astype(np.float64) @ w.T.astype(np.float64)
        got = np.frombuffer(r.stdout, "<f4", want.size, pos + 4).reshape(want.shape)
        pos += 4 + got.nbytes
        # Rounding error is bounded relative to the sum of |products|, not to the result.
        scale = np.abs(x).astype(np.float64) @ np.abs(w).T
        assert (np.abs(got - want) <= 1e-6 * scale).all(), (x.shape, w.shape)
    assert pos == len(r.stdout)


@needs_model
@pytest.mark.parametrize("name", list(PROMPTS))
def test_hidden_states_layer_by_layer(name, cpp, prompts, truth):
    """Shows where a bug starts: the first layer that diverges."""
    ids, (_, want) = prompts[name], truth[name]
    got = cpp("hidden", ids).reshape(len(want), len(ids), -1)
    # transformers applies the final norm to the last state it reports, so skip that one.
    # The logits test covers the last layer.
    for i, (a, b) in enumerate(zip(got[:-1], want[:-1])):
        rel = np.abs(a - b).max() / np.abs(b).max()
        assert rel < 1e-4, f"after layer {i}: relative max diff {rel:.2e}"


@needs_model
@pytest.mark.parametrize("name", list(PROMPTS))
def test_logits_match_at_every_position(name, cpp, prompts, truth):
    ids, (want, _) = prompts[name], truth[name]
    got = cpp("logits", ids).reshape(want.shape)
    diff = np.abs(got - want).max()
    print(f"{name}: max |dlogit| {diff:.2e}")
    assert diff < LOGIT_TOL
    # One row takes a different path through the kernel than many, so the last bits differ.
    np.testing.assert_allclose(cpp("last", ids), got[-1], rtol=0, atol=1e-4)


@needs_model
@pytest.mark.parametrize("chunk", [1, 3, 16])
def test_cached_logits_match_at_every_position(chunk, cpp, prompts, truth):
    """Feeding the KV cache a few tokens at a time must give the same logits as one pass.
    1 is ordinary decoding; more than 1 on a non-empty cache tests the causal offset."""
    ids, (want, _) = prompts["long"], truth["long"]
    diff = np.abs(cpp(f"chunks {chunk}", ids).reshape(want.shape) - want).max()
    print(f"chunks of {chunk}: max |dlogit| {diff:.2e}")
    assert diff < LOGIT_TOL


@needs_model
@pytest.mark.parametrize("name,steps", [("chat", 200), ("long", 32)])
def test_greedy_decode_matches(name, steps, cpp, prompts, ref):
    """The reference must pick the same token at every step.

    One reference pass over prompt + output checks every step: position i sees only tokens
    up to i, so its prediction is what the reference would have picked at that step.
    """
    ids = prompts[name]
    out = cpp(f"greedy {steps}", ids, "<i4").tolist()
    assert len(out) == steps or out[-1] in STOP
    logits, _ = ref_forward(ref, ids + out[:-1])
    assert out == logits[len(ids) - 1 :].argmax(-1).tolist()


@needs_model
def test_thread_count_does_not_change_a_single_bit(release, prompts):
    def outputs(threads):
        h = Harness(release, threads)
        out = h("logits", prompts["long"]).tobytes(), h("chunks 1", prompts["chat"]).tobytes()
        assert h.close() == 0
        return out

    one = outputs(1)
    for threads in (2, 4, 7):
        assert outputs(threads) == one, threads


def test_thread_pool_runs_every_task_once(release):
    r = subprocess.run([release / "pool_test", "5000"], capture_output=True, text=True, timeout=30)
    assert (r.returncode, r.stdout) == (0, "ok\n"), r.stdout + r.stderr


def test_thread_pool_has_no_data_races():
    """Runs cpp/tests/pool_test.cpp under ThreadSanitizer, which needs its own build."""
    if not BREW_CLANG.exists():
        pytest.skip("needs Homebrew's LLVM")
    out = build("build-tsan", "-DLLM_SANITIZE=thread", f"-DCMAKE_CXX_COMPILER={BREW_CLANG}")
    r = subprocess.run([out / "pool_test", "300"], capture_output=True, text=True, timeout=60)
    assert (r.returncode, r.stdout) == (0, "ok\n"), r.stdout + r.stderr


@needs_model
@pytest.mark.parametrize("ids", [[], [-1], [151936]])
def test_rejects_bad_ids(release, ids):
    r = subprocess.run([release / "model_harness", MODEL_DIR], capture_output=True, timeout=60,
                       input=frame(b"last") + frame(np.asarray(ids, "<i4").tobytes()))
    assert r.returncode == 1 and b"error: " in r.stderr


@needs_model
def test_refuses_to_overflow_the_cache(release):
    r = subprocess.run([release / "model_harness", MODEL_DIR], capture_output=True, timeout=60,
                       input=frame(b"overflow") + frame(np.asarray([1, 2, 3], "<i4").tobytes()))
    assert r.returncode == 1 and b"KV cache full: 0 + 3 tokens > 2" in r.stderr
