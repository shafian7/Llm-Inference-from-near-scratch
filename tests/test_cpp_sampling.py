"""C++ port, stage 5: sampling and the generate tool.

The distribution is compared with transformers' logits processors in float64, using the
reference and the settings grid from test_sampling.py. The draw is checked statistically.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from engine.tokenizer import Tokenizer  # noqa: E402
from test_cpp_model import Harness, frame, needs_model  # noqa: E402
from test_cpp_tokenizer import harness as tokenizer_harness, ids_frame  # noqa: E402
from test_sampling import GRID, MODEL_DIR, PROB_TOL, PROMPT, SamplingParams, expected  # noqa: E402

QUESTION = "Give me three ideas for a weekend project."


class Sampler:
    """A running sampling_harness process (cpp/tests/sampling_harness.cpp)."""

    def __init__(self, build: Path):
        self.p = subprocess.Popen([build / "sampling_harness"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE)

    def send(self, command: str, data) -> None:
        self.p.stdin.write(frame(command.encode()) + frame(data.tobytes()))
        self.p.stdin.flush()

    def read(self, dtype) -> np.ndarray:
        head = self.p.stdout.read(4)
        assert len(head) == 4, self.p.stderr.read().decode()
        return np.frombuffer(self.p.stdout.read(int.from_bytes(head, "little")), dtype)

    def state(self, logits, seen=()) -> None:
        self.send("logits", np.asarray(logits, "<f4"))
        self.send("seen", np.asarray(list(seen), "<i4"))

    def candidates(self, *params) -> tuple[np.ndarray, np.ndarray]:
        self.send("candidates", np.array(params, "<f8"))
        return self.read("<i4"), self.read("<f8")

    def draws(self, params, seed: int, n: int) -> np.ndarray:
        self.send("draws", np.array([*params, seed, n], "<f8"))
        return self.read("<i4")

    def draw(self, u: float, probs) -> int:
        self.send("draw", np.array([u, *probs], "<f8"))
        return int(self.read("<i4")[0])


@pytest.fixture(scope="module")
def cpp(sanitized):
    s = Sampler(sanitized)
    yield s
    s.p.stdin.close()
    assert s.p.wait(timeout=30) == 0


@pytest.fixture(scope="module")
def real(release):
    """Next-token logits at every position of a real prompt."""
    ids = Tokenizer(MODEL_DIR / "tokenizer.json").encode(PROMPT)
    h = Harness(release)
    logits = h("logits", ids).reshape(len(ids), -1)
    assert h.close() == 0
    return logits, ids


def check(cpp, logits, seen, params) -> float:
    ids, probs = cpp.candidates(*params)
    want = expected(logits, seen, SamplingParams(*params))
    got = np.zeros_like(want)
    got[ids] = probs
    assert len(set(ids.tolist())) == len(ids)
    assert set(ids.tolist()) == set(np.flatnonzero(want > 0).tolist()), params
    return float(np.abs(got - want).max())


@needs_model
@pytest.mark.parametrize("temperature", sorted({g[0] for g in GRID}))
def test_distribution_on_real_logits(temperature, release, real):
    logits, ids = real
    cpp = Sampler(release)  # 720 cases of 151,936 logits: too slow under the sanitizers
    worst, n = 0.0, 0
    for t in range(0, len(ids), 3):
        cpp.state(logits[t], ids[: t + 1])
        for params in GRID:
            if params[0] == temperature:
                worst = max(worst, check(cpp, logits[t], ids[: t + 1], params))
                n += 1
    print(f"T={temperature}: {n} cases, worst |dp| {worst:.1e}")
    assert worst < PROB_TOL


def test_distribution_on_awkward_logits(cpp):
    """Nearly flat, sharply peaked, full of exact ties, and with tokens already at -inf."""
    rng = np.random.default_rng(7)
    for v in (5, 50, 1000):
        masked = rng.normal(0, 2, v)
        masked[rng.choice(v, v // 3, replace=False)] = -np.inf
        for x in (rng.normal(0, 0.1, v), rng.normal(0, 5, v), np.round(rng.normal(0, 2, v)), masked):
            x = x.astype(np.float32)
            seen = rng.choice(v, 3).tolist()
            cpp.state(x, seen)
            for params in GRID:
                assert check(cpp, x, seen, params) < PROB_TOL, (v, params)


def test_repetition_penalty_pushes_both_signs_down(cpp):
    cpp.state([2.0, -2.0, 1.0], [0, 1, 1, 1])
    ids, p = cpp.candidates(1.0, 0, 1.0, 2.0)
    want = np.exp([1.0, -4.0, 1.0])  # once per id, however often it was seen
    np.testing.assert_allclose(p[np.argsort(ids)], want / want.sum(), rtol=1e-6)


def test_top_p_keeps_the_crossing_token(cpp):
    cpp.state(np.log([0.05, 0.5, 0.15, 0.3]))
    for p, want in ((0.4, [1]), (0.6, [1, 3]), (0.9, [1, 3, 2]), (0.99, [1, 3, 2, 0])):
        assert cpp.candidates(1.0, 0, p, 1.0)[0].tolist() == want


def test_draw_is_inverse_cdf(cpp):
    for u, want in ((0, 0), (0.4999, 0), (0.5, 1), (0.7499, 1), (0.75, 2), (1 - 2**-53, 2)):
        assert cpp.draw(u, [0.5, 0.25, 0.25]) == want, u
    assert cpp.draw(1 - 2**-53, [0.1] * 10) == 9  # these add up to slightly less than 1


def test_draw_frequencies_fit_distribution(cpp):
    """200,000 draws under a chi-square goodness-of-fit test. The seed is fixed."""
    torch = pytest.importorskip("torch")
    cpp.state(np.random.default_rng(3).normal(0, 1.5, 50))
    params = (1.0, 0, 1.0, 1.0)
    ids, probs = cpp.candidates(*params)
    n = 200_000
    want = np.zeros(50)
    want[ids] = probs * n
    counts = np.bincount(cpp.draws(params, 1234, n), minlength=50)
    assert want.min() > 5  # the usual condition for the test to be valid

    def p_value(observed):
        chi2 = ((observed - want) ** 2 / want).sum()
        return float(torch.special.gammaincc(torch.tensor(49 / 2.0), torch.tensor(chi2 / 2)))

    print(f"p = {p_value(counts):.3f}")
    assert p_value(counts) > 1e-3
    assert p_value(np.roll(counts, 1)) < 1e-3  # a sampler that is off by one token would fail


def test_seeds(cpp):
    cpp.state(np.zeros(1000))
    params = (1.0, 0, 1.0, 1.0)
    a, b, c = (cpp.draws(params, seed, 50).tolist() for seed in (1, 1, 2))
    assert a == b != c
    # The C++ standard fixes the 10,000th output of mt19937_64 from its default seed, 5489.
    u = (9981545732273789042 >> 11) * 2.0**-53
    assert cpp.draws(params, 5489, 10_000)[-1] == int(u * 1000)


@pytest.mark.parametrize("params", [(-0.1, 0, 1, 1), (np.nan, 0, 1, 1), (1, -1, 1, 1), (1, 0, 0, 1), (1, 0, 1.5, 1), (1, 0, 1, 0)])
def test_invalid_settings_rejected(release, params):
    s = Sampler(release)
    s.send("candidates", np.array(params, "<f8"))
    assert s.p.wait(timeout=30) == 1 and b"must be" in s.p.stderr.read()


@needs_model
def test_streamed_text_is_the_decoded_text(sanitized):
    """Pieces must join up to decode()'s result, and come out as soon as they are complete."""
    tok = Tokenizer(MODEL_DIR / "tokenizer.json")
    texts = ["Hi 🤖👩‍💻 日本語 é!", "نص عربي 👍🏿", "plain"]
    rng = np.random.default_rng(0)
    seqs = [tok.encode(t) for t in texts] + [rng.integers(0, 256, 8).tolist() for _ in range(3000)]
    frames = [ids_frame(s) for s in seqs]
    streamed = tokenizer_harness(sanitized, "stream", frames)
    whole = tokenizer_harness(sanitized, "decode", frames)
    for ids, s, w in zip(seqs, streamed, whole):
        if b"\x01" in w:
            continue  # the harness uses this byte as its separator
        pieces = s.decode().split("\x01")
        assert "".join(pieces) == w.decode(), ids
        assert len(pieces) == len(ids) + 1
    for text, s in zip(texts, streamed):
        assert "\ufffd" not in s.decode() and s.endswith(b"\x01"), text  # nothing left for finish()
        for i, piece in enumerate(s.decode().split("\x01")[:-1]):
            shown = "".join(s.decode().split("\x01")[: i + 1])
            assert shown == tok.decode(tok.encode(text)[: i + 1]).rstrip("\ufffd")


def generate(release, *args) -> str:
    r = subprocess.run([release / "generate", MODEL_DIR, *args], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout


@needs_model
def test_generate_uses_the_reference_chat_template(release):
    """End to end: the tool's greedy answer is the model's answer to the official template."""
    transformers = pytest.importorskip("transformers")
    ref = transformers.AutoTokenizer.from_pretrained(MODEL_DIR)
    text = ref.apply_chat_template([{"role": "user", "content": QUESTION}], tokenize=False, add_generation_prompt=True)
    tok = Tokenizer(MODEL_DIR / "tokenizer.json")
    h = Harness(release)
    ids = h("greedy 40", tok.encode(text), "<i4").tolist()
    assert h.close() == 0
    assert generate(release, QUESTION, "--greedy", "--max-new-tokens", "40") == tok.decode(ids) + "\n"


@needs_model
def test_generate_is_reproducible(release):
    def run(*extra):
        return generate(release, QUESTION, "--max-new-tokens", "40", *extra)

    greedy = run("--greedy")
    assert run("--top-k", "1", "--repetition-penalty", "1") == greedy
    assert run("--seed", "7") == run("--seed", "7", "--threads", "2")
    assert len({run("--seed", str(s), "--temperature", "1") for s in range(3)}) > 1


@needs_model
@pytest.mark.parametrize("args,message", [
    (["--top-p", "2"], "top-p must be"), (["--seed", "3x"], "not a valid number"), (["--temperature", "nan"], "temperature must"),
    (["--nope", "1"], "unknown option"), (["--seed"], "missing value"), (["--max-new-tokens", "0"], "at least 1")])
def test_generate_rejects_bad_options(release, args, message):
    r = subprocess.run([release / "generate", MODEL_DIR, "hi", *args], capture_output=True, text=True, timeout=30)
    assert r.returncode == 1 and message in r.stderr and r.stdout == ""
