"""Phase 5: sampling must shape the distribution exactly as the reference does, and
draw from it correctly and reproducibly.

Two separate claims, two kinds of test:

1. The distribution. For given logits and settings, the set of tokens that can be picked
   and their probabilities must match transformers' logits processors (repetition
   penalty -> temperature -> top-k -> top-p). Deterministic, so compared exactly: same
   token set, probabilities within PROB_TOL.
   The reference runs in float64, as in phase 3: its float32 softmax over all 151,936
   tokens sums to ~1.0002 (errors up to 1.9e-4 per token), while ours is within 1e-14
   of float64 truth. Comparing against float32 would measure the reference's error.

2. The draw. Bits can't match the reference (torch.multinomial vs our inverse CDF over a
   NumPy PCG64 stream), so this is checked statistically: 200,000 draws must fit the
   target distribution under a chi-square test. Seeds must reproduce exactly.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers.generation.logits_process import (
    LogitsProcessorList, RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper,
    TopKLogitsWarper, TopPLogitsWarper)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine.sampling as sm  # noqa: E402
from engine.model import Qwen2Model, generate_cached, generate_greedy_cached  # noqa: E402
from engine.sampling import GREEDY, Sampler, SamplingParams, candidates, draw  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402

MODEL_DIR = ROOT / "models" / "qwen2.5-0.5b-instruct"
needs_model = pytest.mark.skipif(not (MODEL_DIR / "model.safetensors").exists(), reason="model not downloaded")

# Chosen from measurements: correct code differs from the float64 reference by <= 7.4e-7
# per token over 2,880 real-logit cases (our temperature divide runs in float32). Planted
# bugs (test_planted_bug_is_caught) change the kept token set in 7 to 574 of 1,536 cases,
# with probability errors up to 0.57. 1e-5 sits ~13x above the noise.
PROB_TOL = 1e-5

PROMPT = ("<|im_start|>user\nWrite a short story about a lighthouse keeper, then explain how tides work."
          "<|im_end|>\n<|im_start|>assistant\nOnce upon a time, on a rocky island far from the coast, "
          "there lived an old keeper named")
CHAT = "<|im_start|>user\nGive me three ideas for a weekend project.<|im_end|>\n<|im_start|>assistant\n"

GRID = list(itertools.product(
    [0.3, 0.7, 1.0, 1.5],      # temperature
    [0, 1, 20, 50],            # top_k (0 = off)
    [1.0, 0.95, 0.8, 0.5],     # top_p (1 = off)
    [1.0, 1.1, 1.3],           # repetition_penalty (1 = off)
))


def reference(logits: np.ndarray, seen: list[int], P: SamplingParams, top_p: bool = True) -> np.ndarray:
    """transformers' warpers, in the order generate() builds them, run in float64.
    Returns the warped scores (-inf = removed); top_p=False stops before top-p."""
    procs = LogitsProcessorList()
    if P.repetition_penalty != 1.0:
        procs.append(RepetitionPenaltyLogitsProcessor(P.repetition_penalty))
    if P.temperature != 1.0:
        procs.append(TemperatureLogitsWarper(P.temperature))
    if P.top_k:
        procs.append(TopKLogitsWarper(P.top_k))
    if top_p and P.top_p < 1.0:
        procs.append(TopPLogitsWarper(P.top_p))
    scores = torch.from_numpy(np.asarray(logits, dtype=np.float64).copy())[None]
    return procs(torch.tensor([list(seen)], dtype=torch.long), scores)[0].numpy()


def expected(logits: np.ndarray, seen: list[int], P: SamplingParams) -> np.ndarray:
    """The reference distribution, with one deliberate difference: where top-p cuts
    through a group of exactly tied tokens, all of the group is kept (see top_p_keep).
    With no tie at the cutoff this is exactly the reference."""
    final = reference(logits, seen, P)
    kept = np.isfinite(final)
    if P.top_p < 1.0:
        before = reference(logits, seen, P, top_p=False)
        kept |= before == final[kept].min()  # tie-mates of the last kept token
        final = np.where(kept, before, -np.inf)
    return torch.softmax(torch.from_numpy(final), -1).numpy()


def disagreement(cand_fn, logits, seen, P) -> tuple[bool, float]:
    """(same token set?, max |Δprob| over the vocabulary) for one case."""
    ref = expected(logits, seen, P)
    ids, probs = cand_fn(logits, P, seen)
    mine = np.zeros_like(ref)
    mine[ids] = probs
    return set(np.flatnonzero(ref > 0).tolist()) == set(ids.tolist()), float(np.abs(mine - ref).max())


def grid_disagreement(cand_fn, L, ids, every=3) -> tuple[int, float, int]:
    """(cases with a different token set, worst |Δprob|, cases) over GRID x positions."""
    bad, worst, n = 0, 0.0, 0
    for T, k, p, r in GRID:
        P = SamplingParams(temperature=T, top_k=k, top_p=p, repetition_penalty=r)
        for t in range(0, L.shape[0], every):
            same, d = disagreement(cand_fn, L[t], ids[: t + 1], P)
            bad += not same
            worst = max(worst, d)
            n += 1
    return bad, worst, n


@pytest.fixture(scope="module")
def tok():
    return Tokenizer(MODEL_DIR / "tokenizer.json")


@pytest.fixture(scope="module")
def model():
    return Qwen2Model(MODEL_DIR)


@pytest.fixture(scope="module")
def real(tok, model):
    """Real next-token logits at every position of PROMPT: [T, 151936]. Real logits have
    the shapes that matter: a few dominant tokens, a long tail, the special tokens."""
    ids = tok.encode(PROMPT)
    return model.forward(ids), ids


# ---------------------------------------------------------------- 1. the distribution

@needs_model
def test_matches_reference_on_real_logits(real):
    """2,880 cases: 15 positions x 192 settings. Same token set, same probabilities."""
    L, ids = real
    bad, worst, n = grid_disagreement(candidates, L, ids)
    print(f"\n{n} cases: {bad} token-set mismatches, worst |Δp| {worst:.1e}")
    assert bad == 0
    assert worst < PROB_TOL


@pytest.mark.parametrize("head", [1024, 8], ids=["full_sort", "nucleus_head_8"])
def test_matches_reference_on_synthetic_logits(monkeypatch, head):
    """Shapes real logits rarely produce: flat distributions (top-p keeps many tokens),
    exact ties (top-k must keep everything tied with the k-th), -inf entries, tiny vocabs.
    With head=8, top-p's partial-sort shortcut runs on these too, and falls back to the
    full sort whenever the nucleus has 8 or more tokens."""
    monkeypatch.setattr(sm, "NUCLEUS_HEAD", head)
    rng = np.random.default_rng(7)
    cases = []
    for V in (5, 50, 1000):
        cases.append(rng.normal(0, 0.1, V))              # nearly flat
        cases.append(rng.normal(0, 5, V))                # peaked
        cases.append(np.round(rng.normal(0, 2, V)))      # many exact ties
        x = rng.normal(0, 2, V)
        x[rng.choice(V, V // 3, replace=False)] = -np.inf  # already-masked tokens
        cases.append(x)
    for x in cases:
        x = x.astype(np.float32)
        seen = rng.choice(len(x), 3).tolist()
        for T, k, p, r in GRID:
            P = SamplingParams(temperature=T, top_k=k, top_p=p, repetition_penalty=r)
            same, d = disagreement(candidates, x, seen, P)
            assert same, (len(x), P)
            assert d < PROB_TOL, (len(x), P, d)


def test_top_k_keeps_ties():
    x = np.array([3.0, 2.0, 2.0, 2.0, 1.0], dtype=np.float32)
    ids, _ = candidates(x, SamplingParams(top_k=2))
    assert sorted(ids.tolist()) == [0, 1, 2, 3]  # all tokens tied with the 2nd are kept


def test_top_p_keeps_whole_tie_at_cutoff():
    x = np.log(np.array([0.4, 0.2, 0.2, 0.2])).astype(np.float32)
    ids, probs = candidates(x, SamplingParams(top_p=0.5))
    assert ids.tolist() == [0, 1, 2, 3]  # the 0.2 that crosses 0.5 has two tie-mates


def test_top_p_keeps_the_crossing_token():
    x = np.log(np.array([0.5, 0.3, 0.15, 0.05])).astype(np.float32)
    keep = lambda p: candidates(x, SamplingParams(top_p=p))[0].tolist()  # noqa: E731
    assert keep(0.4) == [0]           # 0.5 alone already covers 0.4
    assert keep(0.6) == [0, 1]        # 0.5 < 0.6: the 0.3 token crosses it and is kept
    assert keep(0.9) == [0, 1, 2]
    assert keep(0.99) == [0, 1, 2, 3]


def test_repetition_penalty_pushes_both_signs_down():
    x = np.array([2.0, -2.0, 1.0], dtype=np.float32)
    out = sm.apply_repetition_penalty(x, [0, 1, 1, 1], 2.0)
    assert out.tolist() == [1.0, -4.0, 1.0]  # once per id, however often it was seen
    assert x.tolist() == [2.0, -2.0, 1.0]    # input untouched


def test_greedy_settings_give_one_candidate():
    x = np.array([0.1, 3.0, 2.9], dtype=np.float32)
    for P in (GREEDY, SamplingParams(top_k=1), SamplingParams(top_p=1e-6)):
        ids, probs = candidates(x, P)
        assert ids.tolist() == [1] and probs.tolist() == [1.0]


@pytest.mark.parametrize("kw", [dict(temperature=-0.1), dict(top_k=-1), dict(top_p=0.0),
                                dict(top_p=1.5), dict(repetition_penalty=0.0)])
def test_invalid_params_rejected(kw):
    with pytest.raises(ValueError):
        SamplingParams(**kw)


def test_from_generation_config():
    if not (MODEL_DIR / "generation_config.json").exists():
        pytest.skip("model not downloaded")
    P = SamplingParams.from_generation_config(MODEL_DIR / "generation_config.json", seed=3)
    assert (P.temperature, P.top_k, P.top_p, P.repetition_penalty, P.seed) == (0.7, 20, 0.8, 1.1, 3)


# ---------------------------------------------------------------------- 2. the draw

def test_draw_is_inverse_cdf():
    ids, probs = np.array([10, 20, 30]), np.array([0.5, 0.3, 0.2])
    # cdf = [0.5, 0.8, 1.0]; u lands in [0, 0.5) -> 10, [0.5, 0.8) -> 20, [0.8, 1) -> 30
    for u, want in [(0.0, 10), (0.4999, 10), (0.5, 20), (0.7999, 20), (0.8, 30), (0.999999, 30)]:
        assert draw(ids, probs, u) == want, u


@needs_model
def test_draw_frequencies_fit_distribution(real):
    """200,000 draws from a real next-token distribution (T=1, top_k=50) under a
    chi-square goodness-of-fit test. Fixed seed, so the test itself is deterministic."""
    L, ids = real
    cid, probs = candidates(L[-1], SamplingParams(top_k=50))
    rng = np.random.default_rng(1234)
    N = 200_000
    pos = {t: i for i, t in enumerate(cid.tolist())}
    counts = np.zeros(len(cid))
    for _ in range(N):
        counts[pos[draw(cid, probs, float(rng.random()))]] += 1
    expected = probs * N
    # Pool categories with < 5 expected draws, the usual chi-square validity rule.
    small = expected < 5
    obs = np.append(counts[~small], counts[small].sum())
    exp = np.append(expected[~small], expected[small].sum())
    if exp[-1] == 0:
        obs, exp = obs[:-1], exp[:-1]
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    df = len(obs) - 1
    p_value = float(torch.special.gammaincc(torch.tensor(df / 2, dtype=torch.float64),
                                            torch.tensor(chi2 / 2, dtype=torch.float64)))
    print(f"\nchi2 {chi2:.1f} on {df} df, p = {p_value:.3f}; top token {probs[0]:.4f} expected, "
          f"{counts[0] / N:.4f} observed")
    assert p_value > 1e-3
    assert abs(counts[0] / N - probs[0]) < 5 * np.sqrt(probs[0] * (1 - probs[0]) / N)


def test_draw_frequencies_catch_a_biased_sampler():
    """Guard for the test above: an off-by-one draw (picking the *next* token) must fail."""
    ids, probs = np.arange(4), np.array([0.4, 0.3, 0.2, 0.1])
    rng = np.random.default_rng(0)
    N = 20_000
    good = np.bincount([draw(ids, probs, rng.random()) for _ in range(N)], minlength=4) / N
    bad = np.bincount([min(draw(ids, probs, rng.random()) + 1, 3) for _ in range(N)], minlength=4) / N
    se = np.sqrt(probs * (1 - probs) / N)
    assert (np.abs(good - probs) < 5 * se).all()
    assert not (np.abs(bad - probs) < 5 * se).all()


@needs_model
def test_same_seed_same_text(tok, model):
    ids = tok.encode(CHAT)
    P = SamplingParams.from_generation_config(MODEL_DIR / "generation_config.json", seed=42)
    a = list(generate_cached(model, ids, 40, pick=Sampler(P)))
    b = list(generate_cached(model, ids, 40, pick=Sampler(P)))
    assert a == b


@needs_model
def test_different_seeds_differ(tok, model):
    ids = tok.encode(CHAT)
    outs = {tuple(generate_cached(model, ids, 24, pick=Sampler(SamplingParams(temperature=1.0, seed=s))))
            for s in range(4)}
    assert len(outs) > 1


@needs_model
@pytest.mark.parametrize("P", [GREEDY, SamplingParams(top_k=1, seed=5), SamplingParams(temperature=0.0, seed=9)],
                         ids=["temperature0", "top_k1", "temperature0_seeded"])
def test_greedy_limits_match_phase4(tok, model, P):
    """Settings that leave one candidate must reproduce phase 4's greedy output exactly."""
    ids = tok.encode(CHAT)
    want = list(generate_greedy_cached(model, ids, 32))
    assert list(generate_cached(model, ids, 32, pick=Sampler(P))) == want


# ------------------------------------------------- 3. would these tests catch a bug?

def _drops_crossing_token(probs_desc, p):
    if p >= 1.0:
        return len(probs_desc)
    return max(1, int(np.count_nonzero(np.cumsum(probs_desc) < p)))


def _penalty_ignores_sign(logits, seen_ids, penalty):
    if penalty == 1.0 or len(seen_ids) == 0:
        return logits
    out = logits.copy()
    ids = np.unique(np.asarray(seen_ids))
    out[ids] = out[ids] / penalty  # negative logits move UP: repeated tokens get likelier
    return out


def _top_p_on_unfiltered_probs(logits, P, seen_ids=()):
    """Top-p measured on the full-vocab distribution instead of the top-k survivors."""
    x = sm.apply_repetition_penalty(np.asarray(logits, np.float32), seen_ids, P.repetition_penalty)
    if P.temperature == 0.0:
        return np.array([int(np.argmax(x))]), np.array([1.0])
    x = (x / np.float32(P.temperature)).astype(np.float64)
    order = np.argsort(-x, kind="stable")
    full = np.exp(x[order] - x[order[0]])
    full /= full.sum()
    n = sm.top_p_keep(full, P.top_p)
    keep = set(order[:n].tolist()) & set(sm.top_k_candidates(x, P.top_k).tolist())
    ids = np.array([i for i in order if i in keep])
    z = np.exp(x[ids] - x[ids[0]])
    return ids, z / z.sum()


def _temperature_after_top_p(logits, P, seen_ids=()):
    """Filters picked at T=1, temperature applied only to the survivors."""
    ids, _ = candidates(logits, SamplingParams(top_k=P.top_k, top_p=P.top_p,
                                                  repetition_penalty=P.repetition_penalty), seen_ids)
    if P.temperature == 0.0:
        return ids[:1], np.array([1.0])
    x = sm.apply_repetition_penalty(np.asarray(logits, np.float32), seen_ids, P.repetition_penalty)
    z = x[ids].astype(np.float64) / P.temperature
    z = np.exp(z - z.max())
    return ids, z / z.sum()


PLANTED_BUGS = {
    "top_p_drops_crossing_token": ("top_p_keep", _drops_crossing_token),
    "penalty_ignores_sign": ("apply_repetition_penalty", _penalty_ignores_sign),
    "top_p_on_unfiltered_probs": ("candidates", _top_p_on_unfiltered_probs),
    "temperature_after_top_p": ("candidates", _temperature_after_top_p),
}


@needs_model
@pytest.mark.parametrize("bug", PLANTED_BUGS)
def test_planted_bug_is_caught(real, monkeypatch, bug):
    name, fn = PLANTED_BUGS[bug]
    monkeypatch.setattr(sm, name, fn)
    L, ids = real
    bad, worst, n = grid_disagreement(sm.candidates, L, ids, every=6)
    print(f"\n{bug}: {bad}/{n} token-set mismatches, worst |Δp| {worst:.2f}")
    assert bad > 0 or worst > 100 * PROB_TOL
