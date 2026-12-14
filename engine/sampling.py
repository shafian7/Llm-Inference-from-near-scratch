"""Phase 5: turning logits into a token, by sampling instead of argmax.

The model gives one logit per vocabulary entry (151,936 of them). Greedy decoding takes
the argmax. Sampling turns the logits into a probability distribution, reshapes it, and
draws from it. The reshaping steps run in this order, the same order the reference
(transformers' logits processors) uses, because the order changes the result:

  1. repetition penalty  every token id already in the sequence (prompt included) gets
                         its logit pushed down: positive logits are divided by the
                         penalty, negative ones multiplied, so both move toward "less likely".
  2. temperature         logits / T. T < 1 sharpens the distribution, T > 1 flattens it.
                         T -> 0 approaches argmax; we treat T == 0 as exactly greedy.
  3. top-k               keep only the k highest logits (plus anything tied with the k-th).
  4. top-p (nucleus)     of what is left, renormalised, keep the smallest set of top tokens
                         whose probability adds up to at least p. The token that crosses p
                         is kept; so is the top token, always.

Then one uniform number u in [0, 1) picks a token by inverse CDF: walk the cumulative
probabilities until they pass u. The uniform comes from a seeded NumPy Generator (PCG64),
so the same seed, prompt and model give the same text every time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0       # 0 = greedy
    top_k: int = 0                 # 0 = off
    top_p: float = 1.0             # 1.0 = off
    repetition_penalty: float = 1.0  # 1.0 = off
    seed: int | None = None        # None = fresh OS entropy, not reproducible

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.repetition_penalty <= 0:
            raise ValueError(f"repetition_penalty must be > 0, got {self.repetition_penalty}")

    @classmethod
    def from_generation_config(cls, path: Path, **overrides) -> "SamplingParams":
        """The model authors' recommended settings, from generation_config.json."""
        g = json.loads(Path(path).read_text())
        p = cls(
            temperature=g.get("temperature", 1.0) if g.get("do_sample", False) else 0.0,
            top_k=g.get("top_k") or 0,
            top_p=g.get("top_p", 1.0),
            repetition_penalty=g.get("repetition_penalty", 1.0),
        )
        return replace(p, **overrides)


GREEDY = SamplingParams(temperature=0.0)

# Top-p looks for its cut among this many top tokens before falling back to a full sort.
NUCLEUS_HEAD = 1024


def apply_repetition_penalty(logits: np.ndarray, seen_ids, penalty: float) -> np.ndarray:
    """Return a copy with every already-seen token made less likely.

    Dividing a negative logit would make it *larger* (closer to 0), i.e. more likely,
    hence the sign split. Each id is penalised once, however often it appeared.
    """
    if penalty == 1.0 or len(seen_ids) == 0:
        return logits
    out = logits.copy()
    ids = np.unique(np.asarray(seen_ids, dtype=np.int64))
    ids = ids[ids < out.shape[-1]]
    s = out[ids]
    out[ids] = np.where(s < 0, s * penalty, s / penalty)
    return out


def top_k_candidates(logits: np.ndarray, k: int) -> np.ndarray:
    """Ids of the k largest logits, plus any tied with the k-th. All ids if k is off.

    np.partition finds the k-th largest in O(V) without sorting all 151,936 entries.
    """
    V = logits.shape[-1]
    if k == 0 or k >= V:
        return np.arange(V)
    kth = np.partition(logits, V - k)[V - k]
    return np.flatnonzero(logits >= kth)


def top_p_keep(probs_desc: np.ndarray, p: float) -> int:
    """How many of the (descending) probabilities top-p keeps.

    A token is kept if the mass strictly above it is < p. So the token whose own
    probability carries the running total past p is kept, and the top token always is.
    Tokens tied with the last kept one are kept too: equal probabilities get equal
    treatment, as in top-k. (The reference splits such a tie by whatever order its sort
    happened to leave them in.)
    """
    if p >= 1.0:
        return len(probs_desc)
    mass_above = np.cumsum(probs_desc) - probs_desc
    n = max(1, int(np.count_nonzero(mass_above < p)))
    while n < len(probs_desc) and probs_desc[n] == probs_desc[n - 1]:
        n += 1
    return n


def candidates(logits: np.ndarray, params: SamplingParams, seen_ids=()) -> tuple[np.ndarray, np.ndarray]:
    """The token ids sampling can pick and their probabilities (sum to 1), most likely first.

    This is the whole distribution-shaping pipeline. Everything outside the returned ids
    has probability exactly 0.
    """
    x = apply_repetition_penalty(np.asarray(logits, dtype=np.float32), seen_ids, params.repetition_penalty)
    if params.temperature == 0.0:
        return np.array([int(np.argmax(x))]), np.array([1.0])
    x = x / np.float32(params.temperature)  # float32 / float32 scalar: stays float32 (phase 3 lesson)

    ids = top_k_candidates(x, params.top_k)
    ids = ids[np.isfinite(x[ids])]  # a token already at -inf (masked upstream) can't be picked
    # Softmax over the survivors only, in float64: these are a few dozen to 150K numbers,
    # and the cumulative sum for top-p wants the extra precision near p.
    z = x[ids].astype(np.float64)
    w = np.exp(z - z.max())
    total = w.sum()

    if params.top_p < 1.0 and len(ids) > NUCLEUS_HEAD:
        # Top-p needs the survivors in descending order, and sorting all 151,936 costs
        # ~12 ms, 40% of a decode step. The nucleus is nearly always a few dozen tokens,
        # so sort only the top NUCLEUS_HEAD (found in O(V) by partitioning). The answer is
        # exact if the cut lands strictly inside that head: everything kept then has a
        # higher probability than anything outside it.
        head = np.argpartition(-z, NUCLEUS_HEAD)[:NUCLEUS_HEAD]
        head = head[np.argsort(-z[head], kind="stable")]
        probs = w[head] / total
        n = top_p_keep(probs, params.top_p)
        if n < NUCLEUS_HEAD:
            return ids[head[:n]], probs[:n] / probs[:n].sum()
        # Rare: a very flat distribution. Fall through to the full sort.

    order = np.argsort(-z, kind="stable")  # descending; stable, so ties keep id order
    ids, probs = ids[order], w[order] / total
    n = top_p_keep(probs, params.top_p)
    ids, probs = ids[:n], probs[:n]
    return ids, probs / probs.sum()


def draw(ids: np.ndarray, probs: np.ndarray, u: float) -> int:
    """Inverse-CDF draw: the first token whose cumulative probability exceeds u."""
    cdf = np.cumsum(probs)
    i = int(np.searchsorted(cdf, u * cdf[-1], side="right"))
    return int(ids[min(i, len(ids) - 1)])  # min() guards u*cdf[-1] rounding up onto cdf[-1]


class Sampler:
    """Holds the RNG, so a sequence of draws is reproducible from the seed."""

    def __init__(self, params: SamplingParams):
        self.params = params
        self.rng = np.random.default_rng(params.seed)
        self.n_candidates: list[int] = []  # per step: how many tokens were in play

    def __call__(self, logits: np.ndarray, seen_ids=()) -> int:
        ids, probs = candidates(logits, self.params, seen_ids)
        self.n_candidates.append(len(ids))
        if len(ids) == 1:
            return int(ids[0])  # greedy, top_k=1, or a near-certain token: no RNG draw
        return draw(ids, probs, float(self.rng.random()))
