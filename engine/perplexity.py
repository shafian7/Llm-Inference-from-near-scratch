"""Perplexity: how surprised the model is by real text, on average.

For each position t the model gives a distribution over the next token. The negative
log-likelihood of the token that actually came next is

    nll_t = -log p(x_{t+1} | x_1..x_t) = logsumexp(logits_t) - logits_t[x_{t+1}]

Perplexity = exp(mean nll). It reads as "the model was as unsure as if it were choosing
uniformly among this many tokens". Lower is better; a quantized model should be close to
the float32 one.

Windows (the llama.cpp convention, so numbers are comparable): the token stream is cut
into non-overlapping windows of n_ctx tokens, each run from scratch, and only the SECOND
half of each window is scored, so every scored token has at least n_ctx/2 tokens of
context. Scoring the first tokens of a window would mostly measure "no context".
"""

from __future__ import annotations

import numpy as np


def log_softmax_rows(logits: np.ndarray) -> np.ndarray:
    """float64 log-probabilities, [T, V]. float64 because the sum over 151,936 terms
    drifts in float32 (phase 5 measured 2e-4)."""
    z = logits.astype(np.float64)
    z -= z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def window_logprobs(model, window: np.ndarray) -> np.ndarray:
    """log p over the vocabulary at the scored positions of one window: [n/2, V].

    Position t predicts token t+1, so the scored predictions are t = n/2 - 1 .. n - 2,
    whose targets are the second half of the window.
    """
    n = len(window)
    logits = model.forward(window)            # [n, V], one pass, causal: no peeking
    return log_softmax_rows(logits[n // 2 - 1 : n - 1])


def targets(window: np.ndarray) -> np.ndarray:
    n = len(window)
    return window[n // 2 :]


def nll(logp: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    return -logp[np.arange(len(tgt)), tgt]


def kl_divergence(logp_ref: np.ndarray, logp: np.ndarray) -> np.ndarray:
    """KL(ref || model) per position, in nats: how much information is lost by using the
    quantized distribution in place of the float32 one. 0 = identical distributions.
    Perplexity only looks at the one true token; KL looks at the whole distribution."""
    return (np.exp(logp_ref) * (logp_ref - logp)).sum(axis=-1)


def windows(ids: np.ndarray, n_ctx: int, max_windows: int | None = None) -> list[np.ndarray]:
    n = len(ids) // n_ctx
    if max_windows is not None:
        n = min(n, max_windows)
    return [ids[i * n_ctx : (i + 1) * n_ctx] for i in range(n)]


def summarize(nlls: np.ndarray) -> dict:
    """Perplexity with an approximate 1-sigma interval from the standard error of the
    mean NLL (tokens aren't independent, so treat it as a rough guide)."""
    m = float(nlls.mean())
    se = float(nlls.std(ddof=1) / np.sqrt(len(nlls)))
    return {"ppl": float(np.exp(m)), "ppl_err": float(np.exp(m) * se), "mean_nll": m, "nll_se": se,
            "tokens": int(len(nlls))}
