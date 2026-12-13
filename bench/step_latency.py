"""Time ONE decode step at increasing context lengths, cached vs uncached.

    .venv/bin/python bench/step_latency.py

Uncached: forward over all L tokens to get the next one (what phase 3 did every step).
Cached:   forward over 1 token against a cache already holding L-1 tokens.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.model import KVCache, Qwen2Model  # noqa: E402

LENGTHS = [16, 64, 256, 1024, 2048]


def best_of(fn, n: int) -> float:
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)  # min: least disturbed by other processes


def main() -> None:
    m = Qwen2Model(ROOT / "models" / "qwen2.5-0.5b-instruct")
    rng = np.random.default_rng(0)
    weights_gib = (m.embed.nbytes + sum(a.nbytes for L in m.layers for a in vars(L).values())) / 2**30

    print(f"| context | uncached step (ms) | cached step (ms) | speedup | KV cache (MiB) |")
    print(f"|---|---|---|---|---|")
    for L in LENGTHS:
        ids = rng.integers(0, 151643, L).tolist()
        reps = 3 if L >= 1024 else 5
        t_full = best_of(lambda: m.forward(ids, last_only=True), reps)

        cache = KVCache(m.cfg, L)
        m.forward(ids[:-1], cache=cache)  # prefill L-1 tokens

        def one_step():
            cache.length = L - 1  # rewind so every repetition is the same step
            m.forward(ids[-1:], last_only=True, cache=cache)

        t_cached = best_of(one_step, 10)
        print(f"| {L} | {t_full * 1e3:.1f} | {t_cached * 1e3:.1f} | {t_full / t_cached:.1f}x | "
              f"{cache.nbytes / 2**20:.1f} |")

    print(f"\nweights: {weights_gib:.2f} GiB f32. Every decode step must read all of them once, so")
    print(f"at ~120 GB/s (M4 memory bandwidth) the floor is ~{weights_gib * 2**30 / 120e9 * 1e3:.0f} ms/step "
          f"= ~{120e9 / (weights_gib * 2**30):.0f} tok/s.")


if __name__ == "__main__":
    main()
