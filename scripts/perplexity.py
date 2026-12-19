"""Perplexity of f32, INT8 and INT4 on WikiText-2 (test split), side by side.

    .venv/bin/python scripts/perplexity.py                  # first 40 windows of 512 (~10K scored tokens)
    .venv/bin/python scripts/perplexity.py --windows 0      # the whole test set (~570 windows, slow)

All levels score the SAME windows, so besides each perplexity it reports the paired
difference in mean NLL (much tighter than comparing two perplexities with their own
error bars), the KL divergence from float32, and how often the top-1 token agrees.
Appends a row to bench/perplexity.jsonl.

Data: data/wikitext-2/wikitext-2-raw/wiki.test.raw, from wikitext-2-raw-v1.zip
(https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip, the
file llama.cpp's perplexity tool uses).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import perplexity as P  # noqa: E402
from engine.model import Qwen2Model  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402

MODEL_DIR = ROOT / "models" / "qwen2.5-0.5b-instruct"
DATA = ROOT / "data" / "wikitext-2" / "wikitext-2-raw" / "wiki.test.raw"
OUT = ROOT / "bench" / "perplexity.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quants", default="f32,int8,int4")
    ap.add_argument("--n-ctx", type=int, default=512)
    ap.add_argument("--windows", type=int, default=40, help="0 = all")
    ap.add_argument("--convention", default="ours", choices=["ours", "llama.cpp"],
                    help="llama.cpp scores 255 of each 512-token window (targets 257..511): "
                         "the halfway token itself is not scored. 'ours' scores 256 (targets 256..511).")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    quants = a.quants.split(",")
    assert quants[0] == "f32", "f32 comes first: it is the baseline for KL and agreement"

    tok = Tokenizer(MODEL_DIR / "tokenizer.json")
    t0 = time.perf_counter()
    ids = np.array(tok.encode(DATA.read_text(encoding="utf-8")))
    wins = P.windows(ids, a.n_ctx, a.windows or None)
    print(f"{DATA.name}: {len(ids):,} tokens ({time.perf_counter() - t0:.1f} s to tokenize), "
          f"scoring {len(wins)} windows of {a.n_ctx} -> {len(wins) * a.n_ctx // 2:,} tokens")

    models = {q: Qwen2Model(MODEL_DIR, q) for q in quants}
    nll = {q: [] for q in quants}
    kl = {q: [] for q in quants}
    agree = {q: [] for q in quants}
    secs = {q: 0.0 for q in quants}
    for w_i, win in enumerate(wins):
        tgt = P.targets(win)
        skip = 1 if a.convention == "llama.cpp" else 0
        tgt = tgt[skip:]
        ref = None
        for q, m in models.items():
            t = time.perf_counter()
            lp = P.window_logprobs(m, win)[skip:]
            secs[q] += time.perf_counter() - t
            nll[q].append(P.nll(lp, tgt))
            if ref is None:
                ref = lp
            kl[q].append(P.kl_divergence(ref, lp))
            agree[q].append(lp.argmax(-1) == ref.argmax(-1))
        line = " | ".join(f"{q} {np.exp(np.concatenate(nll[q]).mean()):.3f}" for q in quants)
        print(f"[{w_i + 1}/{len(wins)}] ppl {line}", flush=True)

    base = np.concatenate(nll[quants[0]])
    rows = {}
    print(f"\n| quant | ppl | Δ mean NLL vs f32 | mean KL vs f32 (nats) | top-1 agrees | s/window |")
    print("|---|---|---|---|---|---|")
    for q in quants:
        x = np.concatenate(nll[q])
        d = x - base
        r = P.summarize(x) | {
            "dnll": float(d.mean()), "dnll_se": float(d.std(ddof=1) / np.sqrt(len(d))) if q != quants[0] else 0.0,
            "kl_mean": float(np.concatenate(kl[q]).mean()),
            "kl_p99": float(np.quantile(np.concatenate(kl[q]), 0.99)),
            "top1_agree": float(np.concatenate(agree[q]).mean()),
            "s_per_window": secs[q] / len(wins),
        }
        rows[q] = r
        print(f"| {q} | {r['ppl']:.3f} ± {r['ppl_err']:.3f} | {r['dnll']:+.4f} ± {r['dnll_se']:.4f} | "
              f"{r['kl_mean']:.4f} | {100 * r['top1_agree']:.1f}% | {r['s_per_window']:.2f} |")

    if not a.no_save:
        with OUT.open("a") as f:
            f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "dataset": "wikitext-2-raw test", "n_ctx": a.n_ctx, "windows": len(wins),
                                "convention": a.convention,
                                "results": rows}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
