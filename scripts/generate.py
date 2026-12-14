"""Chat with the engine from the command line, to see what the sampling settings do.

    .venv/bin/python scripts/generate.py "Write a haiku about rain."
    .venv/bin/python scripts/generate.py "Write a haiku about rain." --greedy
    .venv/bin/python scripts/generate.py "Write a haiku about rain." --temperature 1.2 --top-p 1 --seed 7

Defaults come from the model's generation_config.json (T=0.7, top_k=20, top_p=0.8,
repetition_penalty=1.1); any flag overrides one of them. Same seed, same text.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.model import Qwen2Model, generate_cached  # noqa: E402
from engine.runner import STOP_IDS  # noqa: E402
from engine.sampling import GREEDY, Sampler, SamplingParams  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402

MODEL_DIR = ROOT / "models" / "qwen2.5-0.5b-instruct"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--system", default="You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--repetition-penalty", type=float)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    P = GREEDY if a.greedy else SamplingParams.from_generation_config(MODEL_DIR / "generation_config.json")
    overrides = {k: v for k, v in dict(temperature=a.temperature, top_k=a.top_k, top_p=a.top_p,
                                       repetition_penalty=a.repetition_penalty).items() if v is not None}
    P = replace(P, seed=a.seed, **overrides)

    tok = Tokenizer(MODEL_DIR / "tokenizer.json")
    model = Qwen2Model(MODEL_DIR)
    text = (f"<|im_start|>system\n{a.system}<|im_end|>\n"
            f"<|im_start|>user\n{a.prompt}<|im_end|>\n<|im_start|>assistant\n")
    ids = tok.encode(text)
    print(f"[{P}]\n", file=sys.stderr)

    sampler = Sampler(P)
    out: list[int] = []
    shown = ""
    t0 = time.perf_counter()
    for t in generate_cached(model, ids, a.max_new_tokens, STOP_IDS, pick=sampler):
        if t in STOP_IDS:
            break
        out.append(t)
        # Decode everything so far and print the new part: one token can be half of a
        # UTF-8 character, which decodes to U+FFFD until the rest arrives.
        s = tok.decode(out)
        if not s.endswith("�"):
            print(s[len(shown):], end="", flush=True)
            shown = s
    dt = time.perf_counter() - t0

    n = sampler.n_candidates
    single = sum(c == 1 for c in n)
    print(f"\n\n[{len(out)} tokens in {dt:.1f} s, {len(out) / dt:.1f} tok/s | "
          f"{single}/{len(n)} steps had exactly one candidate (no real choice); "
          f"median candidates otherwise {sorted(c for c in n if c > 1)[len([c for c in n if c > 1]) // 2] if single < len(n) else '-'}]",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
