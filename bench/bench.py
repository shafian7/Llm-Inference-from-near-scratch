"""Benchmark harness. Run it after every phase; each run appends one row to bench/results.jsonl.

    .venv/bin/python bench/bench.py --label "phase1"
    .venv/bin/python bench/bench.py --show          # print the history as a Markdown table

What it measures
----------------
load      Time to parse the header and materialise every weight in the working dtype,
          plus process peak RSS afterwards. (The page cache is warm after the first
          run; we can't drop it without sudo, so treat this as a warm-cache number.)
generate  Only once an engine exists. The harness imports `engine.runner` and expects:

              load(model_dir: Path, quant: str) -> model
              generate(model, prompt_ids: list[int], max_new_tokens: int) -> Iterator[int]
                  greedy decode, yields one token id at a time

          It timestamps every yielded token, so it can split
              prefill = time to first token (processes the whole prompt)
              decode  = steady-state tokens/sec for the rest
          These are different workloads (one is matrix-matrix, the other matrix-vector,
          memory-bandwidth bound), so they are reported separately.

The prompt is fixed token ids, not text. The benchmark doesn't depend on the
tokenizer, and the numbers stay comparable across phases.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.safetensors import SafeTensorsFile  # noqa: E402

MODEL_DIR = ROOT / "models" / "qwen2.5-0.5b-instruct"
RESULTS = ROOT / "bench" / "results.jsonl"

# "<|im_start|>user\nExplain how a CPU cache works.<|im_end|>\n<|im_start|>assistant\n"
# encoded with the reference Qwen2.5 tokenizer. Phase 2 has a test that re-derives these ids.
PROMPT_IDS = [151644, 872, 198, 840, 20772, 1246, 264, 13940, 6500, 4278, 13, 151645, 198, 151644, 77091, 198]


def peak_rss_mib() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 1024  # macOS: bytes, Linux: KiB


def footprint_mib() -> tuple[float, float] | None:
    """(current, peak) physical footprint on macOS, the number Activity Monitor shows.

    Preferred over plain RSS because it also counts pages the OS has compressed,
    and it tracks its own peak.
    """
    import os
    import re

    try:
        out = subprocess.run(["footprint", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return None
    vals = {}
    for key in ("phys_footprint", "phys_footprint_peak"):
        m = re.search(rf"{key}:\s*([\d.]+)\s*([KMG])B", out)
        if m:
            vals[key] = float(m.group(1)) * {"K": 1 / 1024, "M": 1, "G": 1024}[m.group(2)]
    if len(vals) != 2:
        return None
    return round(vals["phys_footprint"], 1), round(vals["phys_footprint_peak"], 1)


def git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def bench_load(dtype=np.float32) -> dict:
    t0 = time.perf_counter()
    st = SafeTensorsFile(MODEL_DIR / "model.safetensors")
    t_header = time.perf_counter() - t0
    weights = {name: st.get(name, dtype) for name in st.keys()}
    t_total = time.perf_counter() - t0
    nbytes = sum(w.nbytes for w in weights.values())
    st.close()
    return {
        "header_ms": round(t_header * 1e3, 3),
        "load_s": round(t_total, 3),
        "weights_mib": round(nbytes / 2**20, 1),
        "load_gib_per_s": round(nbytes / 2**30 / t_total, 2),
    }


def bench_tokenizer() -> dict:
    """Encode the 10k test corpus twice: cold (empty BPE cache) and warm (cache filled)."""
    from engine.tokenizer import Tokenizer

    sys.path.insert(0, str(ROOT / "tests"))
    from tokenizer_corpus import build_corpus

    texts = [s for _, s in build_corpus()]
    n_bytes = sum(len(s.encode()) for s in texts)
    t0 = time.perf_counter()
    tok = Tokenizer(MODEL_DIR / "tokenizer.json")
    t_init = time.perf_counter() - t0
    out = {"tok_init_s": round(t_init, 3)}
    for label in ("cold", "warm"):
        t0 = time.perf_counter()
        n_tok = sum(len(tok.encode(s)) for s in texts)
        dt = time.perf_counter() - t0
        out[f"tok_encode_{label}_tok_s"] = round(n_tok / dt)
        out[f"tok_encode_{label}_mib_s"] = round(n_bytes / 2**20 / dt, 2)
    return out


def bench_generate(runner, quant: str, max_new_tokens: int, warmup: int, use_cache: bool,
                   device: str = "cpu",
                   sampling=None) -> dict:
    model = runner.load(MODEL_DIR, quant, device=device)
    for _ in range(warmup):
        for _ in runner.generate(model, PROMPT_IDS, 4, use_cache=use_cache, sampling=sampling):
            pass

    t0 = time.perf_counter()
    stamps, tokens = [], []
    for tok in runner.generate(model, PROMPT_IDS, max_new_tokens, use_cache=use_cache, sampling=sampling):
        stamps.append(time.perf_counter())
        tokens.append(int(tok))
    if not stamps:
        raise RuntimeError("generate() yielded no tokens")

    # Measure memory here, while the model is still alive (it's freed when we return).
    fp = footprint_mib()
    steady = fp[0] if fp else None

    ttft = stamps[0] - t0
    decode_n = len(stamps) - 1
    decode_s = stamps[-1] - stamps[0]
    return {
        "quant": quant,
        "device": device,
        "kv_cache": use_cache,
        "sampling": None if sampling is None else {k: v for k, v in vars(sampling).items()},
        "prompt_tokens": len(PROMPT_IDS),
        "new_tokens": len(tokens),
        "ttft_ms": round(ttft * 1e3, 1),
        "prefill_tok_s": round(len(PROMPT_IDS) / ttft, 2),
        "decode_tok_s": round(decode_n / decode_s, 2) if decode_n else None,
        "e2e_tok_s": round(len(tokens) / (stamps[-1] - t0), 2),
        "rss_mib": steady,
        # Greedy output should be identical run to run and phase to phase (until quantization).
        # A change here means correctness changed, not only speed. Sampled output is fixed
        # by the seed, so it is comparable between runs with the same settings.
        "output_head": tokens[:16],
    }


def show() -> None:
    if not RESULTS.exists():
        print("no results yet")
        return
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]
    cols = ["time", "label", "device", "quant", "kv_cache", "sampled", "new_tokens", "load_s", "peak_rss_mib", "rss_mib", "tok_encode_cold_tok_s",
            "ttft_ms", "prefill_tok_s", "decode_tok_s"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        r = {**r, "time": r["time"][:16].replace("T", " "), "sampled": bool(r.get("sampling"))}
        print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="dev", help="what you're measuring, e.g. 'phase3-naive'")
    ap.add_argument("--quant", default="f32", choices=["f32", "int8", "int4", "int4+int8head"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"], help="gpu: Metal decode kernels")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--no-cache", action="store_true", help="naive decoding: recompute the whole sequence each step")
    ap.add_argument("--sample", action="store_true",
                    help="sample with the model's generation_config.json settings instead of greedy")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for --sample")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    if args.show:
        show()
        return 0

    row: dict = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": args.label,
        "git": git_sha(),
        "machine": f"{platform.machine()} {platform.mac_ver()[0] or platform.release()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
    }

    print(f"[load] reading weights from {MODEL_DIR.name} ...")
    # In a child process, so its throwaway copy of the weights doesn't inflate this
    # process's peak RSS, which should reflect only the engine.
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(1) as pool:
        row |= pool.apply(bench_load)
    print(f"[load] {row['load_s']} s ({row['load_gib_per_s']} GiB/s), header {row['header_ms']} ms, "
          f"{row['weights_mib']} MiB as f32")

    print("[tokenizer] encoding the 10k-string test corpus ...")
    row |= bench_tokenizer()
    print(f"[tokenizer] init {row['tok_init_s']} s | cold {row['tok_encode_cold_tok_s']:,} tok/s "
          f"({row['tok_encode_cold_mib_s']} MiB/s) | warm {row['tok_encode_warm_tok_s']:,} tok/s")

    try:
        runner = importlib.import_module("engine.runner")
    except ModuleNotFoundError:
        runner = None
        print("[generate] skipped: engine/runner.py doesn't exist yet (arrives in phase 3)")
    if runner is not None:
        print(f"[generate] quant={args.quant}, kv_cache={not args.no_cache}, {len(PROMPT_IDS)} prompt + {args.max_new_tokens} new tokens ...")
        sampling = None
        if args.sample:
            from engine.sampling import SamplingParams
            sampling = SamplingParams.from_generation_config(MODEL_DIR / "generation_config.json", seed=args.seed)
            print(f"[generate] sampling {sampling}")
        row |= bench_generate(runner, args.quant, args.max_new_tokens, args.warmup, not args.no_cache,
                              device=args.device, sampling=sampling)
        print(f"[generate] TTFT {row['ttft_ms']} ms | prefill {row['prefill_tok_s']} tok/s | "
              f"decode {row['decode_tok_s']} tok/s")

    # Peak includes transient load-time memory (mmap'd file pages + bf16->f32 temporaries).
    # Steady-state is what the engine holds while generating.
    # rss_mib (steady state while generating) is set by bench_generate, if it ran.
    fp = footprint_mib()
    row["peak_rss_mib"] = fp[1] if fp else round(peak_rss_mib(), 1)
    print(f"[mem] peak {row['peak_rss_mib']} MiB | while generating {row.get('rss_mib')} MiB")

    if not args.no_save:
        RESULTS.parent.mkdir(exist_ok=True)
        with RESULTS.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"saved -> {RESULTS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
