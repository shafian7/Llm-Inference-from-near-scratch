# llm-inference

An LLM inference engine written from scratch, to learn how transformers actually run.
Target: **Qwen2.5-0.5B-Instruct** on an **Apple M4 MacBook Air**.

Rules: no `transformers`, no llama.cpp, no `generate()`. The tokenizer, forward pass,
KV cache and sampling are all hand-written. Reference libraries (`torch`, `safetensors`,
`tokenizers`) appear **only in tests**, as referees.

## Phases

| # | phase | status |
|---|---|---|
| 1 | Parse safetensors, list layers and shapes | ✅ bit-exact vs reference ([notes](docs/phase1-safetensors.md)) |
| 2 | BPE tokenizer, 10k-string round-trip vs reference | ✅ 10,000 / 10,000 exact ids + decode, exhaustive NFC check ([notes](docs/phase2-tokenizer.md)) |
| 3 | Naive f32 forward pass, logits within 1e-3 of reference | ✅ max \|Δ\| 3.9e-4 vs f64 reference, greedy identical ([notes](docs/phase3-forward-pass.md)) |
| 4 | KV cache: identical output, measured speedup | ✅ token-identical over 200 steps, 147× per step at 2K context ([notes](docs/phase4-kv-cache.md)) |
| 5 | Temperature / top-k / top-p, seeded | ✅ same token set as reference in 2,880 cases, \|Δp\| ≤ 7.4e-7, χ² fit p = 0.39 ([notes](docs/phase5-sampling.md)) |
| 6 | INT8 → INT4 quantization with perplexity | |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Download the model into `models/qwen2.5-0.5b-instruct/`:

```bash
mkdir -p models/qwen2.5-0.5b-instruct && cd models/qwen2.5-0.5b-instruct && for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt model.safetensors; do curl -sSLfO "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/$f"; done
```

## Run

```bash
.venv/bin/python scripts/inspect_model.py
```

```bash
.venv/bin/python -m pytest -q tests/
```

```bash
.venv/bin/python scripts/generate.py "Write a haiku about rain." --seed 1
```

```bash
.venv/bin/python bench/bench.py --label phase1-load
```

```bash
.venv/bin/python bench/bench.py --show
```

## Benchmarks

Recorded in `bench/results.jsonl`, one row per run.

Memory is macOS `phys_footprint` (what Activity Monitor shows), sampled while generating.
Prompt: 16 tokens, 64 new tokens, greedy unless noted (`--sample` uses the model's
generation_config.json settings).

| phase | quant | memory (MiB) | TTFT (ms) | prefill tok/s | decode tok/s |
|---|---|---|---|---|---|
| 3 naive, no cache | f32 | 2569 | 51 | 313 | 13.5 |
| 4 KV cache | f32 | 2565 | 53 | 303 | 34.0 |
| 5 sampled (generation_config, seed 0) | f32 | 2568 | 55 | 290 | 32.6 |

Decode over 256 new tokens: 33.7 tok/s cached vs 6.6 uncached. Per-step scaling with
context length: `.venv/bin/python bench/step_latency.py`.
