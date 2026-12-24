# llm-inference

An LLM inference engine written from scratch, to learn how transformers actually run.
Target: **Qwen2.5-0.5B-Instruct** on an **Apple M4 MacBook Air**.

Rules: no `transformers`, no llama.cpp, no `generate()`. The tokenizer, forward pass,
KV cache and sampling are all hand-written. Reference libraries (`torch`, `safetensors`,
`tokenizers`) appear **only in tests**, as referees.

## Phases

| # | phase | result |
|---|---|---|
| 1 | Parse safetensors, list layers and shapes | bit-exact vs reference ([notes](docs/phase1-safetensors.md)) |
| 2 | BPE tokenizer, 10k-string round-trip vs reference | 10,000 / 10,000 exact ids + decode, exhaustive NFC check ([notes](docs/phase2-tokenizer.md)) |
| 3 | Naive f32 forward pass, logits within 1e-3 of reference | max \|Δ\| 3.9e-4 vs f64 reference, greedy identical ([notes](docs/phase3-forward-pass.md)) |
| 4 | KV cache: identical output, measured speedup | token-identical over 200 steps, 147× per step at 2K context ([notes](docs/phase4-kv-cache.md)) |
| 5 | Temperature / top-k / top-p, seeded | same token set as reference in 2,880 cases, \|Δp\| ≤ 7.4e-7, χ² fit p = 0.39 ([notes](docs/phase5-sampling.md)) |
| 6 | INT8 → INT4 quantization with perplexity | WikiText-2 ppl f32 15.19 / INT8 15.17 / INT4 18.17 (17.38 with INT8 head); forward within 2.4e-4 of f64 reference ([notes](docs/phase6-quantization.md)) |

### Stretch goals

| | result |
|---|---|
| Metal GPU kernels | decode 46 / 165 / 200 tok/s (f32 / INT8 / INT4), logits within 7.2e-5 of the NumPy engine at every position ([notes](docs/stretch-metal.md)) |
| llama.cpp comparison | same weights: perplexity within 0.01%, identical tokenization of WikiText-2; 82 to 112% of its GPU decode speed ([notes](docs/stretch-llama-cpp.md)) |

### C++ port

A C++17 version with no third-party libraries, tested stage by stage against the Python one.

| # | stage | result |
|---|---|---|
| 1 | Safetensors loader | all 290 tensors bit-exact vs reference ([notes](docs/cpp1-safetensors.md)) |
| 2 | BPE tokenizer | ids identical on 10,000 test strings and all of WikiText-2, 1.9 M tokens/s ([notes](docs/cpp2-tokenizer.md)) |
| 3 | Float32 forward pass, hand-written NEON kernels | max \|Δlogit\| 1.3e-4 vs f64 reference, greedy identical ([notes](docs/cpp3-forward-pass.md)) |
| 4 | KV cache and thread pool | decode 41 tok/s vs 33 for NumPy, bit-identical for any thread count ([notes](docs/cpp4-kv-cache.md)) |
| 5 | Sampling and a streaming text generator | same token set as reference in 2,880 cases, \|Δp\| ≤ 8.0e-7 ([notes](docs/cpp5-sampling.md)) |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Download the model into `models/qwen2.5-0.5b-instruct/`:

```bash
mkdir -p models/qwen2.5-0.5b-instruct && cd models/qwen2.5-0.5b-instruct && for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt model.safetensors; do curl -sSLfO "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/$f"; done
```

For perplexity (phase 6), the WikiText-2 raw test set, the file llama.cpp uses:

```bash
mkdir -p data/wikitext-2 && cd data/wikitext-2 && curl -sSLfO https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && unzip -q wikitext-2-raw-v1.zip wikitext-2-raw/wiki.test.raw && rm wikitext-2-raw-v1.zip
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
.venv/bin/python scripts/quantize.py int8 int4 int4+int8head
```

```bash
.venv/bin/python scripts/perplexity.py
```

```bash
.venv/bin/python bench/bench.py --label phase1-load --quant int8
```

```bash
.venv/bin/python bench/bench.py --label gpu-int4 --device gpu --quant int4 --max-new-tokens 128
```

```bash
.venv/bin/python bench/bench.py --show
```

C++ (needs CMake):

```bash
cmake -S cpp -B cpp/build && cmake --build cpp/build -j
```

```bash
cpp/build/inspect models/qwen2.5-0.5b-instruct
```

```bash
cpp/build/tokenize models/qwen2.5-0.5b-instruct "Hello world"
```

```bash
cpp/build/predict models/qwen2.5-0.5b-instruct "The capital of France is"
```

```bash
cpp/build/generate models/qwen2.5-0.5b-instruct "Write a haiku about rain." --seed 1
```

```bash
cpp/build/bench models/qwen2.5-0.5b-instruct my-label >> bench/results.jsonl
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
| 6 load fix (bf16 widened in place) | f32 | 2026 | 53 | 305 | 33.8 |
| 6 quantized | int8 | 735 | 131 | 122 | 10.9 |
| 6 quantized | int4 | 538 | 266 | 60 | 4.4 |
| 6 quantized | int4 + int8 head | 589 | 245 | 65 | 4.8 |
| stretch: Metal GPU | f32 | 2109 | 249 | 64 | 46.0 |
| stretch: Metal GPU | int8 | 696 | 75 | 213 | 165.1 |
| stretch: Metal GPU | int4 | 490 | 63 | 254 | 199.6 |
| stretch: Metal GPU | int4 + int8 head | 547 | 63 | 256 | 187.4 |
| C++ 4: KV cache, 6 threads | f32 | 1895 | 48 | 331 | 40.9 |

Quantization is slower here because NumPy has no int8/int4 matmul: every weight is
dequantized to float32 before BLAS sees it (see the phase 6 notes).

Decode over 256 new tokens: 33.7 tok/s cached vs 6.6 uncached. Per-step scaling with
context length: `.venv/bin/python bench/step_latency.py`.
