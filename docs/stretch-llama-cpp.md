# Stretch: comparison with llama.cpp

Goal: check this engine against the standard local inference engine, on the same
weights, the same text and the same measurements.

Setup:
- llama.cpp release **b13449**, shallow-cloned into `third_party/` (gitignored) and built
  with Metal.
- Our own `model.safetensors` converted with llama.cpp's `convert_hf_to_gguf.py` to a
  float32 GGUF, then quantized with `llama-quantize`. Both engines start from
  bit-identical weights.

```bash
.venv/bin/python third_party/llama.cpp/convert_hf_to_gguf.py <dir with only the original files> --outtype f32 --outfile models/gguf/qwen2.5-0.5b-f32.gguf
third_party/llama.cpp/build/bin/llama-quantize models/gguf/qwen2.5-0.5b-f32.gguf models/gguf/qwen2.5-0.5b-q4_0.gguf Q4_0
third_party/llama.cpp/build/bin/llama-perplexity -m models/gguf/qwen2.5-0.5b-q4_0.gguf -f data/wikitext-2/wikitext-2-raw/wiki.test.raw -c 512 -b 512 -ngl 99
third_party/llama.cpp/build/bin/llama-bench -m models/gguf/qwen2.5-0.5b-q4_0.gguf -p 16 -n 128 -ngl 99
```

Two snags with the converter:
- It reads every `.safetensors` file in the folder, including our `model-int8.safetensors`,
  and fails on the unknown tensor names. Fix: point it at a folder of symlinks to the
  original files only.
- It imports `sentencepiece` at module level, although Qwen's byte-level BPE never uses
  it. I gave that one command a stub module rather than install a package; if the
  converter had needed it for Qwen, the stub would have raised an error, not produced a
  wrong file.

## Accuracy: the two engines agree

**Tokenization:** llama.cpp's tokenizer and ours produce **identical ids for all 299,078
tokens** of the WikiText-2 test set. That's an independent check of phase 2 by a second
implementation.

**Perplexity** on WikiText-2, 584 windows of 512:

| | llama.cpp | ours | difference |
|---|---|---|---|
| float32 | 15.1836 | 15.1830 | −0.004% |
| 4-bit, groups of 32 (Q4_0 `--pure` / our INT4) | 18.1647 | 18.1630 | −0.010% |
| 4-bit layers, 8-bit head (Q4_0 / our INT4 + INT8 head) | 17.3821 | 17.3740 | −0.047% |
| 8-bit (Q8_0 / our INT8) | 15.2002 | 15.1700¹ | different formats |

¹ Our own scoring convention; see below. Q8_0 uses blocks of 32 with float16 scales (8.5
bits per weight); our INT8 uses one float32 scale per row (8.04 bits). They are different
formats, so they shouldn't match.

These rows use llama.cpp's scoring convention, which our script reproduces with
`--convention llama.cpp`. The first comparison differed by 0.05% (15.19 vs 15.18), and
three causes were possible:
- **Tokenization:** ruled out, identical ids.
- **llama.cpp's float16 KV cache:** ruled out. Rerunning with `-ctk f32 -ctv f32` gave
  exactly the same 15.1836.
- **Which tokens are scored:** the cause. The llama.cpp source scores the targets *after*
  the halfway point of each window: tokens 257…511, 255 per window, 148,920 in all. Ours
  scored 256…511, 256 per window. Excluding that one token per window, the engines agree
  to 0.004%.

The 4-bit-with-8-bit-head row differs by 0.05%, as expected: llama.cpp's 8-bit head is
Q8_0 (blocks of 32), ours is per-row INT8.

### What the comparison taught: the INT4 scale

The first comparison showed llama.cpp's Q4_0 at 17.38 against our 17.91 for the same
recipe. The byte layouts were already identical; the difference was the scale.

```
ours (first version)   s = max|w| / 7      q in [-7, 7]   15 levels
llama.cpp Q4_0         s = m / -8          q in [-8, 7]   16 levels    m = largest-magnitude weight, signed
```

Q4_0 maps the group's largest weight exactly onto −8 and uses all 16 levels, so its steps
are 7/8 the size. On real weights that's 12% less error. Switching our `quantize()` to
this rule (the byte layout, kernels and dequantization were unchanged) moved our INT4
from 18.90 to **18.16**, matching llama.cpp. That's in [phase 6](phase6-quantization.md).

### llama.cpp also avoids 4-bit output

`llama-quantize ... Q4_0` doesn't make everything Q4_0:

```
token_embd.weight - ncols 896 not divisible by 256 (required for type q6_K) -> falling back to q8_0
```

The embedding/output matrix is meant to get 6 bits (Q6_K, which needs rows that are a
multiple of 256). This model's 896-wide rows can't use it, so it falls back to 8 bits.
Our phase 6 experiment had arrived at the same recipe independently: keeping just this
matrix at 8 bits removes a quarter of INT4's damage.

### Inside a GGUF file

GGUF is llama.cpp's container. It has the same idea as safetensors (header, then raw
tensor bytes), with a different emphasis:

```
"GGUF" | version 3 | n_tensors 290 | n_kv 31
key/value metadata    architecture, hyperparameters, sampling defaults, and the whole
                      tokenizer (151,936 vocab entries + merges): one file runs the model
tensor infos          name, shape, type (F32 / Q8_0 / Q4_0 / ...), offset
padding to 32 bytes
tensor data           5.95 MB into the file
```

safetensors carries tensors and a small string dictionary, with the tokenizer and config
in separate files. GGUF is self-contained, and its quantized types are block formats the
kernels read directly. The 4-bit weights of `Q4_0 --pure` take **265.0 MiB, the same as
ours** (4.5 bits per weight). The file is larger only because of the header.

## Speed

Decode tokens/s (16-token prompt, 128 new tokens; llama-bench `tg128`, ours
`bench.py --device gpu --max-new-tokens 128`):

| | llama.cpp, GPU | ours, GPU | llama.cpp, CPU (4 threads) | ours, CPU (NumPy) |
|---|---|---|---|---|
| float32 | 50 | 46 | 36 | 34 |
| 8-bit | 147 (Q8_0) | **165** (INT8) | 130 | 11 |
| 4-bit + 8-bit head | 206 | 189 | 186 | 5 |
| 4-bit everywhere | **244** | 200 | | 4 |

- **8-bit: ours is faster.** Our per-row INT8 moves 8.04 bits per weight, Q8_0 moves 8.5,
  and decode speed follows bytes.
- **4-bit: llama.cpp is about 20% faster.** I haven't profiled where its INT4 kernels win.
- **llama.cpp on CPU alone beats our NumPy 4-bit path by about 40×** (186 vs 4.8 tok/s with
  the 8-bit head), because its NEON kernels read
  quantized weights directly. That's what phase 6 said a compiled kernel would buy, and
  why our quantized NumPy path is slower than float32.
- **Prefill** (processing the prompt): llama.cpp runs 670 to 1,600 tok/s on GPU, ours 64
  to 260. Our GPU path feeds the prompt one token at a time through the decode kernels.
  llama.cpp processes it as a batch, reading each weight once for all 16 tokens.

## Summary

On the same weights, our engine computes the same numbers as llama.cpp: perplexity
within 0.01%, identical tokenization. It decodes at 82 to 112% of llama.cpp's speed on
the GPU. The comparison found a real improvement (the Q4_0 scale rule) and confirmed an
independent design choice (8-bit output head). What's left is prefill, which needs a
batched kernel.
