# Phase 1: reading the weights

Goal: open `model.safetensors` with nothing but the standard library and NumPy, list
every tensor, and prove the bytes decode correctly. No inference yet.

## The file format

A `.safetensors` file has three parts:

```
 offset 0          offset 8                   offset 8+N
 ┌───────────────┬──────────────────────────┬────────────────────────────────────┐
 │ u64 LE  = N   │ N bytes of UTF-8 JSON     │ tensor bytes, back to back         │
 └───────────────┴──────────────────────────┴────────────────────────────────────┘
```

1. **8 bytes:** an unsigned 64-bit little-endian integer, the length of the JSON header.
   For this model N = 32,280.
2. **N bytes of JSON.** Each key is a tensor name, and each value says:
   - `dtype`: `"BF16"` for every tensor here
   - `shape`: e.g. `[896, 4864]`
   - `data_offsets`: `[begin, end)` byte offsets, counted from the start of part 3, not from the start of the file

   An optional `"__metadata__"` key holds string→string pairs (here just `{"format": "pt"}`).
   The writer pads the JSON with trailing spaces so the data starts on an 8-byte
   boundary. Here 8 + 32,280 = 32,288 = 8 × 4,036.
3. **The data buffer.** Raw tensor bytes, row-major (C order), no gaps, no padding
   between tensors. The last tensor ends exactly at end of file.

That is the whole spec. Some consequences:

- **It's safe to load.** PyTorch's older `.bin` format is a Python pickle, and
  unpickling can run arbitrary code. Safetensors is only JSON and bytes, so the
  worst a malicious file can do is lie about shapes, and the parser catches that.
- **It's zero-copy.** Every tensor is a contiguous slice at a known offset, so we
  `mmap` the file and wrap a slice with `np.frombuffer`. Opening the file reads
  32 KB of header (about 10 ms). The 942 MiB of weights are paged in by the OS only when touched.
- **It's easy to validate.** For each tensor, `end - begin` must equal
  `prod(shape) × sizeof(dtype)`. Sorted by offset, the tensors must cover the buffer
  with no gaps or overlaps. [engine/safetensors.py](../engine/safetensors.py) checks both
  and refuses the file otherwise.

## bfloat16

All weights are stored as **bf16**. NumPy has no bf16 dtype, so we read the bytes as
`uint16` and widen them ourselves:

```
float32:  s eeeeeeee mmmmmmmmmmmmmmmmmmmmmmm   (1 + 8 + 23 bits)
bfloat16: s eeeeeeee mmmmmmm                   (1 + 8 + 7 bits)  = top half of a float32
```

bf16 keeps float32's full 8-bit exponent (same range) and drops 16 mantissa bits
(about 2–3 significant decimal digits). Converting bf16 → f32 is a 16-bit left shift
and a reinterpret, and it's **exact**. Converting f32 → bf16 loses precision, which is
why the test's first draft failed on `1e-30`.

Training labs ship bf16 because it halves memory and keeps the range that fp16
lacks. Our engine computes in f32 (1.84 GiB in RAM), which is the "correctness
first" baseline later phases will shrink.

## What's in the file

290 tensors, 494,032,768 parameters (the "0.5B"):

| component | shape (per layer) | params (all layers) | share |
|---|---|---|---|
| `embed_tokens` | [151936, 896] | 136.1 M | 27.6% |
| `mlp.gate_proj`, `up_proj` | [4864, 896] each | 104.6 M each | 21.2% each |
| `mlp.down_proj` | [896, 4864] | 104.6 M | 21.2% |
| `self_attn.q_proj` (+bias) | [896, 896] + [896] | 19.3 M | 3.9% |
| `self_attn.o_proj` | [896, 896] | 19.3 M | 3.9% |
| `self_attn.k_proj`, `v_proj` (+bias) | [128, 896] + [128] | 2.8 M each | 0.6% each |
| RMSNorm gains (×2 per layer + final) | [896] | 44 K | ~0% |

Things you can read off these shapes, which matter for phase 3:

- **Linear weights are `[out_features, in_features]`** (PyTorch convention), so a
  layer computes `y = x @ W.T + b`. `down_proj` is `[896, 4864]`: it maps the
  4864-wide FFN back down to the 896-wide residual stream.
- **Grouped-query attention (GQA).** Q has 896 = 14 heads × 64 dims. K and V have only
  128 = **2** heads × 64. Each K/V head is shared by 7 query heads. This shrinks the
  KV cache 7× (phase 4 will benefit).
- **No `lm_head.weight`.** `tie_word_embeddings: true`. The output projection reuses
  the embedding matrix: `logits = h @ embed_tokens.T`. That saves 136 M parameters,
  and it's why the embedding table is over a quarter of the model.
- **Biases only on Q, K, V.** This is a Qwen2 quirk, and Llama has none. Some of these
  biases are large (layer-0 `q_proj.bias` ranges from −79 to +48, while weights sit
  around ±1). Note this for phase 6: quantize the weight matrices, keep biases in float.
- **SwiGLU MLP.** Three matrices: `down(silu(gate(x)) * up(x))`.
- **Norm gains aren't "≈ 1".** Layer 0's `input_layernorm` averages 0.03, and the final
  `model.norm` averages 7.1. They're learned, so don't sanity-check them against 1.
- **On-disk order is string-sorted:** `layers.0, layers.1, layers.10, layers.11, … layers.2`.
  Never rely on file order to mean layer order. Always look tensors up by name.

## How it's verified

- `scripts/inspect_model.py` derives the expected name and shape of every tensor from
  `config.json` and diffs them against the file: no missing, no extra, no wrong shapes.
- `tests/test_safetensors.py` checks:
  - files built by hand round-trip, and malformed ones (gaps, size mismatches) are rejected;
  - bf16 → f32 widening is bit-exact;
  - **every tensor in the real model is bit-for-bit identical** to what the official
    `safetensors` library returns, both the raw bf16 bits and the widened f32 values.
    The reference library appears only in tests. The engine never imports it.
