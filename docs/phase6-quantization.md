# Phase 6: INT8 and INT4 quantization

Goal: store the weights in 8 and then 4 bits instead of 32, and measure what that does
to accuracy (perplexity), memory and speed.

Code: [engine/quant.py](../engine/quant.py) (formats and the quantized matmul),
[engine/perplexity.py](../engine/perplexity.py),
[scripts/quantize.py](../scripts/quantize.py) (writes `model-<quant>.safetensors`),
[scripts/perplexity.py](../scripts/perplexity.py).

## The idea

A weight doesn't need 32 bits. Store a small integer `q` per weight and one float scale
`s` per block of weights; the weight is approximately `q × s`.

```
INT8, one scale per output row
    s = max|row| / 127          q = round(w / s)  ∈ [-127, 127]
    8 bits + one float32 per 896 weights = 8.04 bits/weight         4.0x smaller

INT4, one scale per group of 32 weights along the row
    s = max|group| / 7          q = round(w / s)  ∈ [-7, 7]
    two q's per byte + one float16 per 32 = 4.5 bits/weight          7.1x smaller
```

Both are **symmetric**: no zero point, because weights are centred on 0. `q = 0` means
exactly 0. Rounding error per weight is at most half a step, `s/2`, and the tests check
that bound for every weight.

**Why INT4 needs groups.** INT8 has 255 levels, so one scale per row is plenty. INT4 has
15. With one scale per row, a row's single largest weight sets the step size for all 896
weights, and the ordinary ones round to 0. Rows here have outliers 8 to 24× their RMS. In
test rows with an outlier, per-row INT4 has 7× the error of groups of 32.

**What gets quantized.** The 7 projections in each layer (q, k, v, o, gate, up, down)
and the embedding, which is also the output head (tied). Norm gains and Q/K/V biases stay
float32: they are 0.03% of the parameters.

Relative RMS error of the stored weights, on real tensors:

| tensor | INT8 | INT4 (g32) | max\|w\| / RMS |
|---|---|---|---|
| q_proj, layer 12 | 0.92% | 10.2% | 12 |
| k_proj, layer 12 | 0.91% | 10.3% | 8 |
| o_proj, layer 12 | 0.97% | 9.9% | 18 |
| gate_proj, layer 12 | 0.91% | 10.3% | 17 |
| down_proj, layer 12 | 1.18% | 10.4% | 24 |
| embedding / output | 0.90% | 10.0% | 13 |

Each bit you remove doubles the step size. INT8 → INT4 removes 4 bits (16× coarser
steps); groups win some of that back, so the error grows 11×, not 16×.

### The INT4 byte layout

Two 4-bit values per byte. Like llama.cpp's Q4_0, byte *k* of a group holds element *k*
in its low nibble and element *k + 16* in its high nibble:

```
group of 32:  w0 w1 … w15 | w16 w17 … w31
byte k     :  [ w(k+16) : w(k) ]        high nibble : low nibble
```

Unpacking writes the two halves of the group directly, with two shifts on `int8`:

```
low  = (byte << 4) >> 4     arithmetic right shift: copies the sign bit down
high =  byte >> 4
```

`0b1101` (13) comes out as −3. Treating nibbles as unsigned is the classic bug, and it
turns every negative weight into a large positive one. It's one of the planted bugs below.

## How it's verified

There are three separate claims.

**1. The format.** Every weight comes back within half a step: `|w − dequant(w)| ≤ s/2`.
All 256 byte values unpack to the right signed nibbles, and element *k* pairs with
*k + 16*. Storage is exactly 8.04 and 4.5 bits per weight. Planted format bugs blow
through the bound:

| planted bug | worst error, in half-steps (correct ≤ 1) |
|---|---|
| INT4 nibbles not sign-extended | 33 |
| INT4 unpacked as adjacent pairs (k, k+1) | 28 |
| INT8 truncated instead of rounded | 2 |

Only the format tests can catch these. The reference comparison below loads *our*
dequantized weights, so a format bug would sit on both sides of it.

**2. The compute path.** The quantized model's logits match transformers in float64
running the same dequantized weights: **max |Δlogit| 2.4e-4** (INT8 and INT4, on the chat
and 150-token prompts), within phase 3's 1e-3. 32 greedy steps through the KV cache give
identical tokens. Our quantized path is chunked, multithreaded, and for INT8 applies the
scale after the matmul. It computes what the format says, so everything that separates
the quantized model from the original is the quantization itself.

**3. The measurement.** Our per-token NLL on a WikiText-2 window matches the reference
model's own cross-entropy: max |Δ| 1.2e-4, mean NLL equal to 4 decimals.

## Perplexity

WikiText-2 raw test set, 299,078 tokens: 584 windows of 512, second half of each scored
(llama.cpp's convention), so **149,504 scored tokens**, each with ≥ 256 tokens of context.

| | perplexity | Δ mean NLL vs f32 (nats) | KL from f32 (nats) | top-1 token agrees with f32 |
|---|---|---|---|---|
| float32 | **15.19** ± 0.11 | | | |
| INT8 | **15.17** ± 0.11 | −0.0014 ± 0.0002 | 0.0026 | 97.0% |
| INT4 (g32) | **18.90** ± 0.15 | +0.219 ± 0.002 | 0.230 | 74.2% |
| INT4 layers + INT8 head | **17.91** ± 0.14 | +0.164 ± 0.002 | 0.175 | 78.2% |

The ± on each perplexity is wide (the text itself varies), but every level scores the same
tokens, so the **paired** difference is measured far more tightly (standard error 0.0002
nats for INT8 vs 0.0075 for a single perplexity).

**INT8 is free.** Perplexity is 0.14% *lower*. That's statistically real at this
sample size, but it isn't a gain: rounding noise happens to nudge the distribution
slightly in the text's favour. KL of 0.0026 nats and 97% top-1 agreement say INT8 is a
very slightly different model of the same quality.

**INT4 is not free on a 0.5B model: +24% perplexity.** A quarter of the time it ranks a
different token first. Small models have less redundancy to absorb a 10% error in every
weight. Larger models are generally reported to lose much less at 4 bits; I haven't
measured that here.

**Where INT4 hurts most: the output head.** llama.cpp's Q4_0 keeps its output matrix at
6 bits, so I tried the same: INT4 layers, INT8 embedding/output. That one matrix is 28%
of the parameters, and every token passes through it twice (in and out). Keeping it at
INT8 removes a quarter of INT4's damage (Δ NLL 0.219 → 0.164; perplexity 18.90 → 17.91)
for 58 MiB more (323 vs 265 MiB). It's the cheapest accuracy available here.

Greedy text from the same prompt (`"Explain how a CPU cache works."`):

```
f32   A CPU (Central Processing Unit) cache is a small, fast memory that stores frequently accessed data,
      such as instructions and data that are frequently used by the CPU. Here's how a CPU cache works
int8  (identical for all 40 tokens)
int4  A CPU (Central Processing Unit) cache is a small, fast memory that stores frequently accessed data
      to speed up the processing of instructions. Here's how it works:
```

INT4 writes something different but still fluent. That's why perplexity, and not
reading samples, is the measure.

## Memory

| | weights | process while generating |
|---|---|---|
| float32 | 1,884 MiB | 2,026 MiB |
| INT8 | 473 MiB | 735 MiB |
| INT4 (g32) | 265 MiB | 538 MiB |
| INT4 + INT8 head | 323 MiB | 589 MiB |

The process numbers include the tokenizer, Python and NumPy, the KV cache, and per-step
dequantize buffers.

### Wrong turn: freed memory that doesn't go away

The first measurement made no sense. INT8 weights are 473 MiB, but the process held
2,300 MiB, and INT4 held *more* than INT8. `tracemalloc` showed only the 473 MiB of
weights alive. The rest was **freed** memory. The model quantized each tensor at load:
read as float32, compute scales and rounded values, keep the int8 result. Those float32
temporaries were freed, but macOS's allocator keeps freed large blocks attached to the
process, and they count in its footprint. Reading every tensor as float32 and
discarding it immediately still left 1.1 GB.

The fix is what real engines do: **quantize once, offline, to a file**.
`scripts/quantize.py` writes `model-int8.safetensors` (473 MiB) and
`model-int4.safetensors` (265 MiB) in the same safetensors container as the original. Each
quantized matrix becomes two tensors (`.q` / `.packed` and `.scale`). Loading reads each
small tensor in a single allocation, and no float32 copy ever exists. A test checks the
file loads bit-identical weights, and our writer's output is checked by the official
safetensors library.

The same effect was hiding in phase 1. bf16 → float32 widening did
`(raw.astype(uint32) << 16)`, two allocations per tensor. Shifting in place made it one,
and **the float32 model dropped from 2,565 to 2,026 MiB**.

## Speed: smaller, but slower, in NumPy

| 16-token prompt, 64 new | TTFT | prefill tok/s | decode tok/s |
|---|---|---|---|
| float32 | 53 ms | 305 | **33.8** |
| INT8 | 131 ms | 122 | **10.9** |
| INT4 (g32) | 266 ms | 60 | **4.4** |
| INT4 + INT8 head | 245 ms | 65 | **4.8** |

Phase 4 showed decode is memory-bound: each step streams all the weights once. At
~120 GB/s, 1.84 GiB of float32 takes ≥ 16 ms per step. INT8 (0.46 GiB) could take ≥ 4 ms,
and INT4 (0.26 GiB) ≥ 2.2 ms. **Quantization is mainly a speed technique**, because the
bottleneck is bytes moved.

But NumPy has no int8 or int4 matrix multiply. Every matmul must first rebuild float32
weights, which means reading the small ints, writing 4 bytes per weight, and then letting
BLAS read those 4 bytes back. That's *more* memory traffic than float32, plus
single-threaded elementwise work. What helped (measured on the real shapes):

| per decode step | INT8 | INT4 |
|---|---|---|
| dequantize the whole matrix, then matmul | 374 ms | 1,417 ms |
| INT8: apply the per-row scale to the output, not the weights | 177 ms | |
| INT4: Q4_0 layout (shift-unpack) instead of a lookup table | | 457 ms |
| + row chunks on 6 threads (NumPy releases the GIL) | **87 ms** | **221 ms** |

The INT8 scale trick works because the scale is per *output* row:
`Σᵢ (q_ji·s_j)·x_i = s_j·Σᵢ q_ji·x_i`. One multiply on the [T, rows] result replaces one
over the whole [rows, cols] matrix. INT4's scales are per group *within* a row, so they
can't be factored out.

A real engine never materializes float32 weights. Its kernel loads the int8 or int4
values, widens them in registers, and multiplies. That's how llama.cpp gets INT4 faster
than float16. Getting there needs a compiled kernel (C with NEON, or Metal), and this
project stayed with NumPy. So here quantization buys memory and costs speed, and the
bandwidth numbers above are what a kernel would be aiming for.
