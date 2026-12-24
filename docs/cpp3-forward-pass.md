# C++ port, stage 3: the forward pass

The architecture is covered in the [phase 3 notes](phase3-forward-pass.md). This page is
about what NumPy was doing for us. As in phase 3 there is no KV cache yet, and everything
runs on one thread.

| file | job |
|---|---|
| [`kernels.cpp`](../cpp/src/kernels.cpp) | matrix multiply in NEON, softmax, RMSNorm |
| [`model.cpp`](../cpp/src/model.cpp) | the Qwen2 layers |
| [`predict.cpp`](../cpp/tools/predict.cpp) | command-line tool: the 5 most likely next tokens |

## The matrix kernel

Nearly all the time goes into `y = x · Wᵀ`, where each output is the dot product of a row
of `x` and a row of `W`. Written as a plain loop, a dot product is slow: each addition has to
wait for the one before it. The kernel fixes this in three ways.

- **SIMD.** A NEON register holds 4 floats, so one fused multiply-add does 4 at once.
- **Many sums in flight.** The core can start 4 of those per cycle, but each takes about 4
  cycles to finish. Keeping it busy takes about 16 independent sums. The kernel computes a
  4 × 4 block of dot products together, which gives 16 sums from only 8 loads.
- **Cache order.** `W` is the big operand. Four of its rows are fetched from memory and used
  for every token before moving on.

With one token there is no 4 × 4 block. The kernel then takes 4 rows of `W` at a time and
splits each dot product into 4 partial sums.

The compiler won't make these changes to a plain loop by itself: they reorder floating-point
additions, which changes the rounding. That same reordering is why logits for one row differ in
the last digits from logits for many rows.

## Causality without a mask

NumPy computed all T × T scores and set the future ones to −inf. Here position `i` is scored
against keys `0..i` only. The future scores are never computed, which halves the work and
leaves no mask to get wrong, though the count `i + 1` still has to be right.

Keys are stored as [KV head, position, 64], so scoring a query against its whole past is one
call to the same matrix kernel. That is also the layout a KV cache needs.

## Verification

[`tests/test_cpp_model.py`](../tests/test_cpp_model.py), against Hugging Face `transformers` in float64:

| prompt | C++, max \|Δlogit\| | NumPy engine |
|---|---|---|
| 1 token | 4.5e-5 | 4.9e-5 |
| 16 tokens | 1.0e-4 | 2.3e-4 |
| 100 tokens | 1.3e-4 | 3.9e-4 |

- The limit is 1e-3, at every position.
- The residual stream after each of the first 23 layers is within 1e-4 relative; the logits
  cover the last one.
- Greedy decoding picks the reference's token at every step, up to 32 steps, on two prompts.
- The kernel is checked against float64 on 1,134 shape combinations under the sanitizers,
  covering every leftover size.
- Eight planted bugs are each caught: seeing one future token, RoPE turning the wrong way,
  unscaled attention, wrong KV head grouping, a missing bias, gate and up swapped, and two
  kernel edge errors. The first three don't show up on a one-token prompt.

## Speed

One performance core:

| | C++ (1 thread) | NumPy with Accelerate |
|---|---|---|
| prefill, 16 tokens | 131 tok/s | 313 tok/s |
| decode without a cache, 64 new tokens | 2.9 tok/s | 13.5 tok/s |
| memory | 1.90 GiB | 2.51 GiB |

It is slower than NumPy, as expected at this point. Accelerate drives the M4's dedicated
matrix hardware, while this is one core's ordinary vector units. On the 100-token prompt the
kernel sustains about 51 billion multiply-adds per second; the core's theoretical peak
is roughly 70. What's left to gain is the KV cache, more threads, and INT8/INT4, where
NumPy has no fast path at all.

The memory columns are peak footprint for C++ and footprint while generating for NumPy.
