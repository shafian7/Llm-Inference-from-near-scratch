# Stretch: decoding on the GPU with Metal

Goal: make quantization pay off in speed. Phase 6 showed it can't in NumPy: there's no
int8/int4 matrix multiply, so every weight was rebuilt as float32 at every step. On the
GPU, hand-written kernels read the small integers directly.

Code: [engine/metal/kernels.metal](../engine/metal/kernels.metal) (the kernels),
[engine/metal/shim.m](../engine/metal/shim.m) (a ~150-line C interface to Metal for
ctypes), [engine/gpu.py](../engine/gpu.py) (weights, buffers, the decode step).
Tests: [tests/test_gpu.py](../tests/test_gpu.py).

```bash
.venv/bin/python bench/bench.py --device gpu --quant int4 --max-new-tokens 128 --label gpu-int4
```

## Results

Decode tokens/s, 16-token prompt, 128 new tokens, M4 MacBook Air:

| | NumPy (CPU) | Metal (GPU) | GPU ms per token | weights |
|---|---|---|---|---|
| float32 | 33.8 | 46 | 19.5 | 1,884 MiB |
| INT8 | 10.9 | **165** | 5.9 | 473 MiB |
| INT4 | 4.4 | **200** | 4.5 | 265 MiB |
| INT4 + INT8 head | 4.8 | 189 | — | 323 MiB |

On the GPU, quantization does what the bandwidth argument from phase 4 predicted. Every
weight is read once per token, so fewer bytes means more tokens: INT8 is 3.6× faster
than float32, and INT4 4.3×. That's the reverse of the NumPy result (3× and 8× *slower*).

The float32 step moves 1,884 MiB in 19.5 ms, about 97 GB/s, close to the M4's
memory bandwidth. Nothing smarter is possible there; only fewer bytes helps.

## How a step runs

Apple silicon has **unified memory**: CPU and GPU address the same RAM. Every buffer is
created with `MTLResourceStorageModeShared`, and NumPy wraps its pointer
(`np.frombuffer` over a ctypes array at that address). So weights load straight from
the safetensors file into GPU memory, and the CPU reads the logits in place. There are
no copies in either direction.

One decode step is **one command buffer of 291 dispatches**:

```
embed lookup (dequantize one row)
24 x  rmsnorm -> q, k, v matvec (+bias) -> rope + KV-cache write -> attention
      -> o matvec (adds into x) -> rmsnorm -> gate, up matvec -> swiglu -> down matvec (adds into x)
rmsnorm -> output-head matvec (151,936 rows) -> logits
```

The list never changes between tokens. The token id and position live in a small shared
buffer that the kernels read, so the dispatch list is **recorded once** and replayed. The
Python per token is two integer writes and one call. The encoder is serial, so each
dispatch sees the previous one's writes without explicit barriers.

The kernels:

- **matvec** (the 7 projections per layer plus the head; nearly all the bytes): one
  simdgroup (32 threads in lockstep) per output row. Lanes stride along the row, and
  `simd_sum` adds their partial sums in one instruction. There are three variants:
  float32, INT8 (row scale applied once at the end), and INT4.
- **attention:** one threadgroup per query head. Scores go into threadgroup memory, which
  caps context at 4,096. The softmax reduces with `simd_max`/`simd_sum`. The weighted sum
  of V splits threads as (dimension × quarter of positions).
- **rope_cache:** rotates q and k at the token's position and writes the rotated k and v
  into the cache. It uses the same float64-computed cos/sin table as NumPy. Computing
  `pos × freq` in float32 on the GPU would be ~1e-4 rad off at position 4,000.
- **rmsnorm**, **swiglu**, **embed**: small.

Weights load straight from the file into GPU buffers, with float32 widened from bf16 in
place. There's no CPU copy of the model, so phase 6's freed-memory problem can't come back.

## The INT4 kernel, and what made it fast

The first INT4 kernel was *slower* than INT8 (6.8 vs 6.2 ms), despite reading half the
bytes: unpacking costs instructions. Two changes, both also used in llama.cpp:

1. **Sign extension with one XOR per byte.** `byte ^ 0x88` flips the top bit of both
   nibbles, turning each two's-complement `q ∈ [-8, 7]` into an unsigned `m = q + 8`.
   Then `Σ q·x = Σ m·x − 8·Σx`, and `Σx` is computed once per group and shared by every
   row. The per-value work is gone.
2. **More than one row per simdgroup**, so each value of `x` a lane loads is reused.
   How many is a trade-off: reuse versus fewer threadgroups in flight. Measured with the
   variants interleaved (the Air has no fan, so a sequential A/B lets throttling pick
   the winner):

| rows per simdgroup | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| INT8 step (ms) | **5.85** | 6.12 | 6.76 | 8.81 |
| INT4 step (ms) | 5.28 | **4.48** | 4.72 | 5.37 |

INT8 rows are just bytes to load, so more threadgroups in flight wins. INT4 rows need
real arithmetic, so sharing `x` across 2 rows pays.

## How it's verified

The NumPy engine is the reference: it was checked against transformers in phases 3, 4
and 6. 71 tests:

- **Kernel by kernel:** matvec in all three formats, odd row counts (1, 13), the
  4,864-column down projection, 30,001 rows, with and without bias and accumulate,
  against float64 NumPy; the embedding lookup exactly; rmsnorm on residual-stream-sized
  inputs.
- **Every position:** logits at all 56 positions of a chat (16 prompt + 40 generated)
  against the NumPy KV-cache path. Worst |Δlogit| is **6.4e-5 (float32), 7.2e-5 (INT8),
  5.9e-5 (INT4)**, under the project's 1e-3 tolerance.
- **Text:** 64 greedy tokens identical to the CPU engine at every level.
- **Long context:** 600 positions (attention's loops wrap many times) match.
- **Planted kernel bugs.** The kernels compile at runtime, so a test can edit the
  source:

| planted bug | max \|Δlogit\| |
|---|---|
| INT4 nibbles not sign-corrected | 516 |
| token doesn't attend to itself | NaN |
| queries rotated the wrong way | 19.6 |
| attention scale 1/√64 forgotten | 14.7 |

## What's left on the table

- **Prefill runs one token at a time** through the decode kernels: 64 to 260 tok/s
  versus llama.cpp's 670 to 1,600. A batched matmul kernel (many tokens per weight read)
  would fix it.
- **INT4 reaches ~60 GB/s, not ~100.** llama.cpp's INT4 is about 20% faster
  ([comparison](stretch-llama-cpp.md)). I haven't profiled where its advantage comes
  from; fusing small kernels into fewer dispatches is the obvious next experiment.
- **Context is capped at 4,096** by attention scores in threadgroup memory. Online
  softmax (flash-decoding style) would remove the cap.
