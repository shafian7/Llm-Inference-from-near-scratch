# C++ port, stage 4: KV cache and threads

Why a KV cache works is covered in the [phase 4 notes](phase4-kv-cache.md). This page covers
the C++ design and the thread pool, which has no Python counterpart.

| file | job |
|---|---|
| [`kv_cache.h`](../cpp/src/kv_cache.h) | keys and values of every token so far |
| [`thread_pool.cpp`](../cpp/src/thread_pool.cpp) | runs short parallel sections |
| [`bench.cpp`](../cpp/tools/bench.cpp) | speed and memory, as a line for `bench/results.jsonl` |

## One code path

`Model::forward` always takes a cache. Running without one means passing an empty cache and
the whole sequence, so there is no second version of attention to keep correct. Two things
depend on how many tokens are already cached, `start`:

- the new token `i` sits at position `start + i`, which sets its RoPE angle;
- it may attend to `start + i + 1` keys.

Keys are stored after rotation. The cache length only advances once every layer is done,
because all of them need the old value.

## The thread pool

One decoded token runs a couple of hundred parallel sections, most lasting tens of
microseconds. Waking a sleeping thread takes about as long, so workers spin for a moment
before they sleep.

- **Tasks are claimed, not assigned.** Each thread takes the next task from an atomic counter
  when it is free. A slow or interrupted thread just does fewer, which matters on a chip that
  mixes fast and slow cores.
- **Results don't depend on the thread count.** Each task computes 32 rows of outputs, however
  many threads there are, so every float is computed by the same instructions. The output
  is identical to the last bit, which turns any threading bug into a visible difference.

### How many threads

Median of 5 interleaved runs, 48 new tokens (lowest and highest in brackets):

| threads | decode tok/s |
|---|---|
| 3 | 30.1 (28.8–32.0) |
| 4 | 34.6 (30.4–35.4) |
| 5 | 38.9 (36.0–41.9) |
| **6** | 42.7 (40.3–44.9) |
| 7 | 43.2 (41.2–45.4) |
| 8 | 46.0 (33.8–46.4) |

The M4 has 4 performance and 6 efficiency cores, and the obvious choice of 4 threads is too
few. Each decoded token reads all 1.98 GB of weights once, so 41 tok/s means about 81 GB/s: the
limit is memory traffic more than arithmetic, and extra cores bring in more of it. The default
is 6, near the top and steadier than 8.

## Verification

[`tests/test_cpp_model.py`](../tests/test_cpp_model.py):

- Feeding a 100-token prompt through the cache 1, 3 or 16 tokens at a time gives logits within
  1.3e-4 of the float64 reference at every position, as accurate as a single pass.
- 200 greedy steps with the cache pick the reference's token every time (or until it stops).
- Output with 1, 2, 4 and 7 threads is bit-identical.
- The thread pool passes ThreadSanitizer.
- Six planted bugs are each caught: causal limit ignoring the cache, RoPE restarting at zero,
  values stored at the wrong offset, no capacity check, returning before the workers finish,
  and a too-weak memory ordering. Only ThreadSanitizer noticed the last one.

## Speed

16-token prompt, 64 new tokens, float32:

| | prefill tok/s | decode tok/s |
|---|---|---|
| C++, 6 threads, no cache | | 7.0 |
| C++, 1 thread, cache | 102 | 21.4 |
| **C++, 6 threads, cache** | **331** | **40.9** |
| NumPy with Accelerate, cache | 306–308 | 32.8–34.0 |

The NumPy figures are from the same session. Over 256 new tokens the C++ engine decodes at
39.4 tok/s and NumPy at about 32.6.

The no-cache figure falls as the text grows and the cached one hardly does, so the cache's
advantage keeps widening.
