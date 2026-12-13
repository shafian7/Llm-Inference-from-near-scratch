# Phase 4: the KV cache

Goal: stop recomputing the whole sequence for every new token. Prove the output is
unchanged and measure the speedup.

Code: `KVCache` and `generate_greedy_cached` in [engine/model.py](../engine/model.py). It
uses the same `forward()` as phase 3, with an optional `cache=` argument.

## Why caching is valid

In attention, token *i* computes its query, key and value from its own hidden state
at its own position. The causal mask means later tokens never influence earlier ones.
So once token *i*'s K and V are computed (at every layer), **they never change**.

Phase 3 threw them away and recomputed them every step. The cache keeps them:

```
prefill   forward(prompt, cache)         T = 16 tokens in, fills cache[0:16], 1 logit row out
decode    forward([next_token], cache)   T = 1 token in, writes cache[16], attends over cache[0:17]
decode    forward([next_token], cache)   T = 1, writes cache[17], attends over cache[0:18]
…
```

A decode step now pushes **one** token through every weight matrix, no matter how
long the context is. Attention still grows with context, but it's one query against
the cached keys, not every token against every token.

## The three details that have to be right

1. **Absolute positions.** New tokens sit at positions `start … start+T-1`, where
   `start = cache.length`. RoPE must rotate them by those positions, not `0 … T-1`.
2. **The mask, in absolute positions.** New token *i* may see keys
   `j ≤ start + i`. A decode step (T = 1) sees everything cached, so it needs no mask,
   and a fresh prefill has `start = 0`. Neither case exercises the offset. Only
   *chunked prefill* (T > 1 with start > 0) does, which is why the tests feed the
   prompt in chunks of 1, 3 and 7.
3. **Cache keys after RoPE.** Each key is rotated once at its own position and stored
   that way. Caching un-rotated keys breaks every comparison with past tokens.

### Grouped-query attention without copies

Phase 3 used `np.repeat` to expand 2 KV heads into 14, which copies K and V 7 times.
With a cache, that would copy the whole cache 7× on every step. Instead the 14 query
heads are viewed as `[2 groups, 7, T, 64]` against K as `[2, 1, S, 64]`, and
broadcasting pairs each group of 7 query heads with its one KV head. No copy.

### Cache size

`2 (K,V) × 24 layers × 2 KV heads × 64 dims × 4 bytes = 24 KiB per token` in
float32. That's 48 MiB at 2K context and 768 MiB at the full 32K. With 14 KV heads
(standard multi-head attention, no GQA) it would be 7× bigger: 5.25 GiB at 32K, more
than the weights. GQA exists largely for this reason.

## Verification

[tests/test_kv_cache.py](../tests/test_kv_cache.py):

| test | what it proves |
|---|---|
| every one of 48 decode steps vs full recompute | worst \|Δlogit\| 7.2e-5, same token every step |
| 200-token greedy generation, 2 prompts | cached == uncached, token for token |
| chunked prefill (chunks of 1, 3, 7) | absolute-position mask and RoPE offsets |
| cache contents | keys stored step by step == keys from one pass |
| overflow raises; size is 24 KiB/token | bookkeeping |
| **four planted bugs are caught** | the tests can actually fail (below) |

### Choosing the tolerance from evidence

"Identical" can't mean identical bits: cached decoding multiplies 1-row matrices
where uncached multiplies T-row ones, and different BLAS kernels sum in different
orders (see phase 3, wrong turn 3). My first tolerance, 1e-4, was a guess and failed
on correct code, whose shape noise reaches 2.3e-4. So instead of guessing again, I
measured both sides. I planted each classic cache bug into a copy of the model and
ran the chunked-prefill comparison:

| | max \|Δlogit\| | 40 greedy tokens of "a short story about a lighthouse keeper" |
|---|---|---|
| correct code | ≤ 2.3e-4 | *The sun was setting over the town of Millbrook, casting a golden glow…* |
| mask ignores `start` offset | 25.5 | *The-2 2 2 2 2 2 2 2 2 2…* |
| mask hides the diagonal | NaN | *!!!!!!!!!!!!!!!!!!!!!!!!* |
| **RoPE restarts at 0** | 19.6 | ***The lighthouse keeper, a man, a man named John, stood at the lighthous…*** |
| keys cached before RoPE | 20.4 | *short\n short\n short\n short…* |

The tolerance is **1e-3**: 4× above the noise and ~20,000× below the smallest bug.

Note the RoPE row. Every new token believes it's at position 0, so the model loses
track of word order, yet the text stays fluent and on topic. Reading the output would
never catch it; the numbers do. The four planted bugs are now permanent tests
(`test_planted_bug_is_caught`). If someone weakens the comparison so a bug would slip
under the tolerance, those tests fail.

(The diagonal bug produces NaN because the first token can then see nothing at all.
A softmax over all −∞ is 0/0.)

## Performance

One decode step at increasing context length ([bench/step_latency.py](../bench/step_latency.py)):

| context | uncached step | cached step | speedup | KV cache |
|---|---|---|---|---|
| 16 | 52 ms | 29 ms | 1.8× | 0.4 MiB |
| 64 | 80 ms | 29 ms | 2.8× | 1.5 MiB |
| 256 | 248 ms | 30 ms | 8.3× | 6 MiB |
| 1024 | 1553 ms | 31 ms | 50× | 24 MiB |
| 2048 | 4891 ms | 33 ms | **147×** | 48 MiB |

End to end (16-token prompt, greedy): **33.7 tok/s** cached vs 6.6 uncached over 256
tokens (5.1×). Cached speed stays flat as the output grows (34.0 at 64 tokens).

Why only 1.8× at short contexts: Apple's matrix units multiply a 16-row block nearly
as fast as a 1-row one, because the cost of a step is dominated by *reading the
weights*, not arithmetic. Which brings us to the real limit.

### The memory-bandwidth floor

Every decode step must read every weight once: 1.84 GiB in float32. At the M4's
~120 GB/s memory bandwidth, that alone takes **~16 ms**, a ceiling of ~61 tok/s no
matter how clever the code. We're at ~29 ms, about 55% of that limit. The remaining
gap is per-step overhead: Python, 24 layers × ~10 small NumPy calls, and the
attention and normalization work.

So a better decode loop can at most double our speed. Reading fewer bytes per step
can do more, and that's what phase 6 does: INT8 weights are 4× smaller than float32,
and INT4 is 8× smaller.
