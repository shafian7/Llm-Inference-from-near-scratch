# Phase 3: the naive forward pass

Goal: compute the model's output in plain NumPy float32, one function per piece of
the architecture, and prove the logits match a reference within 1e-3. No KV cache.
Every new token re-runs the whole sequence. Slow on purpose.

Code: [engine/model.py](../engine/model.py) (~200 lines including comments).

## The architecture

```
ids ─► embed ─► x                                      x: [T, 896]  the residual stream
                │
                ├─ 24 × decoder layer
                │     x = x + Attention(RMSNorm(x))      tokens exchange information
                │     x = x + MLP(RMSNorm(x))            each token processed independently
                │
                ├─ RMSNorm
                └─ x @ embed.T ─► logits                [T, 151936]
```

**Residual stream.** Each sublayer *adds* to `x` instead of replacing it. Every layer
reads the same running sum and writes a small update into it.

**RMSNorm.** `x / sqrt(mean(x²) + 1e-6) * weight`. It's LayerNorm without the mean
subtraction or bias. It's applied to the *input* of each sublayer ("pre-norm"), so the
residual stream itself is never normalized. That's why it can grow to ~1700 (see below).

**Attention** (per layer, T tokens):

1. Project: `q = x Wqᵀ + bq` → 14 heads × 64, `k` and `v` → 2 heads × 64.
2. **RoPE** rotates `q` and `k` by an angle that depends on token position. It's the
   only place position enters the model. `v` is not rotated.
3. **GQA:** query head `h` uses KV head `h // 7`, so 14 query heads share 2 KV heads.
4. `scores = q kᵀ / √64` → `[14, T, T]`.
5. **Causal mask:** set `scores[i, j] = -inf` for `j > i`, so a token can't see the future.
   The diagonal stays visible (a token attends to itself). Putting the mask one
   position off is the classic bug: the model still writes fluent text, just subtly
   wrong text.
6. `softmax(scores) @ v`, merge heads, then `o_proj`.

**MLP (SwiGLU):** `down( silu(gate(x)) * up(x) )`. The gate decides, per feature, how
much of `up(x)` passes through. 4864 hidden features, 5.4× the model width.

**Output:** the final hidden state times the transposed *embedding* matrix (tied
weights). The same 151936 × 896 table maps ids to vectors on the way in and
vectors to scores on the way out.

### RoPE: which convention

Each pair of dimensions is a 2D point rotated by `position × frequency`. Pair *i*
uses frequency `θ^(−2i/64)` with θ = 1,000,000. The fast pairs track nearby word
order, the slow pairs long-range position. Since `q` and `k` are both rotated, the
dot product `q·k` depends only on their *relative* distance.

There are two incompatible ways to choose the pairs:

| convention | pairs dimension j with | used by |
|---|---|---|
| **rotate-half** | j + 32 | Qwen2, GPT-NeoX, HF Llama |
| interleaved | j ± 1 (2j, 2j+1) | original Meta Llama, GPT-J |

Qwen2 uses rotate-half: `x·cos + [−x₂, x₁]·sin`. Using the wrong one doesn't crash
anything. It quietly scrambles positional information.

### Things the activations show

- **Massive activations.** The residual stream's largest value is ~3 through layer 2,
  then jumps to **~830 at layer 3** and ~1700 by layer 6, where it stays until the
  last layers bring it back down. A handful of fixed channels carry these huge
  values; they're thought to act as "attention sinks". This matters for phase 6:
  quantizing *activations* naively would clip these.
- **Big Q/K biases.** Layer 0's queries reach ±80 and keys ±130, because of the biases
  noted in phase 1. Large attention scores make the softmax very sensitive to small
  errors, which is the next section's story.

## Verification, and three wrong turns along the way

[tests/test_model.py](../tests/test_model.py) checks three prompts (1, 16 and 100 tokens) against
Hugging Face `transformers` (eager attention, forward() only, never generate()):

| test | criterion |
|---|---|
| logits, every position | max \|Δ\| < 1e-3 vs float64 reference |
| residual stream after each layer | relative diff < 1e-4 (localizes bugs) |
| 32 greedy steps, 2 prompts | identical tokens |
| output dtype | float32 (guards against the leak below) |

### Wrong turn 1: comparing float32 to float32

The first run compared against transformers in float32 and failed at 1.0e-3 on the
100-token prompt. Layer by layer, the 1-token prompt matched to 2e-7 (float32
precision), and every longer prompt was 100× worse from layer 1 on. Position-dependent,
but not RoPE: computing RoPE angles in float32 like the reference changed nothing.

Cause: Qwen's big Q/K biases make attention scores large, and a softmax over large
scores amplifies tiny rounding differences. With one token the softmax output is
exactly 1 however the score is rounded, which is why that prompt matched perfectly.

The fix was to measure each side against float64 ground truth:

| prompt | ours (f32) vs truth | transformers (f32) vs truth | ours vs transformers |
|---|---|---|---|
| 1 token | 4.9e-5 | 3.2e-5 | 2.3e-5 |
| 16 tokens | 2.3e-4 | 3.2e-4 | 2.9e-4 |
| 100 tokens | 3.9e-4 | **9.5e-4** | **1.06e-3** |

The reference's own float32 error nearly fills the budget, so float32 vs float32
measures the *sum* of two rounding errors. **The test now uses the reference in
float64.** The 1e-3 budget then measures our error alone.

### Wrong turn 2: a silent float64 leak

A check that `last_only=True` reproduces the last row of the full logits failed by
**1e-15**, a difference only float64 can produce. The engine had been running in
float64 from the attention scores onward:

```python
scores = (q @ k.T) / np.sqrt(64)   # np.sqrt returns a NumPy float64 SCALAR
```

Under NumPy 2's type-promotion rules, a float32 array divided by a NumPy float64
scalar gives a float64 array. A plain Python float (`1.0 / 64**0.5`) doesn't promote.
The leak:
- made the engine look **more accurate** than it was (2.5e-4 against truth instead of 3.9e-4);
- made it **13× slower** (1.0 vs 13.5 tok/s), because every float64-activation ×
  float32-weight matmul first converted the whole weight matrix to float64.

The tests now assert the output dtype is float32.

### Wrong turn 3: expecting bit-identical results across shapes

Even in pure float32, `forward(ids, last_only=True)` differs from the last row of
`forward(ids)` by ~1e-6 relative. A `[1, 896] @ [896, V]` product and a
`[T, 896] @ [896, V]` product go through different BLAS kernels (matrix-vector vs
matrix-matrix) that sum in different orders. Floating-point addition isn't
associative, so different orders give different last digits.

**This matters for phase 4.** The KV cache will feed attention one row at a time
instead of the whole sequence. "Cached output is identical" has to mean identical
tokens and logits within a tight tolerance, not identical bits.

## Performance

| | |
|---|---|
| decode | **13.5 tok/s** |
| prefill (16-token prompt) | 313 tok/s, time to first token 51 ms |
| memory while generating | 2.57 GB (1.89 GB of it float32 weights) |

NumPy uses Apple Accelerate here, which drives the M4's matrix units: a
`[64, 896] @ [896, 4864]` multiply runs at about 1 TFLOP/s.

Why decode is slow: without a cache, generating token *n* re-runs the entire model
over all *n* previous tokens. Each step's cost grows with sequence length, so the
total for a sequence grows quadratically. Yet the only new information at each step
is one token. Phase 4 stores each layer's K and V so each step processes just that
one token.
