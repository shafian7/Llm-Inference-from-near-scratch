# Phase 5: sampling

Goal: pick each token by drawing from the model's distribution instead of taking the
argmax. Support temperature, top-k and top-p, with a seedable RNG, and verify against the
reference.

Code: [engine/sampling.py](../engine/sampling.py). The decode loop is `generate_cached`
in [engine/model.py](../engine/model.py), which takes a `pick=` function: argmax by
default, or a `Sampler`. Try it with [scripts/generate.py](../scripts/generate.py).

## From logits to a token

The model outputs 151,936 logits, one per vocabulary entry. Softmax turns them into
probabilities: `p_i = exp(z_i) / Σ exp(z_j)`. Greedy decoding takes the largest one.
Sampling reshapes the distribution in four steps and then draws from it. The order is the
reference's order, and **the order changes the result**:

| step | what it does | why |
|---|---|---|
| repetition penalty | every id already in the sequence (prompt included): positive logit ÷ 1.1, negative logit × 1.1 | discourages loops. Dividing a negative logit would move it *up*, toward 0, hence the sign split |
| temperature T | logits ÷ T | T < 1 sharpens, T > 1 flattens. T → 0 approaches argmax; T = 0 is treated as exactly greedy |
| top-k | keep the k largest logits, plus any tied with the k-th | hard cap on how many tokens can be picked |
| top-p (nucleus) | renormalise the survivors, keep the smallest top set whose mass reaches p | adaptive cap: 1 token when the model is sure, hundreds when it isn't |

Then **inverse-CDF sampling**: draw one uniform `u ∈ [0, 1)` from a seeded NumPy
`Generator` (PCG64), walk the cumulative probabilities, and stop at the first one that
exceeds `u`. Each token is hit with exactly its probability, because it owns a slice of
`[0, 1)` exactly that wide. The same seed gives the same stream of `u`, so it gives the
same text.

The model ships recommended settings in `generation_config.json`: T = 0.7, top-k = 20,
top-p = 0.8, repetition penalty 1.1. `SamplingParams.from_generation_config` reads them.

### Top-p's exact rule

Sort the probabilities in descending order. Keep a token if the probability mass
**strictly above it** is less than p. So the token that carries the running total past p
is kept, and the top token always is. With probabilities 0.5 / 0.3 / 0.15 / 0.05:

```
p = 0.4   keeps [0.5]              mass above 0.5 is 0 < 0.4; above 0.3 is 0.5, not < 0.4
p = 0.6   keeps [0.5, 0.3]         0.3 crosses 0.6, so it is kept
p = 0.9   keeps [0.5, 0.3, 0.15]
```

### Top-p after top-k sees renormalised probabilities

Top-p is measured on the distribution that top-k left, renormalised, not on the
original. With k = 20, the 20 survivors' probabilities are rescaled to sum to 1 *before*
top-p accumulates them. Computing top-p on the full-vocab probabilities and intersecting
with top-k is a common mistake. It's one of the planted bugs below, and it gives a
different token set in 264 of 1,536 test cases.

## How it's verified

There are two separate claims, and each needs its own kind of test.

### 1. The distribution: exact comparison with the reference

Shaping logits into a distribution is deterministic, so it can be compared exactly
against transformers' logits processors (`RepetitionPenaltyLogitsProcessor`,
`TemperatureLogitsWarper`, `TopKLogitsWarper`, `TopPLogitsWarper`), chained in the order
`generate()` builds them. The test grid is 4 temperatures × 4 top-k × 4 top-p × 3
penalties = 192 settings. They run on real logits at 15 positions of a prompt (2,880
cases), and on synthetic logits built to be awkward: nearly flat, exact ties, entries
already at −inf, vocabularies of 5 / 50 / 1,000.

Result: **the same token set in all 2,880 real cases, probabilities within 7.4e-7.**

#### Lesson repeated from phase 3: compare against float64

The first comparison showed probability gaps up to 1.9e-4, far too big for rounding in
a handful of operations. Measuring both sides against float64 truth:

| | max error vs float64 truth |
|---|---|
| reference, float32 softmax over 151,936 tokens | 1.9e-4 (its probabilities sum to 1.00024) |
| ours (float64 softmax over the survivors) | 1.7e-15 |

A float32 sum of 152K terms drifts. So, as in phase 3, the reference runs in float64.
The 7.4e-7 that remains comes from our temperature divide, which stays in float32.

#### Exact ties: a deliberate difference

Synthetic logits with exact ties exposed one real difference. Suppose top-p's cut falls
inside a group of equal probabilities, say 0.4 / 0.2 / 0.2 / 0.2 with p = 0.5. The
reference keeps whichever tied tokens its `torch.sort` happens to put first, and that
order is unspecified. I don't copy that. Our rule keeps **every token tied with the last
kept one**, the same rule the reference itself uses for top-k. The test compares against
the reference with that one adjustment, which makes no difference unless there is a tie
exactly at the cut. Real float32 logits essentially never tie near the top, and the 2,880
real cases match with no adjustment needed.

### 2. The draw: statistics, and seeds

A sampled token can't be compared bit-for-bit with the reference: it uses
`torch.multinomial` with its own RNG. So the draw is checked against what it promises:

- **Inverse CDF:** hand-picked `u` values at the edges of each slice
  (0.4999 → first token, 0.5 → second).
- **Frequencies:** 200,000 draws from a real next-token distribution (T = 1, top-k = 50),
  chi-square goodness of fit: χ² = 51.3 on 49 degrees of freedom, **p = 0.39**. The top
  token was expected 14.38% of the time and observed 14.30%.
- **The frequency test can fail:** an off-by-one sampler (always the next token in line)
  is rejected by the same check.
- **Seeds:** the same seed gives the same 40 tokens; different seeds give different
  text.
- **Greedy limits:** T = 0 and top-k = 1 reproduce phase 4's greedy output token for
  token.

### Would the distribution test catch a bug?

As in phase 4, I planted bugs and measured them. Each runs on 1,536 cases:

| planted bug | cases with a different token set | worst \|Δp\| |
|---|---|---|
| top-p drops the token that crosses p | 574 | 0.43 |
| temperature applied after top-k/top-p | 522 | 0.57 |
| top-p computed on full-vocab probabilities | 264 | 0.40 |
| repetition penalty divides negative logits too | **7** | 0.00 |

The tolerance is 1e-5: about 13× the noise, and thousands of times below every bug's
probability error.

The last row is the interesting one. A sign bug in the repetition penalty makes repeated
tokens with *negative* logits more likely, which is backwards. Yet it changes the
distribution in only 7 of 1,536 cases, because tokens with negative logits are almost
never in contention. It is caught, but only because the grid is large. A hand test
(`test_repetition_penalty_pushes_both_signs_down`) pins the sign directly.

## What it costs

The sampler runs once per token, on top of the ~30 ms forward pass:

| settings | ms / token |
|---|---|
| greedy (argmax) | 0.06 |
| generation_config (T 0.7, k 20, p 0.8, rep 1.1) | 1.0 |
| T 1, top-p 0.9, no top-k: full sort of 151,936 | 19.9 |
| same, sorting only the top 1,024 | **3.2** |

Top-k is cheap because `np.partition` finds the k-th largest in O(V), with no sort. Top-p
alone needs the survivors in order, and a full sort of 151,936 floats adds 60% to a
decode step. But the nucleus is almost always small. So we partition out the top 1,024,
sort only those, and check that top-p's cut lands strictly inside them. If it does, the
answer is exact: everything kept outranks everything outside the head. If not, which
happens with very flat distributions (T 1.5, p 0.99), we fall back to the full sort.
The synthetic test runs with a head of 8 as well, so both paths are checked against the
reference.

End to end (16-token prompt, 64 new tokens): **32.6 tok/s sampled** vs 33.5 greedy.

## What sampling looks like

`scripts/generate.py "Write a haiku about rain."`:

```
--greedy    Raindrops dance on the ground, / A symphony of nature's music, / Peace and tranquility.
--seed 0    Whispers of the rain, / Downpour's gentle embrace, / Nature's symphony.
--seed 0    Whispers of the rain, / Downpour's gentle embrace, / Nature's symphony.   (same seed, same text)
--seed 1    Whispering rain, / Softly falling on the earth, / Nature's symphony.
--seed 2    Raindrops on leaves, / Whispering secrets of the night, / Nature's gentle symphony.
```

With the default settings, about half the steps (9 of 18 for seed 0) have **exactly one
candidate**: top-p at 0.8 leaves a single token, so there is no choice to make. The
choices happen where they matter: word choice and phrasing. That's also why the
benchmark's first 16 sampled tokens are identical to greedy.

Turn the filters off and raise the temperature (`--temperature 1.5 --top-k 0 --top-p 1`)
and every one of the 151,936 tokens is in play:

```
Microwave the sky softly fruits Drain timely fur-lo beasts Vintage memories lẽ tailcrire …
```

Each junk token is individually unlikely. But there are 150,000 of them, and together
the tail carries real probability mass. Truncating that tail is what top-k and top-p
are for.
