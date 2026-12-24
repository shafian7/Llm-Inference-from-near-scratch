# C++ port, stage 5: sampling and text generation

With this stage the C++ engine works on its own: text in, text out, no Python. What each
sampling step does and why the order matters is in the [phase 5 notes](phase5-sampling.md).

| file | job |
|---|---|
| [`sampling.cpp`](../cpp/src/sampling.cpp) | logits to a token |
| [`generate.cpp`](../cpp/tools/generate.cpp) | command-line tool: answer a prompt, streaming the text |

## What differs from the Python version

- **Top-p uses a heap.** Python sorts the top 1,024 tokens and falls back to a full sort if
  that isn't enough. Here the candidates go into a heap, which costs one pass over them, and
  come out most likely first until p is reached. The long tail is never sorted, and there is
  only one code path.
- **A different random generator.** Python uses NumPy's PCG64; here it is `mt19937_64` from the
  standard library. The same seed therefore gives different text in the two engines. The C++
  standard fixes that generator's output exactly, but not how `uniform_real_distribution` turns
  it into a fraction, so that step is done by hand to keep seeds portable.
- **Streaming holds back incomplete characters.** An emoji often spans several tokens. Python
  decodes the whole output again for every token. `TextStream` keeps only the bytes of an
  unfinished character and prints them once the rest arrives.

## Verification

[`tests/test_cpp_sampling.py`](../tests/test_cpp_sampling.py):

- On 2,880 cases with real logits, the set of possible tokens is identical to that of
  transformers' processors, with probabilities within 8.0e-7. As in phase 5, there is one
  deliberate difference: tokens exactly tied at the top-p cut are all kept.
- The same holds on awkward made-up logits: flat, peaked, full of ties, partly −inf.
- 200,000 draws fit the target distribution (chi-square, p = 0.45). Shifting them by one token
  fails the same check.
- The generator produces the value the C++ standard specifies for its 10,000th output.
- Streamed pieces join up to exactly the decoded text, on 3,000 random token sequences.
- `generate --greedy` gives the model's greedy answer to the official chat template.
- Seven planted bugs are each caught: top-p dropping the crossing token, two in the repetition
  penalty, top-k dropping ties, a draw that is off at the boundary, split characters in the
  stream, and a missing newline in the chat template.

## Cost per token

| settings | C++ | Python |
|---|---|---|
| greedy | 0.09 ms | 0.06 ms |
| the model's defaults (T 0.7, top-k 20, top-p 0.8, penalty 1.1) | 0.8 ms | 1.0 ms |
| T 1, top-p 0.9, no top-k | 1.2 ms | 3.2 ms |

A decode step takes about 24 ms, so sampling adds 3 to 5%. The Python figures are from the
phase 5 notes.
