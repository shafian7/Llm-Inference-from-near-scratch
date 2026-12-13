# Phase 2: the tokenizer

Goal: turn text into the exact token ids the model was trained on, and back. "Almost
the same ids" isn't good enough. The model can't tell you its input is subtly off; it
just produces subtly worse text. So the test demands exact equality with the reference
tokenizer, on 10,000 strings built to be awkward.

Code: [engine/tokenizer.py](../engine/tokenizer.py). Everything is driven by
`tokenizer.json`, which describes the whole pipeline.

## The pipeline

```
"Hi <|im_end|>\n"
  │ 1. split out added tokens       ["Hi ", <|im_end|>, "\n"]
  │ 2. NFC-normalize each piece
  │ 3. regex pre-tokenize           ["Hi", " "]  …  ["\n"]
  │ 4. byte-level BPE per chunk     [13048, 220]  151645  [198]
  ▼
[13048, 220, 151645, 198]
```

### 1. Added tokens

There are 22 of them (ids 151643–151664): `<|endoftext|>`, `<|im_start|>`, `<|im_end|>`,
vision markers, `<tool_call>`, fill-in-the-middle markers. They're matched on the
**raw** text (`normalized: false`) before anything else, longest match first, and
mapped straight to their id. They're never BPE'd. That's why the text
`<|im_end|>` is one token, while `<|IM_END|>` becomes about 8 ordinary ones.

`special: true` only affects `decode(skip_special_tokens=True)`. Encoding splits out
all 22 either way.

### 2. NFC normalization

`é` can be one code point (U+00E9) or two (`e` + U+0301 combining acute). NFC picks the
composed form, so the two spellings tokenize the same. It also puts stacked combining
marks into a canonical order, sorted by each mark's "combining class" number. That
ordering is where the one remaining mismatch lives (see below).

### 3. Pre-tokenizer regex

```
(?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
```

It cuts text into chunks, and BPE merges never cross a chunk boundary. Reading the
alternatives in order:

| alternative | catches | example |
|---|---|---|
| `(?i:'s\|'t\|…)` | English contraction suffixes, any case | `don` `'t` |
| `[^\r\n\p{L}\p{N}]?\p{L}+` | a word, plus ONE leading non-letter (usually a space) | `" world"` |
| `\p{N}` | **one** digit at a time | `2026` → `2` `0` `2` `6` |
| ` ?[^\s\p{L}\p{N}]+[\r\n]*` | punctuation runs, optional leading space, trailing newlines | `"!\n"` |
| `\s*[\r\n]+` | newline runs | `"\n\n"` |
| `\s+(?!\S)` | whitespace, **except the last space before a word** | `"  It"` → `" "` `" It"` |
| `\s+` | whatever whitespace remains | |

Two of these choices matter a lot to the model:
- **Digits are split one at a time.** The model never sees `2026` as one token.
  Arithmetic is easier to learn when every number is built from the same 10 pieces.
- **`\s+(?!\S)` leaves one space for the next word.** `" It"` is a common, well-trained
  token, and `" "` + `"It"` would be a rare one. This is the alternative most
  hand-rolled tokenizers get wrong.

`\p{L}` (any letter) and `\p{N}` (any number) are Unicode classes that Python's
built-in `re` can't parse, so we use the `regex` package as the matcher. OpenAI's
original GPT-2 encoder did the same.

### 4. Byte-level BPE

Every chunk is encoded to UTF-8 bytes first. The 256 byte values are the base
vocabulary, so **any** input can be tokenized: there's no `<unk>`.

Vocab files are text, so each byte gets a printable stand-in character
(`bytes_to_unicode`): printable Latin-1 bytes map to themselves, and the other 68
(controls, space, …) map to U+0100 and up. So space is `Ġ` (U+0120 = 256+32) and
newline is `Ċ` (U+010A = 256+10). That's why vocab entries look like `Ġworld`.

Then BPE runs:

```
parts = list of single stand-in chars
repeat:
    among adjacent pairs, find the one with the lowest rank in merges.txt
    if none is in the table: stop
    merge every occurrence of that pair, left to right
```

The rank is the order the merge was learned in training (151,387 of them). Lower rank
means the pair was more frequent, so it's applied first. Results are cached per chunk,
because natural text repeats chunks constantly.

Decoding runs backwards: id → token string → stand-in chars → bytes. All the bytes are
joined **before** UTF-8 decoding, because one emoji often spans 2–3 tokens (`🤖` is
`ĠðŁ` `¤` `ĸ`). Invalid byte sequences become U+FFFD, matching the reference.

## Verification

[tests/test_tokenizer.py](../tests/test_tokenizer.py) against Hugging Face `tokenizers` (Rust):

| test | what it proves |
|---|---|
| 10,000-string corpus, exact ids + exact decode | see the categories below |
| exhaustive NFC, 29,876 cases | normalization matches on every code point NFC can touch |
| lossless round trip | `decode(encode(s)) == NFC(s)` for every non-special string |
| 2,000 random id sequences decode identically | broken UTF-8 → U+FFFD handled the same way |
| all 151,665 vocab entries match | id ↔ token tables are identical |
| bench prompt ids | the benchmark's hardcoded prompt is what we'd produce |

The corpus ([tests/tokenizer_corpus.py](../tests/tokenizer_corpus.py), seeded) is aimed at
known failure modes:

| category | n | aims at |
|---|---|---|
| code (Python stdlib lines) | 2000 | indentation runs, operators |
| prose (dictionary words) | 1500 | contractions in all cases, punctuation |
| multilingual | 1500 | CJK, Arabic, Thai, Devanagari, ZWJ emoji, flags |
| random code points | 1000 | rare scripts, astral planes |
| whitespace | 1000 | `\s+(?!\S)`, `\r\n`, NBSP, ideographic space, U+0085 |
| numbers | 800 | Arabic-Indic, fullwidth, superscript, Roman numerals |
| special tokens | 800 | adjacent specials, near-misses like `<\|im_end`, combining mark right after a special |
| NFC / combining | 700 | decomposed accents, stacked marks, Hangul jamo |
| raw bytes as Latin-1 | 700 | every byte value, control chars |

### Result: 10,000 / 10,000 exact, after fixing a Unicode version gap

The first run gave 9,999 / 10,000. The single mismatch was a string where combining
marks U+0599 (class 230) and U+1ACA (class 220) sit next to each other:

- Python's `unicodedata` uses **Unicode 16.0**. It knows U+1ACA, so NFC sorts the marks
  into ascending class order: `1ACA 0599`.
- The reference's normalizer uses **Unicode 9.0** tables (2016). To it, U+1ACA is
  unassigned, so class 0, so nothing is reordered: `0599 1ACA`.

Confirmed by probing: every combining mark from Unicode ≤ 9.0 agrees, and every one
added in 10.0 or later disagrees (64 marks). Neither side is "wrong". But Qwen was
trained on the reference's output, so the reference's behavior is the one to match.

A debugging lesson came out of it too. Copying the failing string from the terminal
swapped the two marks (terminals draw combining marks on top of each other), and the
"bug" vanished. Always pull a failing case by index, or as `\u` escapes, never by
copy-paste.

#### The fix: NFC as Unicode 9.0 sees it

To a 9.0 normalizer, any character added later is *unassigned*: combining class 0,
no decomposition, composes with nothing. A class-0 character that composes with
nothing is a **wall**. Reordering only happens within runs of nonzero-class marks,
and composition can't reach across a class-0 character. So:

```
NFC_9.0(A + wall + B) == NFC_9.0(A) + wall + NFC_9.0(B)
```

And inside A and B, Python's newer tables give the 9.0 answer. That's guaranteed
by Unicode's stability policy: an assigned character's combining class and
decomposition never change, and any new precomposed character made of old ones is
excluded from composition, so old text never newly composes.

So `nfc_unicode9()` in [engine/tokenizer.py](../engine/tokenizer.py) splits the text at
walls, runs Python's NFC on the pieces, and passes the walls through untouched.

Which characters are walls? Those added after 9.0 that NFC would otherwise act on:
nonzero combining class, a canonical decomposition, or part of one. Unicode publishes
each code point's version in [`data/unicode/DerivedAge.txt`](../data/unicode/DerivedAge.txt)
(16.0.0, matching Python's tables). [scripts/gen_unicode9_table.py](../scripts/gen_unicode9_table.py)
filters it down to **159 of the 26,826** post-9.0 code points and writes them to
[engine/_unicode9.py](../engine/_unicode9.py). The other 26,667 are plain class-0
characters that behave identically under both tables.

If Python's Unicode version ever changes, importing the tokenizer raises an error
until the table is regenerated from the matching `DerivedAge.txt`. Otherwise newly
added marks would silently slip through.

`test_nfc_exhaustive_vs_reference` checks every code point NFC can act on (29,876
cases, contexts built to force reordering and composition). Plain Python NFC disagrees
with the reference on 295 of them; `nfc_unicode9` on none.

## Throughput

| | tokens/s |
|---|---|
| this tokenizer, cold cache (pure Python) | ~700 K |
| this tokenizer, warm cache | ~1.7 M |
| reference, one string at a time (Rust) | ~1.3 M |
| reference, batched + multithreaded (Rust) | ~4.5 M |

Generation will run at tens of tokens per second, so tokenization will never be the
bottleneck. It stays pure Python.
