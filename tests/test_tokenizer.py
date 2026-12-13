"""Phase 2: the hand-written tokenizer must agree with the reference exactly.

The reference is Hugging Face's `tokenizers` (Rust), which is what the transformers
library uses for this model. It appears only here, as a referee.
"""

from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import unicodedata  # noqa: E402

from engine.tokenizer import Tokenizer, nfc_unicode9  # noqa: E402
from tokenizer_corpus import build_corpus  # noqa: E402

_COMPONENTS = {
    int(x, 16)
    for cp in range(0x110000)
    if (d := unicodedata.decomposition(chr(cp))) and not d.startswith("<")
    for x in d.split()
}

TOK_JSON = ROOT / "models" / "qwen2.5-0.5b-instruct" / "tokenizer.json"
pytestmark = pytest.mark.skipif(not TOK_JSON.exists(), reason="model not downloaded")


@pytest.fixture(scope="module")
def mine():
    return Tokenizer(TOK_JSON)


@pytest.fixture(scope="module")
def ref():
    tokenizers = pytest.importorskip("tokenizers")
    return tokenizers.Tokenizer.from_file(str(TOK_JSON))


def _fmt(s: str) -> str:
    return repr(s if len(s) < 120 else s[:120] + "…")


def test_corpus_10k_exact(mine, ref):
    corpus = build_corpus()
    failures: Counter[str] = Counter()
    examples: list[str] = []
    for cat, s in corpus:
        want = ref.encode(s, add_special_tokens=False).ids
        got = mine.encode(s)
        problem = None
        if got != want:
            k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            problem = (f"ids differ at {k}: mine {got[k:k+5]} {[mine.id_to_token(i) for i in got[k:k+5]]} "
                       f"vs ref {want[k:k+5]} {[ref.id_to_token(i) for i in want[k:k+5]]}")
        else:
            # Round trip: decoding must match the reference too, with and without specials.
            for skip in (False, True):
                if mine.decode(got, skip) != ref.decode(want, skip_special_tokens=skip):
                    problem = f"decode differs (skip_special_tokens={skip})"
        if problem:
            failures[cat] += 1
            if len(examples) < 10:
                examples.append(f"[{cat}] {_fmt(s)}\n    {problem}")
    assert not failures, f"{sum(failures.values())} / {len(corpus)} mismatches {dict(failures)}\n" + "\n".join(examples)


def test_corpus_is_lossless_where_it_should_be(mine):
    # Without added tokens in the way, byte-level BPE is lossless up to NFC:
    # decode(encode(s)) == NFC(s). This is the property that makes byte-level BPE
    # handle any input with no <unk> token.
    for cat, s in build_corpus():
        if cat != "special_tokens":
            assert mine.decode(mine.encode(s)) == nfc_unicode9(s), (cat, s)


def test_nfc_exhaustive_vs_reference(ref):
    # Every code point NFC can act on, in contexts that force reordering and composition:
    #   a + U+0334 (class 1) + c + U+0301 (class 230)   -> c must be sorted between them
    #   NFD(c), and NFD(c) followed by a mark           -> must recompose (or not) identically
    #   c + U+0301, U+0301 + c                          -> composition across c
    norm = ref.normalizer.normalize_str
    cases = 0
    failures = []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        c = chr(cp)
        d = unicodedata.decomposition(c)
        if not (unicodedata.combining(c) or (d and not d.startswith("<")) or cp in _COMPONENTS):
            continue
        nfd = unicodedata.normalize("NFD", c)
        for s in ("a̴" + c + "́", c, nfd, nfd + "̣", c + "́", "́" + c, "e" + c + "́"):
            cases += 1
            if nfc_unicode9(s) != norm(s):
                failures.append(f"U+{cp:04X} {s.encode('unicode_escape').decode()}")
    assert cases > 10_000
    assert not failures, f"{len(failures)} / {cases}: " + ", ".join(failures[:10])


def test_decode_arbitrary_ids(mine, ref):
    # Random id sequences often split a multi-byte character, so this exercises
    # invalid-UTF-8 handling (U+FFFD replacement), which normal round trips never reach.
    rng = random.Random(0)
    n = mine.vocab_size
    for _ in range(2000):
        ids = [rng.randrange(n) for _ in range(rng.randint(1, 20))]
        for skip in (False, True):
            assert mine.decode(ids, skip) == ref.decode(ids, skip_special_tokens=skip), ids


def test_vocab_matches(mine, ref):
    assert mine.vocab_size == ref.get_vocab_size(with_added_tokens=True) == 151665
    for i in range(mine.vocab_size):
        assert mine.id_to_token(i) == ref.id_to_token(i), i


def test_bench_prompt_ids(mine):
    sys.path.insert(0, str(ROOT / "bench"))
    from bench import PROMPT_IDS

    s = "<|im_start|>user\nExplain how a CPU cache works.<|im_end|>\n<|im_start|>assistant\n"
    assert mine.encode(s) == PROMPT_IDS
