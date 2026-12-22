"""C++ port, stage 2: the tokenizer must agree with the reference exactly.

The reference is Hugging Face's `tokenizers`, as in test_tokenizer.py. All the cases of
a test go through one process, using cpp/tests/tokenizer_harness.cpp.
"""

from __future__ import annotations

import random
import struct
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from engine.tokenizer import bytes_to_unicode  # noqa: E402
from tokenizer_corpus import build_corpus  # noqa: E402

TOK_JSON = ROOT / "models" / "qwen2.5-0.5b-instruct" / "tokenizer.json"
WIKI = ROOT / "data" / "wikitext-2" / "wikitext-2-raw" / "wiki.test.raw"
pytestmark = pytest.mark.skipif(not TOK_JSON.exists(), reason="model not downloaded")

ALL_CHARS = [chr(c) for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]


@pytest.fixture(scope="module")
def ref():
    return pytest.importorskip("tokenizers").Tokenizer.from_file(str(TOK_JSON))


def harness(build: Path, mode: str, inputs: list[bytes]) -> list[bytes]:
    stdin = b"".join(struct.pack("<I", len(x)) + x for x in inputs)
    r = subprocess.run([build / "tokenizer_harness", TOK_JSON, mode], input=stdin, capture_output=True, timeout=100)
    assert r.returncode == 0, r.stderr.decode()
    out, pos = [], 0
    while pos < len(r.stdout):
        (n,) = struct.unpack_from("<I", r.stdout, pos)
        out.append(r.stdout[pos + 4 : pos + 4 + n])
        pos += 4 + n
    assert len(out) == len(inputs)
    return out


def encode(build, texts: list[str]) -> list[list[int]]:
    return [np.frombuffer(b, "<i4").tolist() for b in harness(build, "encode", [t.encode() for t in texts])]


def ids_frame(ids) -> bytes:
    return np.asarray(ids, "<i4").tobytes()


def test_corpus_10k_exact(sanitized, ref):
    corpus = build_corpus()
    texts = [s for _, s in corpus]
    want = [ref.encode(s, add_special_tokens=False).ids for s in texts]
    got = encode(sanitized, texts)
    bad = [(cat, s.encode("unicode_escape")[:200], g, w) for (cat, s), g, w in zip(corpus, got, want) if g != w]
    assert not bad, f"{len(bad)} mismatches, first: {bad[0]}"
    for mode, skip in (("decode", False), ("decode_skip", True)):
        decoded = harness(sanitized, mode, [ids_frame(w) for w in want])
        assert [d.decode() for d in decoded] == [ref.decode(w, skip_special_tokens=skip) for w in want]


@pytest.mark.skipif(not WIKI.exists(), reason="WikiText-2 not downloaded")
def test_wikitext_exact(release, ref):
    text = WIKI.read_text(encoding="utf-8")
    got = encode(release, [text])[0]
    assert got == ref.encode(text, add_special_tokens=False).ids
    assert len(got) > 290_000


def test_pretokenizer_on_every_code_point(release, ref):
    """Chunk boundaries for each of the 1,112,064 characters, in contexts that tell
    letters, numbers, spaces and the rest apart, and that try it as a contraction."""
    contexts = ["a{}b\n", ".{}.\n", "a {}\n", "a'{}zz\n", "a'{}e\n", "a'l{}z\n"]
    blocks = [ALL_CHARS[i : i + 4096] for i in range(0, len(ALL_CHARS), 4096)]
    for ctx in contexts:
        texts = ["".join(ctx.format(c) for c in block) for block in blocks]
        got = harness(release, "chunks", [t.encode() for t in texts])
        for text, g in zip(texts, got):
            want = [end for _, (_, end) in ref.pre_tokenizer.pre_tokenize_str(text)]
            ends = np.frombuffer(g, "<u4").tolist()
            if ends != want:
                at = min(set(ends) ^ set(want))
                pytest.fail(f"context {ctx!r}: boundaries differ near {ascii(text[max(0, at - 6):at + 6])}")


def test_nfc_exhaustive(release, ref):
    """Every character NFC can act on, in contexts that force reordering and composition."""
    parts = {int(x, 16) for c in ALL_CHARS if (d := unicodedata.decomposition(c)) and d[0] != "<" for x in d.split()}
    cases = []
    for c in ALL_CHARS:
        d = unicodedata.decomposition(c)
        if unicodedata.combining(c) or (d and d[0] != "<") or ord(c) in parts:
            nfd = unicodedata.normalize("NFD", c)
            cases += ["a\u0334" + c + "\u0301", c, nfd, nfd + "\u0323", c + "\u0301", "\u0301" + c, "e" + c + "\u0301"]
    # Longer pile-ups of marks, which no single-character case reaches.
    rng = random.Random(0)
    marks = [c for c in ALL_CHARS if unicodedata.combining(c)]
    for _ in range(20_000):
        cases.append("".join(rng.choice("aeoAO\u1100\u1161\uac00") + "".join(rng.choices(marks, k=rng.randint(0, 5)))
                             for _ in range(3)))
    got = harness(release, "nfc", [s.encode() for s in cases])
    norm = ref.normalizer.normalize_str
    bad = [ascii(s) for s, g in zip(cases, got) if g.decode() != norm(s)]
    assert len(cases) > 45_000 and not bad, f"{len(bad)} / {len(cases)}: {bad[:5]}"


def test_token_bytes_match_vocab(release, ref):
    n = ref.get_vocab_size(with_added_tokens=True)
    to_byte = {c: b for b, c in bytes_to_unicode().items()}
    got = harness(release, "token_bytes", [ids_frame([i]) for i in range(n)])
    first_added = ref.get_vocab_size(with_added_tokens=False)
    for i, g in enumerate(got):
        s = ref.id_to_token(i)
        assert g == (bytes(to_byte[c] for c in s) if i < first_added else s.encode()), i


def test_decode_random_ids(sanitized, ref):
    """Random ids split characters, so this exercises the U+FFFD replacement rules."""
    rng = random.Random(0)
    n = ref.get_vocab_size(with_added_tokens=True)
    seqs = [[rng.randrange(n) for _ in range(rng.randint(1, 20))] for _ in range(5000)]
    # Ids 0..255 are the single bytes: nearly every sequence of them is broken UTF-8.
    seqs += [[rng.randrange(256) for _ in range(rng.randint(1, 12))] for _ in range(20_000)]
    got = harness(sanitized, "decode", [ids_frame(s) for s in seqs])
    for s, g in zip(seqs, got):
        assert g.decode() == ref.decode(s, skip_special_tokens=False), s


def test_broken_utf8_input_reads_as_replacement_characters(sanitized):
    rng = random.Random(0)
    pieces = [bytes([b]) for b in (0x61, 0x80, 0xBF, 0xC0, 0xC2, 0xE0, 0xED, 0xF0, 0xF4, 0xF5, 0xFF, 0x90, 0xA0)]
    raw = [b"".join(rng.choices(pieces, k=rng.randint(1, 10))) for _ in range(5000)]
    clean = [r.decode("utf-8", errors="replace").encode() for r in raw]
    assert harness(sanitized, "encode", raw) == harness(sanitized, "encode", clean)


def test_long_and_empty_inputs(sanitized, ref):
    # The 200,000-letter word is a single chunk: a merge loop that rescans it would be quadratic.
    texts = ["", "ab" * 100_000, " " * 5000 + "x", "\n" * 5000, "\u0301" * 5000, "<|im_end|>" * 2000, "<|im_end" * 500]
    assert encode(sanitized, texts) == [ref.encode(t, add_special_tokens=False).ids for t in texts]


@pytest.mark.parametrize("old,new", [(b"{N}| ?[^", b"{N}{1,3}| ?[^"), (b'"NFC"', b'"NFD"'), (b'"lstrip":false', b'"lstrip":true')])
def test_refuses_a_tokenizer_it_does_not_implement(release, tmp_path, old, new):
    data = TOK_JSON.read_bytes()
    if old not in data:
        old, new = old.replace(b":", b": "), new.replace(b":", b": ")
    assert old in data
    (tmp_path / "tokenizer.json").write_bytes(data.replace(old, new, 1))
    r = subprocess.run([release / "tokenize", tmp_path, "hi"], capture_output=True, timeout=30)
    assert r.returncode == 1 and b"unsupported" in r.stderr, r.stderr
