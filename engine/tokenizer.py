"""A from-scratch byte-level BPE tokenizer for Qwen2.5, driven by the model's tokenizer.json.

Encoding a string goes through four stages:

    "Hi <|im_end|>\n"
      │ 1. split out added tokens (matched on raw text, longest match wins)
      ▼
    ["Hi ", <|im_end|>, "\n"]
      │ 2. NFC-normalize each plain-text piece (as Unicode 9.0 defines it, to match the reference)
      │ 3. pre-tokenize: a regex cuts text into chunks. BPE never merges across chunks
      ▼
    ["Hi", " "], [151645], ["\n"]
      │ 4. per chunk: UTF-8 bytes -> printable stand-in characters -> apply merges by rank -> look up ids
      ▼
    [13048, 220, 151645, 198]

Decoding runs the other way: ids -> token strings -> stand-in chars -> bytes -> UTF-8.
"""

from __future__ import annotations

import json
import unicodedata
from functools import lru_cache
from pathlib import Path

import regex  # only for \p{L} / \p{N} Unicode classes, which the stdlib `re` lacks

from engine import _unicode9

if unicodedata.unidata_version != _unicode9.UNIDATA_VERSION:
    raise RuntimeError(
        f"Python's Unicode tables are {unicodedata.unidata_version} but engine/_unicode9.py was built for "
        f"{_unicode9.UNIDATA_VERSION}. Download the matching DerivedAge.txt and rerun scripts/gen_unicode9_table.py."
    )

# Characters newer than Unicode 9.0 that NFC would act on. The reference normalizer
# predates them and treats them as unassigned: class 0, never decomposed, never composed.
# Such a character is a wall that nothing reorders or composes across.
_NEWER_THAN_9 = regex.compile(
    "([" + "".join(f"{regex.escape(chr(a))}-{regex.escape(chr(b))}" for a, b in _unicode9.RANGES) + "])"
)


def nfc_unicode9(text: str) -> str:
    """NFC as a Unicode 9.0 normalizer computes it, using Python's newer tables.

    Split at the walls, NFC each piece with Python's tables (properties of characters
    assigned by 9.0 never change, by Unicode's stability policy), and pass the walls through.
    """
    if not _NEWER_THAN_9.search(text):
        return unicodedata.normalize("NFC", text)
    parts = _NEWER_THAN_9.split(text)  # odd indices are the captured walls
    return "".join(p if i % 2 else unicodedata.normalize("NFC", p) for i, p in enumerate(parts))


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte -> printable-character table.

    BPE vocabularies are stored as strings, and a raw byte like 0x0A or 0x20 is awkward
    to store as a string (invisible, or ambiguous with the space used to separate merge
    pairs). So every byte gets a visible stand-in character. The 188 bytes that are
    already printable Latin-1 map to themselves; the other 68 (control chars, space,
    etc.) map to U+0100 and up, in byte order. That's why a leading space shows up as
    'Ġ' (U+0120 = 256 + 32) and a newline as 'Ċ' (U+010A = 256 + 10) in the vocab.
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    mapping = {b: chr(b) for b in printable}
    n = 0
    for b in range(256):
        if b not in mapping:
            mapping[b] = chr(256 + n)
            n += 1
    return mapping


class Tokenizer:
    def __init__(self, tokenizer_json: str | Path):
        spec = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))

        model = spec["model"]
        if model["type"] != "BPE":
            raise ValueError(f"expected a BPE model, got {model['type']}")
        if spec["normalizer"] != {"type": "NFC"}:
            raise ValueError(f"unsupported normalizer: {spec['normalizer']}")

        # --- vocab: token string <-> id -------------------------------------
        self.encoder: dict[str, int] = model["vocab"]
        self.decoder: dict[int, str] = {i: s for s, i in self.encoder.items()}

        # --- merges: ("a", "b") -> rank. Lower rank = learned earlier = applied first.
        merges = model["merges"]
        pairs = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in merges]
        self.ranks: dict[tuple[str, str], int] = {p: r for r, p in enumerate(pairs)}

        # --- pre-tokenizer regex, taken verbatim from the file ---------------
        split = spec["pre_tokenizer"]["pretokenizers"][0]
        assert split["type"] == "Split" and split["behavior"] == "Isolated"
        self.pattern = regex.compile(split["pattern"]["Regex"])

        # --- added tokens: matched before anything else ---------------------
        self.added: dict[str, int] = {}
        self.special_ids: set[int] = set()
        for t in spec["added_tokens"]:
            if t["normalized"] or t["lstrip"] or t["rstrip"] or t["single_word"]:
                raise ValueError(f"added-token options not implemented: {t}")
            self.added[t["content"]] = t["id"]
            self.decoder[t["id"]] = t["content"]
            if t["special"]:
                self.special_ids.add(t["id"])
        # Longest first, so the alternation behaves as leftmost-longest.
        alts = sorted(self.added, key=len, reverse=True)
        self.added_pattern = regex.compile("|".join(regex.escape(a) for a in alts))

        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {c: b for b, c in self.byte_encoder.items()}

        # Cache BPE results per chunk; natural text repeats chunks constantly.
        self._bpe = lru_cache(maxsize=1 << 16)(self._bpe_uncached)

    @property
    def vocab_size(self) -> int:
        return len(self.decoder)

    # --- stage 4: BPE on one pre-tokenized chunk -----------------------------

    def _bpe_uncached(self, chunk: str) -> tuple[int, ...]:
        """Apply merges to one chunk (already mapped to byte stand-in chars)."""
        parts = list(chunk)
        while len(parts) > 1:
            # Find the adjacent pair with the lowest merge rank.
            best_rank, best = None, None
            for pair in zip(parts, parts[1:]):
                r = self.ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best = r, pair
            if best is None:
                break  # nothing left to merge
            # Merge every occurrence, scanning left to right without overlap ("aaa" -> "aa","a").
            a, b = best
            merged, i = [], 0
            while i < len(parts):
                if i + 1 < len(parts) and parts[i] == a and parts[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        return tuple(self.encoder[p] for p in parts)

    # --- public API -----------------------------------------------------------

    def _encode_plain(self, text: str, out: list[int]) -> None:
        text = nfc_unicode9(text)  # stage 2
        pos = 0
        for m in self.pattern.finditer(text):  # stage 3 ("Isolated": gaps are chunks too)
            for chunk in (text[pos : m.start()], m.group()):
                if chunk:
                    mapped = "".join(self.byte_encoder[b] for b in chunk.encode("utf-8"))
                    out.extend(self._bpe(mapped))
            pos = m.end()
        if pos < len(text):
            tail = "".join(self.byte_encoder[b] for b in text[pos:].encode("utf-8"))
            out.extend(self._bpe(tail))

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        pos = 0
        for m in self.added_pattern.finditer(text):  # stage 1
            if m.start() > pos:
                self._encode_plain(text[pos : m.start()], out)
            out.append(self.added[m.group()])
            pos = m.end()
        if pos < len(text):
            self._encode_plain(text[pos:], out)
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        buf = bytearray()
        for i in ids:
            if skip_special_tokens and i in self.special_ids:
                continue
            tok = self.decoder[i]
            if i in self.added:
                # Added tokens are literal text, not byte stand-ins.
                buf += tok.encode("utf-8")
            else:
                buf += bytes(self.byte_decoder[c] for c in tok)
        # Decode the joined bytes once, so a character split across tokens reassembles.
        # Invalid sequences (e.g. a lone continuation byte) become U+FFFD.
        return buf.decode("utf-8", errors="replace")

    def id_to_token(self, i: int) -> str:
        return self.decoder[i]

    def token_to_id(self, s: str) -> int:
        return self.added.get(s, self.encoder.get(s))
