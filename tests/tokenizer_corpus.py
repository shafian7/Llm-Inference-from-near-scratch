"""Deterministic 10,000-string corpus for the tokenizer equality test.

Natural text alone is a weak test: it hits the common merges and rarely the edge
cases. So most categories are aimed at known tokenizer failure modes. Same seed,
same strings, every run.
"""

from __future__ import annotations

import random
import sysconfig
from pathlib import Path

SEED = 1234

MULTILINGUAL = [
    "The quick brown fox jumps over the lazy dog.",
    "我们今天学习如何从零开始构建推理引擎。",
    "東京は日本の首都です。カタカナとひらがな、漢字。",
    "한국어 문장은 띄어쓰기를 사용합니다.",
    "Привет, как дела? Всё хорошо!",
    "Η γρήγορη καφέ αλεπού πηδάει.",
    "مرحبا بالعالم، هذا نص عربي.",
    "שלום עולם, זה טקסט בעברית.",
    "नमस्ते दुनिया, यह हिंदी है।",
    "สวัสดีชาวโลก ภาษาไทยไม่มีช่องว่าง",
    "Tiếng Việt có nhiều dấu: ă â ê ô ơ ư đ.",
    "Zürich, Köln, Señor, façade, naïve, Øresund, Łódź.",
    "Emoji: 👩‍💻 🧑🏽‍🚀 🇯🇵 🏳️‍🌈 ❤️ 👍🏿 🤖",
    "Math: ∀x∈ℝ, ∑ᵢ xᵢ² ≤ ∞ ⇒ ∫₀¹ f(x) dx ≈ π/4",
    "Box ─│┌┐└┘ and arrows ← → ↑ ↓ and ™ © ® ° ±",
    "Fullwidth ＡＢＣ１２３！ and halfwidth ｱｲｳ",
    "Ligatures ﬁ ﬂ and compatibility chars ㎏ ℃ Ⅻ ½",
]

CONTRACTIONS = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'T", "'RE", "'Ve", "'LL", "'D", "’s", "'x"]

SPECIALS = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>",
    "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|file_sep|>",
]
NEAR_SPECIALS = ["<|im_end", "|im_end|>", "<|IM_END|>", "< |im_end|>", "<|im_start|", "<tool_call", "<<|im_end|>>", "<||>"]

WHITESPACE = [" ", "  ", "   ", "\t", "\n", "\n\n", "\r\n", "\r", " ", "　", " ", "​", "\x0b", "\x0c", " ", "\u0085", " \n", "\n "]

DIGITS = ["0123456789", "٠١٢٣٤٥٦٧٨٩", "０１２３４５６７８９", "²³¹⁰", "Ⅰ Ⅱ Ⅻ ↉", "①②③", "१२३"]

COMBINING = ["́", "̀", "̈", "̧", "̃", "⃝", "️", "‍"]


def _stdlib_lines() -> list[str]:
    root = Path(sysconfig.get_paths()["stdlib"])
    lines: list[str] = []
    for p in sorted(root.glob("*.py"))[:200]:
        try:
            lines.extend(p.read_text(encoding="utf-8").splitlines())
        except (UnicodeDecodeError, OSError):
            continue
    return lines or ["def f(x):\n    return x + 1  # fallback"]


def _words() -> list[str]:
    p = Path("/usr/share/dict/words")
    if p.exists():
        return p.read_text().split()
    return "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor".split()


def _rand_codepoint(rng: random.Random) -> str:
    # Weighted toward populated planes, never a surrogate (those aren't valid in UTF-8).
    lo, hi = rng.choice([(0x20, 0x7F), (0x80, 0x7FF), (0x800, 0xD7FF), (0xE000, 0xFFFD), (0x10000, 0x1FAFF), (0x20000, 0x2FFFF)])
    return chr(rng.randint(lo, hi))


def build_corpus() -> list[tuple[str, str]]:
    """Return 10,000 (category, string) pairs."""
    rng = random.Random(SEED)
    code, words = _stdlib_lines(), _words()
    out: list[tuple[str, str]] = []

    def add(cat: str, n: int, make) -> None:
        for _ in range(n):
            out.append((cat, make()))

    # Real source code: indentation runs, operators, docstrings, comments.
    def code_block():
        i = rng.randrange(len(code))
        return "\n".join(code[i : i + rng.randint(1, 12)])
    add("code", 2000, code_block)

    # Prose-like word salad with capitalization, punctuation, contractions.
    def prose():
        parts = []
        for _ in range(rng.randint(1, 25)):
            w = rng.choice(words)
            w = rng.choice([w, w.capitalize(), w.upper()])
            if rng.random() < 0.1:
                w += rng.choice(CONTRACTIONS)
            parts.append(w + rng.choice(["", "", "", ",", ".", "!", "?", ";", ":", "..."]))
        return " ".join(parts)
    add("prose", 1500, prose)

    def multilingual():
        return rng.choice(["", " ", "\n"]).join(rng.sample(MULTILINGUAL, rng.randint(1, 4)))
    add("multilingual", 1500, multilingual)

    add("random_unicode", 1000, lambda: "".join(_rand_codepoint(rng) for _ in range(rng.randint(1, 40))))

    # The \s+(?!\S) and \s*[\r\n]+ alternatives are where whitespace handling goes wrong.
    def whitespace():
        return "".join(rng.choice(WHITESPACE + ["a", "B", "1", ".", "word", "{", "}"]) for _ in range(rng.randint(1, 20)))
    add("whitespace", 1000, whitespace)

    # \p{N} matches ONE digit at a time, across scripts.
    def numbers():
        s = rng.choice(DIGITS)
        bits = [str(rng.randint(0, 10 ** rng.randint(1, 30))), "".join(rng.choices(s, k=rng.randint(1, 8))),
                f"{rng.uniform(-1e6, 1e6):.{rng.randint(0, 8)}f}", "v3.14.2", "1e-30", "0x7fff_ffff", "$1,234.56", "50%"]
        return rng.choice([" ", "", "\n", ", "]).join(rng.sample(bits, rng.randint(1, len(bits))))
    add("numbers", 800, numbers)

    # Added tokens must be split out on raw text, before normalization, longest match first.
    def specials():
        pool = SPECIALS * 2 + NEAR_SPECIALS + ["user", "assistant", "\n", " ", "hi", "é", "́", "<", "|", ">"]
        return "".join(rng.choice(pool) for _ in range(rng.randint(1, 12)))
    add("special_tokens", 800, specials)

    # NFC: decomposed accents, stacked marks, Hangul jamo, ZWJ sequences.
    def nfc():
        base = rng.choice(["e", "a", "o", "n", "c", "A", "Z", "ᄀ", "ᄒ", "1", " ", "<|im_end|>"])
        s = base + "".join(rng.choices(COMBINING, k=rng.randint(1, 4)))
        if rng.random() < 0.3:
            s += "각"  # Hangul jamo that NFC composes into 각
        return rng.choice(words) + s + rng.choice(words)
    add("nfc_combining", 700, nfc)

    # Random bytes viewed as Latin-1, so every byte value 0x00-0xFF appears, controls included.
    add("bytes_latin1", 700, lambda: bytes(rng.randrange(256) for _ in range(rng.randint(1, 50))).decode("latin-1"))

    assert len(out) == 10_000, len(out)
    return out
