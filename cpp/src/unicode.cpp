#include "unicode.h"

#include <algorithm>
#include <unordered_map>
#include <vector>

namespace unicode {
namespace {

// Finds the range containing c in a sorted table, or nullptr.
template <class Range>
const Range* find_range(const Range* table, std::size_t n, char32_t c) {
    const Range* end = table + n;
    const Range* it = std::lower_bound(table, end, c, [](const Range& r, char32_t x) { return r.last < x; });
    return it != end && it->first <= c ? it : nullptr;
}

int combining_class(char32_t c) {
    if (c < 0x300) return 0;
    const auto* r = find_range(kCombiningRanges, kCombiningRangesSize, c);
    return r ? r->ccc : 0;
}

// Hangul syllables are laid out so regularly that Unicode defines their
// (de)composition by arithmetic instead of listing 11,172 table entries.
constexpr char32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161, kTBase = 0x11A7;
constexpr char32_t kLCount = 19, kVCount = 21, kTCount = 28, kSCount = kLCount * kVCount * kTCount;

void decompose(char32_t c, std::u32string& out) {
    if (c < 0xC0) { out.push_back(c); return; }
    if (c >= kSBase && c < kSBase + kSCount) {
        const char32_t s = c - kSBase;
        out.push_back(kLBase + s / (kVCount * kTCount));
        out.push_back(kVBase + s % (kVCount * kTCount) / kTCount);
        if (s % kTCount) out.push_back(kTBase + s % kTCount);
        return;
    }
    const auto* end = kDecompositions + kDecompositionsSize;
    const auto* d = std::lower_bound(kDecompositions, end, c,
                                     [](const Decomposition& x, char32_t y) { return x.composed < y; });
    if (d == end || d->composed != c) { out.push_back(c); return; }
    decompose(d->first, out);
    if (d->second) decompose(d->second, out);
}

std::uint64_t pair_key(char32_t a, char32_t b) { return static_cast<std::uint64_t>(a) << 32 | b; }

// The single character that a followed by b composes to, or 0.
char32_t compose(char32_t a, char32_t b) {
    if (a >= kLBase && a < kLBase + kLCount && b >= kVBase && b < kVBase + kVCount)
        return kSBase + ((a - kLBase) * kVCount + (b - kVBase)) * kTCount;
    if (a >= kSBase && a < kSBase + kSCount && (a - kSBase) % kTCount == 0 && b > kTBase && b < kTBase + kTCount)
        return a + (b - kTBase);
    static const auto pairs = [] {
        std::unordered_map<std::uint64_t, char32_t> m;
        for (std::size_t i = 0; i < kDecompositionsSize; ++i) {
            const Decomposition& d = kDecompositions[i];
            if (d.recompose) m.emplace(pair_key(d.first, d.second), d.composed);
        }
        return m;
    }();
    const auto it = pairs.find(pair_key(a, b));
    return it == pairs.end() ? 0 : it->second;
}

}  // namespace

namespace {

struct Sequence {
    char32_t c;          // U+FFFD if broken or cut short
    std::size_t length;  // bytes used
    bool cut_short;      // fine so far, but the text ended
};

// Reads the character that starts at i.
Sequence read_sequence(std::string_view s, std::size_t i) {
    const std::size_t start = i;
    const auto lead = static_cast<unsigned char>(s[i++]);
    if (lead < 0x80) return {lead, 1, false};
    // How many continuation bytes follow, and the range allowed for the first of them.
    // The narrowed ranges rule out overlong forms, surrogates and > U+10FFFF.
    int need;
    char32_t c;
    unsigned lo = 0x80, hi = 0xBF;
    if (lead >= 0xC2 && lead <= 0xDF) {
        need = 1; c = lead & 0x1Fu;
    } else if (lead >= 0xE0 && lead <= 0xEF) {
        need = 2; c = lead & 0x0Fu;
        if (lead == 0xE0) lo = 0xA0;
        if (lead == 0xED) hi = 0x9F;
    } else if (lead >= 0xF0 && lead <= 0xF4) {
        need = 3; c = lead & 0x07u;
        if (lead == 0xF0) lo = 0x90;
        if (lead == 0xF4) hi = 0x8F;
    } else {
        return {0xFFFD, 1, false};
    }
    for (; need > 0; --need, ++i) {
        if (i == s.size()) return {0xFFFD, i - start, true};
        const auto b = static_cast<unsigned char>(s[i]);
        if (b < lo || b > hi) return {0xFFFD, i - start, false};
        c = c << 6 | (b & 0x3Fu);
        lo = 0x80; hi = 0xBF;
    }
    return {c, i - start, false};
}

}  // namespace

std::u32string decode_utf8(std::string_view s) {
    std::u32string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size();) {
        const Sequence q = read_sequence(s, i);
        out.push_back(q.c);
        i += q.length;
    }
    return out;
}

std::size_t incomplete_suffix(std::string_view s) {
    for (std::size_t i = 0; i < s.size();) {
        const Sequence q = read_sequence(s, i);
        if (q.cut_short) return q.length;
        i += q.length;
    }
    return 0;
}

void append_utf8(std::string& out, char32_t c) {
    const auto put = [&out](char32_t b) { out.push_back(static_cast<char>(b)); };
    if (c < 0x80) {
        put(c);
    } else if (c < 0x800) {
        put(0xC0 | c >> 6);
        put(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        put(0xE0 | c >> 12);
        put(0x80 | (c >> 6 & 0x3F));
        put(0x80 | (c & 0x3F));
    } else {
        put(0xF0 | c >> 18);
        put(0x80 | (c >> 12 & 0x3F));
        put(0x80 | (c >> 6 & 0x3F));
        put(0x80 | (c & 0x3F));
    }
}

std::string encode_utf8(std::u32string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const char32_t c : text) append_utf8(out, c);
    return out;
}

CharClass char_class(char32_t c) {
    if (c < 0x80) {  // fast path for ASCII
        if ((c | 0x20) >= 'a' && (c | 0x20) <= 'z') return CharClass::Letter;
        if (c >= '0' && c <= '9') return CharClass::Number;
        return c == ' ' || (c >= '\t' && c <= '\r') ? CharClass::Space : CharClass::Other;
    }
    const auto* r = find_range(kClassRanges, kClassRangesSize, c);
    return r ? r->cls : CharClass::Other;
}

std::u32string nfc(std::u32string_view text) {
    // Nothing below U+0300 combines, so such text is already normalized.
    if (std::all_of(text.begin(), text.end(), [](char32_t c) { return c < 0x300; })) return std::u32string(text);

    // 1. Take every character fully apart.
    std::u32string s;
    s.reserve(text.size());
    for (const char32_t c : text) decompose(c, s);

    // 2. Put each run of combining marks in canonical order. The sort must be stable:
    //    marks of equal class interact visually, so their order carries meaning.
    std::vector<int> ccc(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) ccc[i] = combining_class(s[i]);
    for (std::size_t i = 0; i < s.size();) {
        if (ccc[i] == 0) { ++i; continue; }
        std::size_t end = i;
        std::vector<std::pair<int, char32_t>> run;
        while (end < s.size() && ccc[end] != 0) { run.emplace_back(ccc[end], s[end]); ++end; }
        std::stable_sort(run.begin(), run.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& [cls, c] : run) { ccc[i] = cls; s[i] = c; ++i; }
    }

    // 3. Recombine. A character may join the last starter (class 0) unless a mark kept in
    //    between has an equal or higher class, which blocks it.
    std::u32string out;
    out.reserve(s.size());
    std::size_t starter = std::u32string::npos;
    int last = 0;  // class of the most recent character kept after the starter
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (starter != std::u32string::npos) {
            const bool adjacent = out.size() == starter + 1;
            if (adjacent || (last != 0 && last < ccc[i])) {
                if (const char32_t c = compose(out[starter], s[i])) { out[starter] = c; continue; }
            }
        }
        if (ccc[i] == 0) starter = out.size();
        last = ccc[i];
        out.push_back(s[i]);
    }
    return out;
}

}  // namespace unicode
