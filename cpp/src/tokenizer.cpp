#include "tokenizer.h"

#include "json.h"
#include "unicode.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <queue>
#include <stdexcept>

using unicode::CharClass;

namespace {

// next_chunk() implements this pattern by hand, so refuse a file that has another one.
constexpr const char* kPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

std::uint64_t pair_key(Tokenizer::Id a, Tokenizer::Id b) {
    return static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32 | static_cast<std::uint32_t>(b);
}

// GPT-2's table: vocab files are text, so each byte is written as a printable character.
// Printable Latin-1 stands for itself; the other 68 bytes are U+0100 onwards, in order.
std::unordered_map<char32_t, char> stand_in_to_byte() {
    std::unordered_map<char32_t, char> m;
    char32_t next = 0x100;
    for (char32_t b = 0; b < 256; ++b) {
        const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        m[printable ? b : next++] = static_cast<char>(b);
    }
    return m;
}

bool is_newline(char32_t c) { return c == '\r' || c == '\n'; }

// Length of a contraction ('s, 't, 're, ...) at pos, any case, or 0.
std::size_t contraction(std::u32string_view s, std::size_t pos) {
    const auto lower = [&s](std::size_t i) -> char32_t {
        if (i >= s.size()) return 0;
        if (s[i] == 0x17F) return 's';  // U+017F, the old "long s", also folds to s
        return s[i] >= 'A' && s[i] <= 'Z' ? s[i] + 32 : s[i];
    };
    if (s[pos] != '\'') return 0;
    const char32_t a = lower(pos + 1), b = lower(pos + 2);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    return 0;
}

}  // namespace

std::size_t next_chunk(std::u32string_view s, std::size_t pos) {
    const std::size_t n = s.size();
    const auto cls = [&s](std::size_t i) { return unicode::char_class(s[i]); };
    const auto skip = [&](std::size_t i, CharClass c) {
        while (i < n && cls(i) == c) ++i;
        return i;
    };

    // The pattern's alternatives, in order: the first that matches wins.
    if (const std::size_t len = contraction(s, pos)) return pos + len;

    const CharClass first = cls(pos);
    const bool letter_next = pos + 1 < n && cls(pos + 1) == CharClass::Letter;
    // [^\r\n\p{L}\p{N}]?\p{L}+   a word, with at most one leading non-letter
    if (first == CharClass::Letter) return skip(pos, CharClass::Letter);
    if (letter_next && first != CharClass::Number && !is_newline(s[pos])) return skip(pos + 1, CharClass::Letter);
    // \p{N}                      one digit at a time
    if (first == CharClass::Number) return pos + 1;
    //  ?[^\s\p{L}\p{N}]+[\r\n]*  punctuation, with trailing newlines
    const std::size_t punct = s[pos] == ' ' ? pos + 1 : pos;
    if (std::size_t end = skip(punct, CharClass::Other); end > punct) {
        while (end < n && is_newline(s[end])) ++end;
        return end;
    }
    // Only whitespace is left.
    const std::size_t end = skip(pos, CharClass::Space);
    // \s*[\r\n]+                 up to the last newline of the run
    for (std::size_t i = end; i > pos; --i)
        if (is_newline(s[i - 1])) return i;
    // \s+(?!\S)                  leave the last space for the word that follows
    if (end < n && end - pos > 1) return end - 1;
    // \s+
    return end;
}

Tokenizer::Tokenizer(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(path + ": cannot open");
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    const json::Value spec = json::parse(text);

    const auto require = [&path](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(path + ": unsupported " + what);
    };
    const json::Value& model = spec.at("model");
    require(model.at("type").as_string() == "BPE", "model type");
    require(spec.at("normalizer").at("type").as_string() == "NFC", "normalizer");
    const json::Value& split = spec.at("pre_tokenizer").at("pretokenizers").as_array().at(0);
    require(split.at("pattern").at("Regex").as_string() == kPattern, "pre-tokenizer pattern");

    // Vocabulary. Token strings are turned into the bytes they stand for once, here.
    const auto& vocab = model.at("vocab").as_object();
    const auto& added = spec.at("added_tokens").as_array();
    bytes_.resize(vocab.size() + added.size());
    std::vector<bool> seen(bytes_.size());
    const auto set_token = [&](std::int64_t id, std::string bytes) {
        require(id >= 0 && static_cast<std::size_t>(id) < bytes_.size() && !seen[static_cast<std::size_t>(id)],
                "token ids (expected 0..n-1, each once)");
        seen[static_cast<std::size_t>(id)] = true;
        bytes_[static_cast<std::size_t>(id)] = std::move(bytes);
        return static_cast<Id>(id);
    };
    const auto to_byte = stand_in_to_byte();
    std::unordered_map<std::string_view, Id> ids;  // views into spec, only needed while loading
    ids.reserve(vocab.size());
    for (const auto& [token, id] : vocab) {
        std::string raw;
        for (const char32_t c : unicode::decode_utf8(token)) {
            const auto it = to_byte.find(c);
            require(it != to_byte.end(), "character in vocabulary");
            raw.push_back(it->second);
        }
        ids.emplace(token, set_token(id.as_int(), std::move(raw)));
    }
    const auto id_of = [&](const std::string& token) {
        const auto it = ids.find(token);
        require(it != ids.end(), "merge or byte that is missing from the vocabulary");
        return it->second;
    };
    for (const auto& [c, b] : to_byte) {
        std::string s;
        unicode::append_utf8(s, c);
        byte_id_[static_cast<unsigned char>(b)] = id_of(s);
    }

    // Merges, "left right" in order of rank. Working on ids means that merging
    // during encoding never touches a string.
    const auto& merges = model.at("merges").as_array();
    merges_.reserve(merges.size());
    std::int32_t rank = 0;
    for (const auto& m : merges) {
        const std::string& pair = m.as_string();
        const std::size_t space = pair.find(' ');
        require(space != std::string::npos, "merge format");
        const std::string left = pair.substr(0, space), right = pair.substr(space + 1);
        merges_.emplace(pair_key(id_of(left), id_of(right)), Merge{rank++, id_of(left + right)});
    }

    for (const auto& t : added) {
        for (const char* option : {"normalized", "lstrip", "rstrip", "single_word"})
            require(!t.at(option).as_bool(), "added-token option");
        const std::string& content = t.at("content").as_string();
        require(!content.empty(), "empty added token");
        const Id id = set_token(t.at("id").as_int(), content);
        added_.emplace_back(content, id);
        if (t.at("special").as_bool()) special_.insert(id);
    }
    std::sort(added_.begin(), added_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
}

void Tokenizer::bpe(std::string_view chunk, std::vector<Id>& out) const {
    // The parts form a linked list over a flat array, so a merge is O(1), and a heap
    // yields the best pair: lowest rank first, then leftmost. O(n log n) overall, so a
    // very long run of letters stays cheap.
    struct Part { Id id; int prev, next; };
    struct Candidate {
        std::int32_t rank; int pos; Id left, right, result;
        bool operator>(const Candidate& o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; }
    };
    const int n = static_cast<int>(chunk.size());
    std::vector<Part> parts(chunk.size());
    for (int i = 0; i < n; ++i)
        parts[static_cast<std::size_t>(i)] = {byte_id_[static_cast<unsigned char>(chunk[static_cast<std::size_t>(i)])],
                                              i - 1, i + 1 < n ? i + 1 : -1};
    const auto at = [&parts](int i) -> Part& { return parts[static_cast<std::size_t>(i)]; };

    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> heap;
    const auto consider = [&](int i) {
        if (i < 0 || at(i).next < 0) return;
        const Id left = at(i).id, right = at(at(i).next).id;
        if (const auto it = merges_.find(pair_key(left, right)); it != merges_.end())
            heap.push({it->second.rank, i, left, right, it->second.result});
    };
    for (int i = 0; i + 1 < n; ++i) consider(i);

    while (!heap.empty()) {
        const Candidate c = heap.top();
        heap.pop();
        // Skip stale entries: an earlier merge may have changed either side.
        Part& p = at(c.pos);
        if (p.id != c.left || p.next < 0 || at(p.next).id != c.right) continue;
        Part& q = at(p.next);
        p.id = c.result;
        q.id = -1;  // dead
        p.next = q.next;
        if (p.next >= 0) at(p.next).prev = c.pos;
        consider(p.prev);
        consider(c.pos);
    }
    for (int i = n > 0 ? 0 : -1; i >= 0; i = at(i).next) out.push_back(at(i).id);
}

void Tokenizer::encode_plain(std::string_view text, std::vector<Id>& out) const {
    const std::u32string s = unicode::nfc(unicode::decode_utf8(text));
    for (std::size_t pos = 0; pos < s.size();) {
        const std::size_t end = next_chunk(s, pos);
        bpe(unicode::encode_utf8(std::u32string_view(s).substr(pos, end - pos)), out);
        pos = end;
    }
}

std::vector<Tokenizer::Id> Tokenizer::encode(std::string_view text) const {
    std::vector<Id> out;
    std::size_t plain = 0;  // start of the text not yet encoded
    for (std::size_t i = 0; i < text.size();) {
        const auto hit = std::find_if(added_.begin(), added_.end(), [&](const auto& t) {
            return text.compare(i, t.first.size(), t.first) == 0;
        });
        if (hit == added_.end()) { ++i; continue; }
        encode_plain(text.substr(plain, i - plain), out);
        out.push_back(hit->second);
        i += hit->first.size();
        plain = i;
    }
    encode_plain(text.substr(plain), out);
    return out;
}

const std::string& Tokenizer::token_bytes(Id id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= bytes_.size())
        throw std::runtime_error("no token with id " + std::to_string(id));
    return bytes_[static_cast<std::size_t>(id)];
}

std::string Tokenizer::decode(const std::vector<Id>& ids, bool skip_special) const {
    // Join all the bytes before reading them as UTF-8, because one character is often
    // split over several tokens.
    std::string raw;
    for (const Id id : ids)
        if (!skip_special || special_.count(id) == 0) raw += token_bytes(id);
    return unicode::encode_utf8(unicode::decode_utf8(raw));
}

std::string TextStream::push(Tokenizer::Id id) {
    pending_ += tok_.token_bytes(id);
    const std::size_t ready = pending_.size() - unicode::incomplete_suffix(pending_);
    const std::string text = unicode::encode_utf8(unicode::decode_utf8(std::string_view(pending_).substr(0, ready)));
    pending_.erase(0, ready);
    return text;
}

std::string TextStream::finish() {
    const std::string text = unicode::encode_utf8(unicode::decode_utf8(pending_));
    pending_.clear();
    return text;
}
