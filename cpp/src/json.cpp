#include "json.h"

#include <cerrno>
#include <cstdlib>
#include <stdexcept>

namespace json {
namespace {

// The parser recurses once per nesting level, so bound the depth: a hostile file
// of "[[[[..." must produce an error, not a stack overflow.
constexpr int kMaxDepth = 128;

class Parser {
public:
    explicit Parser(std::string_view s) : s_(s) {}

    Value document() {
        Value v = value(0);
        skip_space();
        if (pos_ != s_.size()) fail("trailing characters");
        return v;
    }

private:
    std::string_view s_;
    std::size_t pos_ = 0;

    [[noreturn]] void fail(const char* what) const {
        throw std::runtime_error("JSON error at byte " + std::to_string(pos_) + ": " + what);
    }

    // '\0' at end of input. A real NUL byte is never valid JSON, so no ambiguity arises.
    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }

    void skip_space() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
            ++pos_;
        }
    }

    void expect(char c, const char* what) {
        if (peek() != c) fail(what);
        ++pos_;
    }

    void literal(std::string_view word) {
        if (s_.substr(pos_, word.size()) != word) fail("unknown literal");
        pos_ += word.size();
    }

    Value value(int depth) {
        if (depth > kMaxDepth) fail("nested too deeply");
        skip_space();
        switch (peek()) {
            case '{': return object(depth);
            case '[': return array(depth);
            case '"': return Value(string());
            case 't': literal("true"); return Value(true);
            case 'f': literal("false"); return Value(false);
            case 'n': literal("null"); return Value();
            default: return number();
        }
    }

    Value object(int depth) {
        ++pos_;
        Object out;
        skip_space();
        if (peek() == '}') { ++pos_; return Value(std::move(out)); }
        while (true) {
            skip_space();
            if (peek() != '"') fail("expected a string key");
            std::string key = string();
            skip_space();
            expect(':', "expected ':'");
            Value v = value(depth + 1);
            out.emplace_back(std::move(key), std::move(v));
            skip_space();
            if (peek() == ',') { ++pos_; continue; }
            expect('}', "expected ',' or '}'");
            return Value(std::move(out));
        }
    }

    Value array(int depth) {
        ++pos_;
        Array out;
        skip_space();
        if (peek() == ']') { ++pos_; return Value(std::move(out)); }
        while (true) {
            out.push_back(value(depth + 1));
            skip_space();
            if (peek() == ',') { ++pos_; continue; }
            expect(']', "expected ',' or ']'");
            return Value(std::move(out));
        }
    }

    static bool digit(char c) { return c >= '0' && c <= '9'; }

    void digits() {
        if (!digit(peek())) fail("expected a digit");
        while (digit(peek())) ++pos_;
    }

    Value number() {
        const std::size_t start = pos_;
        if (peek() == '-') ++pos_;
        if (peek() == '0') ++pos_;  // JSON forbids leading zeros
        else digits();
        bool integral = true;
        if (peek() == '.') { integral = false; ++pos_; digits(); }
        if (peek() == 'e' || peek() == 'E') {
            integral = false;
            ++pos_;
            if (peek() == '+' || peek() == '-') ++pos_;
            digits();
        }
        const std::string text(s_.substr(start, pos_ - start));
        if (integral) {
            errno = 0;
            const long long n = std::strtoll(text.c_str(), nullptr, 10);
            if (errno == ERANGE) fail("integer does not fit in 64 bits");
            return Value(static_cast<std::int64_t>(n));
        }
        return Value(std::strtod(text.c_str(), nullptr));
    }

    std::uint32_t hex4() {
        std::uint32_t x = 0;
        for (int i = 0; i < 4; ++i, ++pos_) {
            const char c = peek();
            x <<= 4;
            if (digit(c)) x |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') x |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') x |= static_cast<std::uint32_t>(c - 'A' + 10);
            else fail("bad \\u escape");
        }
        return x;
    }

    static void append_utf8(std::string& out, std::uint32_t cp) {
        const auto put = [&out](std::uint32_t b) { out.push_back(static_cast<char>(b)); };
        if (cp < 0x80) {
            put(cp);
        } else if (cp < 0x800) {
            put(0xC0 | (cp >> 6));
            put(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            put(0xE0 | (cp >> 12));
            put(0x80 | ((cp >> 6) & 0x3F));
            put(0x80 | (cp & 0x3F));
        } else {
            put(0xF0 | (cp >> 18));
            put(0x80 | ((cp >> 12) & 0x3F));
            put(0x80 | ((cp >> 6) & 0x3F));
            put(0x80 | (cp & 0x3F));
        }
    }

    // \uXXXX holds one UTF-16 unit, so characters above U+FFFF arrive as a
    // surrogate pair: two escapes that together make one code point.
    std::uint32_t unicode_escape() {
        const std::uint32_t hi = hex4();
        if (hi >= 0xDC00 && hi <= 0xDFFF) fail("unpaired surrogate");
        if (hi < 0xD800 || hi > 0xDBFF) return hi;
        if (s_.substr(pos_, 2) != "\\u") fail("unpaired surrogate");
        pos_ += 2;
        const std::uint32_t lo = hex4();
        if (lo < 0xDC00 || lo > 0xDFFF) fail("unpaired surrogate");
        return 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
    }

    std::string string() {
        ++pos_;
        std::string out;
        while (true) {
            if (pos_ >= s_.size()) fail("unterminated string");
            const char c = s_[pos_++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20) fail("raw control character in string");
            if (c != '\\') { out.push_back(c); continue; }
            const char e = peek();
            ++pos_;
            switch (e) {
                case '"': case '\\': case '/': out.push_back(e); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': append_utf8(out, unicode_escape()); break;
                default: fail("unknown escape");
            }
        }
    }
};

template <class T>
const T& get(const Value::Storage& v, const char* wanted) {
    if (const T* p = std::get_if<T>(&v)) return *p;
    throw std::runtime_error(std::string("JSON value is not ") + wanted);
}

}  // namespace

bool Value::as_bool() const { return get<bool>(v_, "a boolean"); }
std::int64_t Value::as_int() const { return get<std::int64_t>(v_, "an integer"); }
double Value::as_double() const {
    if (const auto* n = std::get_if<std::int64_t>(&v_)) return static_cast<double>(*n);
    return get<double>(v_, "a number");
}
const std::string& Value::as_string() const { return get<std::string>(v_, "a string"); }
const Array& Value::as_array() const { return get<Array>(v_, "an array"); }
const Object& Value::as_object() const { return get<Object>(v_, "an object"); }

const Value* Value::find(std::string_view key) const {
    for (const auto& [k, v] : as_object())
        if (k == key) return &v;
    return nullptr;
}

const Value& Value::at(std::string_view key) const {
    if (const Value* v = find(key)) return *v;
    throw std::runtime_error("JSON object has no key '" + std::string(key) + "'");
}

Value parse(std::string_view text) { return Parser(text).document(); }

}  // namespace json
