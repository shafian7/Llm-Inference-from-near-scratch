// A small JSON parser: enough for safetensors headers, config.json and the
// tokenizer files. Parses the whole text into a tree of Values.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace json {

class Value;
using Array = std::vector<Value>;
// Members stay in file order. Lookup is linear, which suits the small objects we
// look things up in; large ones (the vocabulary) are iterated instead.
using Object = std::vector<std::pair<std::string, Value>>;

class Value {
public:
    // Integers are kept apart from doubles so that 64-bit file offsets stay exact.
    using Storage = std::variant<std::nullptr_t, bool, std::int64_t, double, std::string, Array, Object>;

    Value() : v_(nullptr) {}
    explicit Value(Storage v) : v_(std::move(v)) {}

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(v_); }

    // Each accessor throws std::runtime_error if the value has another type.
    bool as_bool() const;
    std::int64_t as_int() const;
    double as_double() const;  // also accepts an integer
    const std::string& as_string() const;
    const Array& as_array() const;
    const Object& as_object() const;

    const Value* find(std::string_view key) const;  // nullptr if absent
    const Value& at(std::string_view key) const;    // throws if absent

private:
    Storage v_;
};

// Throws std::runtime_error, giving the byte offset, on malformed input.
Value parse(std::string_view text);

}  // namespace json
