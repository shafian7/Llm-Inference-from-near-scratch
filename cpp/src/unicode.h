// UTF-8 conversion, character classes and NFC normalization.
#pragma once

#include "unicode_tables.h"

#include <string>
#include <string_view>

namespace unicode {

// Invalid sequences become U+FFFD, one per maximal broken piece, as Python's
// errors="replace" and Rust's from_utf8_lossy do.
std::u32string decode_utf8(std::string_view bytes);
// How many bytes at the end are the start of a character that more bytes could complete.
std::size_t incomplete_suffix(std::string_view bytes);

void append_utf8(std::string& out, char32_t c);
std::string encode_utf8(std::u32string_view text);

CharClass char_class(char32_t c);

// Canonical composition as Unicode 9.0 defines it, to match the reference tokenizer.
std::u32string nfc(std::u32string_view text);

}  // namespace unicode
