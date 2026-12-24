// Byte-level BPE tokenizer for Qwen2.5, driven by the model's tokenizer.json.
// docs/phase2-tokenizer.md explains the pipeline: added tokens, NFC, pre-tokenizer, BPE.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// End offset of the pre-tokenizer chunk that starts at pos. Requires pos < text.size().
std::size_t next_chunk(std::u32string_view text, std::size_t pos);

class Tokenizer {
public:
    using Id = std::int32_t;

    explicit Tokenizer(const std::string& tokenizer_json);  // throws std::runtime_error

    // text is UTF-8. Broken sequences are read as U+FFFD.
    std::vector<Id> encode(std::string_view text) const;

    // Always valid UTF-8: a character cut in half becomes U+FFFD.
    std::string decode(const std::vector<Id>& ids, bool skip_special = false) const;

    // The exact bytes a token stands for, which may be part of a character.
    const std::string& token_bytes(Id id) const;

    std::size_t vocab_size() const { return bytes_.size(); }

private:
    struct Merge { std::int32_t rank; Id result; };

    void encode_plain(std::string_view text, std::vector<Id>& out) const;
    void bpe(std::string_view chunk, std::vector<Id>& out) const;

    Id byte_id_[256] = {};
    std::unordered_map<std::uint64_t, Merge> merges_;        // (left id, right id) -> merge
    std::vector<std::string> bytes_;                         // by id
    std::vector<std::pair<std::string, Id>> added_;          // longest first
    std::unordered_set<Id> special_;
};

// Decodes tokens one at a time, for printing text as it is generated. A character can be
// split over several tokens, so its first bytes are held back until the rest arrive.
class TextStream {
public:
    explicit TextStream(const Tokenizer& tok) : tok_(tok) {}

    std::string push(Tokenizer::Id id);  // the text that is now complete, always valid UTF-8
    std::string finish();                // whatever is still held back

private:
    const Tokenizer& tok_;
    std::string pending_;
};
