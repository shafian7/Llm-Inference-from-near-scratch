// Lets the Python tests run many cases through one process.
//
//   tokenizer_harness <tokenizer.json> <encode|decode|decode_skip|stream|token_bytes|nfc|chunks|bench>
//
// One frame in, one frame out (see frames.h).
// Text is UTF-8; ids and chunk end offsets are arrays of 32-bit integers.
#include "frames.h"
#include "tokenizer.h"
#include "unicode.h"

#include <chrono>
#include <exception>

int main(int argc, char** argv) try {
    if (argc != 3) return 2;
    const std::string mode = argv[2];
    const Tokenizer tok(argv[1]);
    std::string in;
    while (read_frame(in)) {
        if (mode == "encode") {
            const auto ids = tok.encode(in);
            write_frame(ids.data(), ids.size() * 4);
        } else if (mode == "decode" || mode == "decode_skip") {
            const auto s = tok.decode(unpack<Tokenizer::Id>(in), mode == "decode_skip");
            write_frame(s.data(), s.size());
        } else if (mode == "stream") {
            // The pieces of text a TextStream gives out, separated by U+0001.
            TextStream stream(tok);
            std::string s;
            for (const auto id : unpack<Tokenizer::Id>(in)) s += stream.push(id) + '\x01';
            s += stream.finish();
            write_frame(s.data(), s.size());
        } else if (mode == "token_bytes") {
            const auto& s = tok.token_bytes(unpack<Tokenizer::Id>(in).at(0));
            write_frame(s.data(), s.size());
        } else if (mode == "nfc") {
            const auto s = unicode::encode_utf8(unicode::nfc(unicode::decode_utf8(in)));
            write_frame(s.data(), s.size());
        } else if (mode == "chunks") {
            const auto s = unicode::decode_utf8(in);
            std::vector<std::uint32_t> ends;
            for (std::size_t pos = 0; pos < s.size();) {
                pos = next_chunk(s, pos);
                ends.push_back(static_cast<std::uint32_t>(pos));
            }
            write_frame(ends.data(), ends.size() * 4);
        } else if (mode == "bench") {
            const auto t0 = std::chrono::steady_clock::now();
            const auto ids = tok.encode(in);
            const std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;
            std::printf("%zu tokens in %.3f s: %.2f M tokens/s\n", ids.size(), dt.count(),
                        static_cast<double>(ids.size()) / dt.count() / 1e6);
        } else {
            throw std::runtime_error("unknown mode " + mode);
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
