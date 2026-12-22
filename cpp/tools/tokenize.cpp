// Shows how text is tokenized:  tokenize <model-dir> "some text"
#include "tokenizer.h"

#include <cstdio>
#include <exception>

int main(int argc, char** argv) try {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <model-dir> <text>\n", argv[0]);
        return 2;
    }
    const Tokenizer tok(std::string(argv[1]) + "/tokenizer.json");
    const auto ids = tok.encode(argv[2]);
    for (const auto id : ids) {
        std::printf("%8d  ", id);
        // Escape control characters and pieces of multi-byte characters.
        for (const char c : tok.token_bytes(id)) {
            const auto b = static_cast<unsigned char>(c);
            if (b >= 0x20 && b < 0x7F) std::putchar(b);
            else std::printf("\\x%02x", b);
        }
        std::putchar('\n');
    }
    std::printf("%zu tokens, decoded: %s\n", ids.size(), tok.decode(ids).c_str());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
