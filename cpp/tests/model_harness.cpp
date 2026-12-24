// Serves forward passes to the Python tests, so the model is loaded once.
//
//   model_harness <model-dir> [threads]
//
// Each request is two frames: a command and the token ids (int32). Replies, in float32:
//   logits     [T, vocab], from one call without cached tokens
//   chunks N   the same, but fed to the KV cache N tokens at a time
//   last       [vocab]
//   hidden     [layers + 1, T, hidden_size]
//   greedy N   N greedy steps with the KV cache, as int32 ids, stopping after an end token
//   overflow   feeds T tokens to a cache with room for T - 1
#include "frames.h"
#include "model.h"

#include <algorithm>
#include <cstdlib>
#include <exception>

int main(int argc, char** argv) try {
    if (argc != 2 && argc != 3) return 2;
    Model model(argv[1], argc == 3 ? std::atoi(argv[2]) : 0);
    std::string command, frame;
    while (read_frame(command) && read_frame(frame)) {
        const auto ids = unpack<std::int32_t>(frame);
        const std::size_t space = command.find(' ');
        const std::size_t n = space == std::string::npos ? 0 : std::stoul(command.substr(space));
        const std::string name = command.substr(0, space);
        KVCache cache(model.config(), name == "overflow" ? ids.size() - 1 : ids.size() + n);

        if (name == "hidden") {
            std::vector<std::vector<float>> hidden;
            model.forward(ids, cache, true, &hidden);
            std::vector<float> all;
            for (const auto& h : hidden) all.insert(all.end(), h.begin(), h.end());
            write_frame(all.data(), all.size() * sizeof(float));
        } else if (name == "greedy") {
            std::vector<std::int32_t> out;
            auto logits = model.forward(ids, cache, true);
            while (true) {
                out.push_back(static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin()));
                if (out.size() == n || out.back() == 151645 || out.back() == 151643) break;
                logits = model.forward({out.back()}, cache, true);
            }
            write_frame(out.data(), out.size() * sizeof(std::int32_t));
        } else if (name == "chunks") {
            std::vector<float> all;
            for (std::size_t i = 0; i < ids.size(); i += n) {
                const auto first = ids.begin() + static_cast<std::ptrdiff_t>(i);
                const auto last = ids.begin() + static_cast<std::ptrdiff_t>(std::min(i + n, ids.size()));
                const auto logits = model.forward({first, last}, cache, false);
                all.insert(all.end(), logits.begin(), logits.end());
            }
            write_frame(all.data(), all.size() * sizeof(float));
        } else {
            const auto logits = model.forward(ids, cache, name == "last");
            write_frame(logits.data(), logits.size() * sizeof(float));
        }
        std::fflush(stdout);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
