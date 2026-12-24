// Shows the model's most likely next tokens:  predict <model-dir> "The capital of France is"
#include "model.h"
#include "tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <numeric>

int main(int argc, char** argv) try {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <model-dir> <text>\n", argv[0]);
        return 2;
    }
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); };

    auto t0 = Clock::now();
    const Tokenizer tok(std::string(argv[1]) + "/tokenizer.json");
    Model model(argv[1]);
    const double load = seconds(t0);

    const auto ids = tok.encode(argv[2]);
    t0 = Clock::now();
    KVCache cache(model.config(), ids.size());
    const auto logits = model.forward(ids, cache, true);
    const double run = seconds(t0);

    std::vector<int> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 5, order.end(), [&logits](int a, int b) {
        return logits[static_cast<std::size_t>(a)] > logits[static_cast<std::size_t>(b)];
    });
    const double top = logits[static_cast<std::size_t>(order[0])];
    double sum = 0;
    for (const float l : logits) sum += std::exp(l - top);
    for (int i = 0; i < 5; ++i) {
        const int id = order[static_cast<std::size_t>(i)];
        std::printf("%5.1f%%  \"%s\"\n", 100 * std::exp(logits[static_cast<std::size_t>(id)] - top) / sum, tok.decode({id}).c_str());
    }
    std::printf("%zu tokens in %.0f ms (loaded in %.2f s)\n", ids.size(), run * 1e3, load);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
