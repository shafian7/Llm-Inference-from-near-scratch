// Measures speed and memory:  bench <model-dir> <label> [new-tokens] [threads]
//
// Prints one line of JSON with the same fields as bench/bench.py, for bench/results.jsonl.
#include "model.h"

#ifdef __APPLE__
#include <libproc.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>

namespace {

// The figure Activity Monitor shows.
double footprint_mib() {
#ifdef __APPLE__
    rusage_info_v0 info{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V0, reinterpret_cast<rusage_info_t*>(&info)) == 0)
        return static_cast<double>(info.ri_phys_footprint) / (1 << 20);
#endif
    return 0;
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 3 || argc > 5) {
        std::fprintf(stderr, "usage: %s <model-dir> <label> [new-tokens] [threads]\n", argv[0]);
        return 2;
    }
    const std::string label = argv[2];
    if (label.find_first_of("\"\\") != std::string::npos) throw std::runtime_error("label can't contain quotes or backslashes");
    const int new_tokens = argc > 3 ? std::atoi(argv[3]) : 64;
    if (new_tokens < 2) throw std::runtime_error("need at least 2 new tokens");

    using Clock = std::chrono::steady_clock;
    const auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    const auto t_load = Clock::now();
    Model model(argv[1], argc > 4 ? std::atoi(argv[4]) : 0);
    const double load = since(t_load);

    // "Explain how a CPU cache works." in the chat format, as in bench/bench.py.
    const std::vector<std::int32_t> prompt = {151644, 872, 198, 840, 20772, 1246, 264, 13940,
                                              6500, 4278, 13, 151645, 198, 151644, 77091, 198};
    double ttft = 0, decode = 0, memory = 0;
    for (const bool warmup : {true, false}) {
        KVCache cache(model.config(), prompt.size() + static_cast<std::size_t>(new_tokens));
        const auto t0 = Clock::now();
        auto logits = model.forward(prompt, cache, true);
        const auto pick = [&logits] {
            return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        };
        std::int32_t next = pick();
        ttft = since(t0);
        const auto t1 = Clock::now();
        for (int i = 1; i < (warmup ? 4 : new_tokens); ++i) {
            logits = model.forward({next}, cache, true);
            next = pick();
        }
        decode = since(t1);
        memory = footprint_mib();
    }

    char now[32];
    const std::time_t t = std::time(nullptr);
    std::strftime(now, sizeof now, "%Y-%m-%d %H:%M", std::localtime(&t));
    std::printf("{\"time\": \"%s\", \"label\": \"%s\", \"device\": \"cpu\", \"quant\": \"f32\", \"kv_cache\": true, "
                "\"threads\": %d, \"prompt_tokens\": %zu, \"new_tokens\": %d, \"load_s\": %.3f, \"rss_mib\": %.1f, "
                "\"ttft_ms\": %.1f, \"prefill_tok_s\": %.2f, \"decode_tok_s\": %.2f}\n",
                now, label.c_str(), model.threads(), prompt.size(), new_tokens, load, memory, ttft * 1e3,
                static_cast<double>(prompt.size()) / ttft, (new_tokens - 1) / decode);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
