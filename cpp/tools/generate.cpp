// Answers a prompt, printing the text as it is generated. Run without arguments for usage.
#include "model.h"
#include "sampling.h"
#include "tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

namespace {

constexpr const char* kUsage =
    "usage: generate <model-dir> <prompt> [options]\n"
    "  --system TEXT             system message\n"
    "  --max-new-tokens N        default 200\n"
    "  --seed N                  same seed, same text (default 0)\n"
    "  --greedy                  always take the most likely token\n"
    "  --temperature X  --top-k N  --top-p X  --repetition-penalty X\n"
    "                            default to the model's generation_config.json\n"
    "  --threads N\n";

// Like std::stod and std::stoll, but the whole argument has to be a number.
template <class F>
auto number(const std::string& flag, const std::string& text, F parse) {
    try {
        std::size_t used = 0;
        const auto value = parse(text, &used);
        if (used == text.size()) return value;
    } catch (const std::logic_error&) {  // not a number, or out of range
    }
    throw std::runtime_error(flag + ": '" + text + "' is not a valid number");
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 3) {
        std::fputs(kUsage, stderr);
        return 2;
    }
    const std::string dir = argv[1], prompt = argv[2];
    GenerationConfig config = GenerationConfig::from_file(dir + "/generation_config.json");
    SamplingParams& params = config.sampling;
    std::string system = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
    long long max_new = 200, seed = 0, threads = 0;

    for (int i = 3; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--greedy") {
            params = SamplingParams{};
            params.temperature = 0;
            continue;
        }
        if (i + 1 == argc) throw std::runtime_error("unknown option, or missing value: " + flag);
        const std::string value = argv[++i];
        const auto real = [&] { return number(flag, value, [](const auto& s, auto* n) { return std::stod(s, n); }); };
        const auto integer = [&] { return number(flag, value, [](const auto& s, auto* n) { return std::stoll(s, n); }); };
        if (flag == "--system") system = value;
        else if (flag == "--max-new-tokens") max_new = integer();
        else if (flag == "--seed") seed = integer();
        else if (flag == "--threads") threads = integer();
        else if (flag == "--temperature") params.temperature = real();
        else if (flag == "--top-k") params.top_k = integer();
        else if (flag == "--top-p") params.top_p = real();
        else if (flag == "--repetition-penalty") params.repetition_penalty = real();
        else throw std::runtime_error("unknown option " + flag);
    }
    if (max_new < 1) throw std::runtime_error("--max-new-tokens must be at least 1");
    if (threads < 0 || threads > 256) throw std::runtime_error("--threads must be between 0 and 256");
    Sampler sampler(params, static_cast<std::uint64_t>(seed));  // checks the settings before the slow part

    const Tokenizer tok(dir + "/tokenizer.json");
    std::vector<std::int32_t> ids = tok.encode("<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n" + prompt +
                                               "<|im_end|>\n<|im_start|>assistant\n");
    Model model(dir, static_cast<int>(threads));
    const std::size_t limit = model.config().max_position_embeddings;
    if (ids.size() >= limit) throw std::runtime_error("the prompt is too long for this model");
    KVCache cache(model.config(), std::min(limit, ids.size() + static_cast<std::size_t>(max_new)));

    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto first = start;
    const std::size_t prompt_tokens = ids.size();
    TextStream stream(tok);
    std::size_t n = 0;  // tokens produced, a stop token included
    auto logits = model.forward(ids, cache, true);
    while (true) {
        const std::int32_t next = sampler(logits, ids);
        if (++n == 1) first = Clock::now();
        if (std::find(config.stop_ids.begin(), config.stop_ids.end(), next) != config.stop_ids.end()) break;
        std::fputs(stream.push(next).c_str(), stdout);
        std::fflush(stdout);
        ids.push_back(next);
        if (n == static_cast<std::size_t>(max_new) || cache.length() == cache.capacity()) break;
        logits = model.forward({next}, cache, true);
    }
    std::puts(stream.finish().c_str());

    const auto seconds = [](auto d) { return std::chrono::duration<double>(d).count(); };
    std::fprintf(stderr, "\n[%zu prompt tokens in %.0f ms, %zu new tokens", prompt_tokens, seconds(first - start) * 1e3, n);
    if (n > 1) std::fprintf(stderr, " at %.1f tok/s", static_cast<double>(n - 1) / seconds(Clock::now() - first));
    std::fputs("]\n", stderr);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
