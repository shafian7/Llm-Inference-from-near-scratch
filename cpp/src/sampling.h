// Turning logits into a token. docs/phase5-sampling.md explains each step.
#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

struct SamplingParams {
    double temperature = 1.0;         // 0 = greedy
    std::int64_t top_k = 0;           // 0 = off
    double top_p = 1.0;               // 1 = off
    double repetition_penalty = 1.0;  // 1 = off

    void validate() const;  // throws std::runtime_error
};

// The model authors' recommended settings, from generation_config.json.
struct GenerationConfig {
    SamplingParams sampling;
    std::vector<std::int32_t> stop_ids;

    static GenerationConfig from_file(const std::string& path);
};

struct Candidate {
    std::int32_t id;
    double p;
};

// Every token that can be picked, with probabilities that add up to 1. The steps run in
// the reference's order: repetition penalty, temperature, top-k, top-p. With top-p on,
// the most likely token comes first. seen: all the ids so far, prompt included.
std::vector<Candidate> candidates(const std::vector<float>& logits, const SamplingParams& params,
                                  const std::vector<std::int32_t>& seen);

// The first token at which the running total of probabilities exceeds u, for u in [0, 1).
std::int32_t draw(const std::vector<Candidate>& c, double u);

class Sampler {
public:
    // The same seed, model and prompt give the same text.
    Sampler(const SamplingParams& params, std::uint64_t seed);

    std::int32_t operator()(const std::vector<float>& logits, const std::vector<std::int32_t>& seen);

private:
    SamplingParams params_;
    std::mt19937_64 rng_;
};
