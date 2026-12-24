// The Qwen2 forward pass in float32. docs/phase3-forward-pass.md walks through the
// architecture.
#pragma once

#include "config.h"
#include "kv_cache.h"
#include "thread_pool.h"

#include <cstdint>
#include <string>
#include <vector>

class Model {
public:
    // threads: 0 picks a good number for this machine. Throws std::runtime_error.
    explicit Model(const std::string& model_dir, int threads = 0);

    const Qwen2Config& config() const { return cfg_; }

    int threads() const { return pool_.size(); }

    // Processes T new tokens, which follow the cache.length() tokens already in the cache,
    // and adds them to it. Prefill is one call with the prompt; each decode step is one
    // call with one token. To run without a cache, pass an empty one with the whole sequence.
    //
    // Returns logits [T, vocab_size], or [1, vocab_size] for the last token if last_only.
    // If hidden is given, the residual stream [T, hidden_size] is appended to it after
    // the embedding and after each layer, for comparing against a reference.
    std::vector<float> forward(const std::vector<std::int32_t>& ids, KVCache& cache, bool last_only,
                               std::vector<std::vector<float>>* hidden = nullptr);

private:
    using Weights = std::vector<float>;  // [out_features, in_features]

    struct Layer {
        Weights in_norm, wq, bq, wk, bk, wv, bv, wo;
        Weights post_norm, w_gate, w_up, w_down;
    };

    // Rotation angles for T positions: cos and sin, each [T, head_dim / 2].
    struct Rope { std::vector<float> cos, sin; };
    Rope rope(std::size_t start, std::size_t t) const;
    void apply_rope(float* head, const Rope& r, std::size_t i) const;

    // y = x * W^T + b, with b optional, split over the threads.
    std::vector<float> linear(const std::vector<float>& x, std::size_t t, const Weights& w, const Weights* b = nullptr);

    // Each takes the normalized input h [T, hidden_size] and adds its result to x.
    void attention(std::size_t layer, const std::vector<float>& h, std::size_t t, const Rope& r, KVCache& cache,
                   std::vector<float>& x);
    void mlp(const Layer& l, const std::vector<float>& h, std::size_t t, std::vector<float>& x);

    Qwen2Config cfg_;
    Weights embed_;  // [vocab_size, hidden_size], also the output layer
    Weights final_norm_;
    std::vector<Layer> layers_;
    ThreadPool pool_;
};
