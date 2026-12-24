// The keys and values of every token processed so far.
//
// A token's K and V depend only on that token and those before it, so they never change
// once computed. Storing them means each decode step only has to process the new token.
#pragma once

#include "config.h"

#include <vector>

class KVCache {
public:
    KVCache(const Qwen2Config& cfg, std::size_t capacity)
        : n_kv_(cfg.num_key_value_heads), d_(cfg.head_dim()), capacity_(capacity),
          keys_(cfg.num_hidden_layers * n_kv_ * capacity * d_), values_(keys_.size()) {}

    std::size_t length() const { return length_; }  // tokens stored = position of the next one
    std::size_t capacity() const { return capacity_; }
    std::size_t bytes() const { return (keys_.size() + values_.size()) * sizeof(float); }

    // Rows [position, head_dim] of one head, back to back, so scoring a query against its
    // whole past is a single matrix multiply.
    float* keys(std::size_t layer, std::size_t head) { return &keys_[offset(layer, head)]; }
    float* values(std::size_t layer, std::size_t head) { return &values_[offset(layer, head)]; }

    void advance(std::size_t tokens) { length_ += tokens; }

private:
    std::size_t offset(std::size_t layer, std::size_t head) const { return (layer * n_kv_ + head) * capacity_ * d_; }

    std::size_t n_kv_, d_, capacity_, length_ = 0;
    std::vector<float> keys_, values_;
};
