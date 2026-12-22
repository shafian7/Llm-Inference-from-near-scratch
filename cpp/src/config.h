// Model hyperparameters, read from the Hugging Face config.json.
#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

struct Qwen2Config {
    std::size_t vocab_size = 0;
    std::size_t hidden_size = 0;
    std::size_t intermediate_size = 0;
    std::size_t num_hidden_layers = 0;
    std::size_t num_attention_heads = 0;
    std::size_t num_key_value_heads = 0;
    std::size_t max_position_embeddings = 0;
    double rms_norm_eps = 0;
    double rope_theta = 0;
    bool tie_word_embeddings = false;

    std::size_t head_dim() const { return hidden_size / num_attention_heads; }
    // Grouped-query attention: K and V have fewer heads than Q.
    std::size_t kv_dim() const { return num_key_value_heads * head_dim(); }

    static Qwen2Config from_file(const std::string& path);

    // Every tensor this architecture needs, with the shape the config implies.
    // Linear weights are stored as [out_features, in_features].
    std::map<std::string, std::vector<std::size_t>> expected_shapes() const;
};
