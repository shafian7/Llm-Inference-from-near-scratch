#include "config.h"

#include "json.h"

#include <fstream>
#include <iterator>
#include <stdexcept>

Qwen2Config Qwen2Config::from_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(path + ": cannot open");
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    const json::Value j = json::parse(text);

    const auto size = [&j, &path](const char* key) {
        const std::int64_t n = j.at(key).as_int();
        if (n <= 0) throw std::runtime_error(path + ": " + key + " must be positive");
        return static_cast<std::size_t>(n);
    };
    Qwen2Config c;
    c.vocab_size = size("vocab_size");
    c.hidden_size = size("hidden_size");
    c.intermediate_size = size("intermediate_size");
    c.num_hidden_layers = size("num_hidden_layers");
    c.num_attention_heads = size("num_attention_heads");
    c.num_key_value_heads = size("num_key_value_heads");
    c.max_position_embeddings = size("max_position_embeddings");
    c.rms_norm_eps = j.at("rms_norm_eps").as_double();
    c.rope_theta = j.at("rope_theta").as_double();
    c.tie_word_embeddings = j.at("tie_word_embeddings").as_bool();
    return c;
}

std::map<std::string, std::vector<std::size_t>> Qwen2Config::expected_shapes() const {
    const std::size_t h = hidden_size, ffn = intermediate_size, kv = kv_dim();
    std::map<std::string, std::vector<std::size_t>> s;
    s["model.embed_tokens.weight"] = {vocab_size, h};
    s["model.norm.weight"] = {h};
    if (!tie_word_embeddings) s["lm_head.weight"] = {vocab_size, h};
    for (std::size_t n = 0; n < num_hidden_layers; ++n) {
        const std::string p = "model.layers." + std::to_string(n) + ".";
        s[p + "input_layernorm.weight"] = {h};
        s[p + "self_attn.q_proj.weight"] = {h, h};
        s[p + "self_attn.q_proj.bias"] = {h};
        s[p + "self_attn.k_proj.weight"] = {kv, h};
        s[p + "self_attn.k_proj.bias"] = {kv};
        s[p + "self_attn.v_proj.weight"] = {kv, h};
        s[p + "self_attn.v_proj.bias"] = {kv};
        s[p + "self_attn.o_proj.weight"] = {h, h};
        s[p + "post_attention_layernorm.weight"] = {h};
        s[p + "mlp.gate_proj.weight"] = {ffn, h};
        s[p + "mlp.up_proj.weight"] = {ffn, h};
        s[p + "mlp.down_proj.weight"] = {h, ffn};
    }
    return s;
}
