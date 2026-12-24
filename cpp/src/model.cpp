#include "model.h"

#include "kernels.h"
#include "safetensors.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

Model::Model(const std::string& dir, int threads)
    : cfg_(Qwen2Config::from_file(dir + "/config.json")), pool_(threads) {
    if (!cfg_.tie_word_embeddings) throw std::runtime_error("untied output embeddings are not supported");
    if (cfg_.hidden_size % cfg_.num_attention_heads != 0 || cfg_.num_attention_heads % cfg_.num_key_value_heads != 0 ||
        cfg_.head_dim() % 2 != 0)
        throw std::runtime_error("config.json: head counts and sizes don't divide evenly");

    const SafeTensorsFile st(dir + "/model.safetensors");
    // The kernels trust the sizes they're given, so check every shape before use.
    for (const auto& [name, shape] : cfg_.expected_shapes())
        if (st.info(name).shape != shape) throw std::runtime_error(name + ": shape doesn't match config.json");

    embed_ = st.load_f32("model.embed_tokens.weight");
    final_norm_ = st.load_f32("model.norm.weight");
    for (std::size_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        const auto get = [&st, p = "model.layers." + std::to_string(i) + "."](const char* name) {
            return st.load_f32(p + name + ".weight");
        };
        const auto bias = [&st, p = "model.layers." + std::to_string(i) + ".self_attn."](const char* name) {
            return st.load_f32(p + name + ".bias");
        };
        Layer l;
        l.in_norm = get("input_layernorm");
        l.wq = get("self_attn.q_proj");
        l.bq = bias("q_proj");
        l.wk = get("self_attn.k_proj");
        l.bk = bias("k_proj");
        l.wv = get("self_attn.v_proj");
        l.bv = bias("v_proj");
        l.wo = get("self_attn.o_proj");
        l.post_norm = get("post_attention_layernorm");
        l.w_gate = get("mlp.gate_proj");
        l.w_up = get("mlp.up_proj");
        l.w_down = get("mlp.down_proj");
        layers_.push_back(std::move(l));
    }
}

Model::Rope Model::rope(std::size_t start, std::size_t t) const {
    // Pair i turns by theta^(-2i/d) radians per token. Computed in double: at large
    // positions, float32 angles would lose the digits that matter.
    const std::size_t half = cfg_.head_dim() / 2;
    Rope r{std::vector<float>(t * half), std::vector<float>(t * half)};
    for (std::size_t row = 0; row < t; ++row) {
        for (std::size_t i = 0; i < half; ++i) {
            const double freq = std::pow(cfg_.rope_theta, -static_cast<double>(i) / static_cast<double>(half));
            const double angle = static_cast<double>(start + row) * freq;
            r.cos[row * half + i] = static_cast<float>(std::cos(angle));
            r.sin[row * half + i] = static_cast<float>(std::sin(angle));
        }
    }
    return r;
}

void Model::apply_rope(float* head, const Rope& r, std::size_t row) const {
    // Qwen2 pairs dimension i with i + d/2 ("rotate half"), not with its neighbour.
    const std::size_t half = cfg_.head_dim() / 2;
    const float* cos = &r.cos[row * half];
    const float* sin = &r.sin[row * half];
    for (std::size_t i = 0; i < half; ++i) {
        const float a = head[i], b = head[i + half];
        head[i] = a * cos[i] - b * sin[i];
        head[i + half] = b * cos[i] + a * sin[i];
    }
}

std::vector<float> Model::linear(const std::vector<float>& x, std::size_t t, const Weights& w, const Weights* b) {
    const std::size_t n = x.size() / t, rows = w.size() / n;
    std::vector<float> y(t * rows);
    // Each task computes a strip of outputs. The strip size doesn't depend on the number
    // of threads, so neither do the results, down to the last bit.
    constexpr std::size_t kStrip = 32;
    static_assert(kStrip % kRowBlock == 0);
    pool_.run((rows + kStrip - 1) / kStrip, [&](std::size_t task) {
        const std::size_t r = task * kStrip, count = std::min(kStrip, rows - r);
        matmul(x.data(), t, &w[r * n], count, n, &y[r], rows);
        if (b)
            for (std::size_t i = 0; i < t; ++i) add_scaled(&y[i * rows + r], 1.0f, &(*b)[r], count);
    });
    return y;
}

void Model::attention(std::size_t layer, const std::vector<float>& h, std::size_t t, const Rope& r, KVCache& cache,
                      std::vector<float>& x) {
    const Layer& l = layers_[layer];
    const std::size_t d = cfg_.head_dim(), n_q = cfg_.num_attention_heads, n_kv = cfg_.num_key_value_heads;
    const std::size_t group = n_q / n_kv;  // how many query heads share a KV head
    const std::size_t start = cache.length();

    std::vector<float> q = linear(h, t, l.wq, &l.bq);  // [T, n_q * d]
    const std::vector<float> k = linear(h, t, l.wk, &l.bk), v = linear(h, t, l.wv, &l.bv);  // [T, n_kv * d]

    // Append the new keys and values to the cache. Keys are stored already rotated: a
    // token's position never changes, so neither does its rotation.
    for (std::size_t i = 0; i < t; ++i) {
        for (std::size_t g = 0; g < n_kv; ++g) {
            float* key = cache.keys(layer, g) + (start + i) * d;
            std::copy_n(&k[(i * n_kv + g) * d], d, key);
            apply_rope(key, r, i);
            std::copy_n(&v[(i * n_kv + g) * d], d, cache.values(layer, g) + (start + i) * d);
        }
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    std::vector<float> out(q.size());  // [T, n_q * d]
    pool_.run(n_q, [&](std::size_t head) {
        const float* keys = cache.keys(layer, head / group);
        const float* values = cache.values(layer, head / group);
        std::vector<float> scores(start + t);
        for (std::size_t i = 0; i < t; ++i) {
            float* query = &q[(i * n_q + head) * d];
            apply_rope(query, r, i);
            // Causal: the token at position start + i sees everything up to and including
            // itself. Later scores are never computed, so there's no mask to apply.
            const std::size_t visible = start + i + 1;
            matmul(query, 1, keys, visible, d, scores.data(), visible);
            for (std::size_t j = 0; j < visible; ++j) scores[j] *= scale;
            softmax(scores.data(), visible);
            float* dst = &out[(i * n_q + head) * d];
            for (std::size_t j = 0; j < visible; ++j) add_scaled(dst, scores[j], values + j * d, d);
        }
    });
    add_scaled(x.data(), 1.0f, linear(out, t, l.wo).data(), x.size());
}

void Model::mlp(const Layer& l, const std::vector<float>& h, std::size_t t, std::vector<float>& x) {
    // SwiGLU: the gate decides how much of each "up" feature passes.
    std::vector<float> gate = linear(h, t, l.w_gate);
    const std::vector<float> up = linear(h, t, l.w_up);
    constexpr std::size_t kChunk = 1024;
    pool_.run((gate.size() + kChunk - 1) / kChunk, [&](std::size_t task) {
        const std::size_t end = std::min((task + 1) * kChunk, gate.size());
        for (std::size_t i = task * kChunk; i < end; ++i) gate[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
    });
    add_scaled(x.data(), 1.0f, linear(gate, t, l.w_down).data(), x.size());
}

std::vector<float> Model::forward(const std::vector<std::int32_t>& ids, KVCache& cache, bool last_only,
                                  std::vector<std::vector<float>>* hidden) {
    const std::size_t t = ids.size(), n = cfg_.hidden_size;
    if (t == 0) throw std::runtime_error("forward needs at least one token");
    if (cache.length() + t > cache.capacity())
        throw std::runtime_error("KV cache full: " + std::to_string(cache.length()) + " + " + std::to_string(t) +
                                 " tokens > " + std::to_string(cache.capacity()));
    if (cache.length() + t > cfg_.max_position_embeddings)
        throw std::runtime_error("sequence is longer than the model supports");

    std::vector<float> x(t * n);  // the residual stream
    for (std::size_t i = 0; i < t; ++i) {
        if (ids[i] < 0 || static_cast<std::size_t>(ids[i]) >= cfg_.vocab_size)
            throw std::runtime_error("token id " + std::to_string(ids[i]) + " is out of range");
        std::copy_n(&embed_[static_cast<std::size_t>(ids[i]) * n], n, &x[i * n]);
    }
    if (hidden) hidden->push_back(x);

    const Rope r = rope(cache.length(), t);
    const float eps = static_cast<float>(cfg_.rms_norm_eps);
    std::vector<float> h(x.size());
    const auto normalize = [&](const Weights& weight) {
        for (std::size_t i = 0; i < t; ++i) rms_norm(&x[i * n], weight.data(), n, eps, &h[i * n]);
    };
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const Layer& l = layers_[i];
        normalize(l.in_norm);
        attention(i, h, t, r, cache, x);
        normalize(l.post_norm);
        mlp(l, h, t, x);
        if (hidden) hidden->push_back(x);
    }
    cache.advance(t);  // only now: every layer needs the old length
    normalize(final_norm_);
    if (last_only) h.erase(h.begin(), h.end() - static_cast<std::ptrdiff_t>(n));
    return linear(h, last_only ? 1 : t, embed_);
}
