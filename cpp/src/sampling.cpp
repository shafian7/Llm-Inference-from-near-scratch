#include "sampling.h"

#include "json.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <stdexcept>

void SamplingParams::validate() const {
    // Written so that NaN fails too.
    if (!(temperature >= 0) || std::isinf(temperature)) throw std::runtime_error("temperature must be 0 or more");
    if (top_k < 0) throw std::runtime_error("top-k must be 0 or more");
    if (!(top_p > 0 && top_p <= 1)) throw std::runtime_error("top-p must be above 0 and at most 1");
    if (!(repetition_penalty > 0) || std::isinf(repetition_penalty))
        throw std::runtime_error("repetition penalty must be above 0");
}

GenerationConfig GenerationConfig::from_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(path + ": cannot open");
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    const json::Value j = json::parse(text);

    GenerationConfig g;
    SamplingParams& s = g.sampling;
    if (const auto* v = j.find("temperature")) s.temperature = v->as_double();
    if (const auto* v = j.find("top_k"); v && !v->is_null()) s.top_k = v->as_int();
    if (const auto* v = j.find("top_p")) s.top_p = v->as_double();
    if (const auto* v = j.find("repetition_penalty")) s.repetition_penalty = v->as_double();
    const auto* sample = j.find("do_sample");
    if (!sample || !sample->as_bool()) s.temperature = 0;
    s.validate();

    for (const auto& id : j.at("eos_token_id").as_array()) g.stop_ids.push_back(static_cast<std::int32_t>(id.as_int()));
    return g;
}

std::vector<Candidate> candidates(const std::vector<float>& logits, const SamplingParams& params,
                                  const std::vector<std::int32_t>& seen) {
    std::vector<float> x = logits;

    // Repetition penalty, once per distinct id. Dividing a negative logit would make it
    // larger, so those are multiplied instead: both signs end up less likely.
    if (params.repetition_penalty != 1.0) {
        const auto penalty = static_cast<float>(params.repetition_penalty);
        std::vector<std::int32_t> ids = seen;
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        for (const auto id : ids) {
            if (id < 0 || static_cast<std::size_t>(id) >= x.size()) continue;
            float& v = x[static_cast<std::size_t>(id)];
            v = v < 0 ? v * penalty : v / penalty;
        }
    }

    const auto best = std::max_element(x.begin(), x.end());
    if (best == x.end() || !std::isfinite(*best)) throw std::runtime_error("no token has a finite logit");
    if (params.temperature == 0) return {{static_cast<std::int32_t>(best - x.begin()), 1.0}};
    const auto temperature = static_cast<float>(params.temperature);
    for (float& v : x) v /= temperature;
    const double max = *best;

    // Top-k: find the k-th largest value, then keep everything at least that large, which
    // includes ties. Tokens at -inf were ruled out by the caller and stay out.
    float threshold = std::numeric_limits<float>::lowest();
    const auto k = static_cast<std::size_t>(params.top_k);
    if (k > 0 && k < x.size()) {
        std::vector<float> values = x;
        const auto kth = values.begin() + static_cast<std::ptrdiff_t>(k - 1);
        std::nth_element(values.begin(), kth, values.end(), std::greater<>());
        threshold = std::max(threshold, *kth);
    }

    // Softmax over the survivors, in double: float32 sums over 152K terms drift.
    std::vector<Candidate> c;
    double total = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!(x[i] >= threshold)) continue;
        c.push_back({static_cast<std::int32_t>(i), std::exp(x[i] - max)});
        total += c.back().p;
    }

    // Top-p: take tokens from the most likely down, while the mass above the next one is
    // below p. So the token that crosses p is kept, and the first always is. A heap hands
    // them over in order without sorting the long tail that is never looked at.
    if (params.top_p < 1) {
        const auto less_likely = [](const Candidate& a, const Candidate& b) {
            return a.p != b.p ? a.p < b.p : a.id > b.id;
        };
        std::make_heap(c.begin(), c.end(), less_likely);
        std::vector<Candidate> kept;
        double mass = 0;
        // Tokens tied with the last one kept are kept as well: equals get equal treatment.
        while (!c.empty() && (mass < params.top_p * total || c.front().p == kept.back().p)) {
            std::pop_heap(c.begin(), c.end(), less_likely);
            kept.push_back(c.back());
            c.pop_back();
            mass += kept.back().p;
        }
        c = std::move(kept);
        total = mass;
    }
    for (Candidate& t : c) t.p /= total;
    return c;
}

std::int32_t draw(const std::vector<Candidate>& c, double u) {
    double sum = 0;
    for (const Candidate& t : c) {
        sum += t.p;
        if (u < sum) return t.id;
    }
    return c.back().id;  // rounding left the total a hair below u
}

Sampler::Sampler(const SamplingParams& params, std::uint64_t seed) : params_(params), rng_(seed) { params_.validate(); }

std::int32_t Sampler::operator()(const std::vector<float>& logits, const std::vector<std::int32_t>& seen) {
    const auto c = candidates(logits, params_, seen);
    if (c.size() == 1) return c.front().id;
    // 53 random bits make a double in [0, 1). The standard pins down mt19937_64 exactly but
    // not uniform_real_distribution, so doing this by hand keeps seeds portable.
    return draw(c, static_cast<double>(rng_() >> 11) * 0x1.0p-53);
}
