// Runs the sampler for the Python tests. Requests are two frames, a command and its data:
//   logits      float32 array, kept for the commands below       (no reply)
//   seen        int32 ids, kept too                              (no reply)
//   candidates  [temperature, top_k, top_p, penalty] as doubles  -> int32 ids, then double probabilities
//   draws       the same four, a seed and a count, as doubles    -> int32 ids
//   draw        doubles: u, then the probabilities of ids 0, 1.. -> one int32 id
#include "frames.h"
#include "sampling.h"

#include <exception>

int main() try {
    std::vector<float> logits;
    std::vector<std::int32_t> seen;
    std::string command, frame;
    while (read_frame(command) && read_frame(frame)) {
        if (command == "logits") { logits = unpack<float>(frame); continue; }
        if (command == "seen") { seen = unpack<std::int32_t>(frame); continue; }
        const auto v = unpack<double>(frame);
        std::vector<std::int32_t> ids;
        if (command == "draw") {
            std::vector<Candidate> c;
            for (std::size_t i = 1; i < v.size(); ++i) c.push_back({static_cast<std::int32_t>(i - 1), v[i]});
            ids.push_back(draw(c, v.at(0)));
            write_frame(ids.data(), 4);
        } else {
            const SamplingParams params{v.at(0), static_cast<std::int64_t>(v.at(1)), v.at(2), v.at(3)};
            params.validate();
            if (command == "candidates") {
                std::vector<double> p;
                for (const auto& c : candidates(logits, params, seen)) { ids.push_back(c.id); p.push_back(c.p); }
                write_frame(ids.data(), ids.size() * sizeof(std::int32_t));
                write_frame(p.data(), p.size() * sizeof(double));
            } else {
                Sampler sampler(params, static_cast<std::uint64_t>(v.at(4)));
                for (int i = 0; i < v.at(5); ++i) ids.push_back(sampler(logits, seen));
                write_frame(ids.data(), ids.size() * sizeof(std::int32_t));
            }
        }
        std::fflush(stdout);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
