// Runs matmul on cases from the Python tests. Per case, frames: [t, rows, n], x, W.
#include "frames.h"
#include "kernels.h"

int main() {
    std::string dims, x, w;
    while (read_frame(dims) && read_frame(x) && read_frame(w)) {
        const auto d = unpack<std::uint32_t>(dims);
        // Exactly sized heap buffers, so the sanitizers see any read past the end.
        const auto xs = unpack<float>(x), ws = unpack<float>(w);
        std::vector<float> y(std::size_t{d.at(0)} * d.at(1));
        matmul(xs.data(), d[0], ws.data(), d[1], d.at(2), y.data(), d[1]);
        write_frame(y.data(), y.size() * sizeof(float));
    }
}
