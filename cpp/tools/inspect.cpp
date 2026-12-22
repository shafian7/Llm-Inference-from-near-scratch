// Lists the tensors in a safetensors file, or writes one tensor's bytes to stdout.
//
//   inspect <model-dir>                 list, and check shapes against config.json
//   inspect <file.safetensors>          list only
//   inspect <file.safetensors> --raw <tensor>   the bytes as stored
//   inspect <file.safetensors> --f32 <tensor>   the values widened to float32
#include "config.h"
#include "safetensors.h"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace {

void write_all(const void* data, std::size_t n) {
    if (std::fwrite(data, 1, n, stdout) != n || std::fflush(stdout) != 0)
        throw std::runtime_error("write to stdout failed");
}

std::string shape_str(const std::vector<std::size_t>& shape) {
    std::string s = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
    return s + "]";
}

void list(const SafeTensorsFile& st) {
    std::size_t params = 0, bytes = 0;
    for (const auto& [name, t] : st.tensors()) {
        std::printf("%-50s %-5s %-16s %12zu %12zu\n", name.c_str(), t.dtype.c_str(),
                    shape_str(t.shape).c_str(), t.begin, t.nbytes());
        params += t.numel();
        bytes += t.nbytes();
    }
    std::printf("%zu tensors, %zu parameters, %zu bytes\n", st.tensors().size(), params, bytes);
}

void check_shapes(const SafeTensorsFile& st, const Qwen2Config& cfg) {
    const auto expected = cfg.expected_shapes();
    for (const auto& [name, shape] : expected)
        if (st.info(name).shape != shape)
            throw std::runtime_error(name + ": shape " + shape_str(st.info(name).shape) +
                                     ", config implies " + shape_str(shape));
    if (st.tensors().size() != expected.size()) throw std::runtime_error("file has unexpected extra tensors");
    std::printf("all %zu shapes match config.json\n", expected.size());
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2 && argc != 4) {
        std::fprintf(stderr, "usage: %s <model-dir | file.safetensors> [--raw|--f32 <tensor>]\n", argv[0]);
        return 2;
    }
    const std::filesystem::path path = argv[1];
    const bool is_dir = std::filesystem::is_directory(path);
    const SafeTensorsFile st((is_dir ? path / "model.safetensors" : path).string());

    if (argc == 4) {
        const std::string mode = argv[2], name = argv[3];
        if (mode == "--raw") {
            write_all(st.raw(name), st.info(name).nbytes());
        } else if (mode == "--f32") {
            const auto values = st.load_f32(name);
            write_all(values.data(), values.size() * sizeof(float));
        } else {
            throw std::runtime_error("unknown option " + mode);
        }
        return 0;
    }
    list(st);
    if (is_dir) check_shapes(st, Qwen2Config::from_file((path / "config.json").string()));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
