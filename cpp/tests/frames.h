// How the Python tests talk to the harnesses: stdin and stdout carry frames, each a
// u32 byte count followed by that many bytes.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

inline bool read_frame(std::string& out) {
    std::uint32_t n;
    if (std::fread(&n, 1, 4, stdin) != 4) return false;
    out.resize(n);
    if (std::fread(out.data(), 1, n, stdin) != n) throw std::runtime_error("truncated frame");
    return true;
}

inline void write_frame(const void* data, std::size_t bytes) {
    const auto n = static_cast<std::uint32_t>(bytes);
    std::fwrite(&n, 1, 4, stdout);
    std::fwrite(data, 1, bytes, stdout);
}

template <class T>
std::vector<T> unpack(const std::string& frame) {
    std::vector<T> v(frame.size() / sizeof(T));
    if (!v.empty()) std::memcpy(v.data(), frame.data(), v.size() * sizeof(T));
    return v;
}
