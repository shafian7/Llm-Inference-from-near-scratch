#include "safetensors.h"

#include "json.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace {

// Same limit as the reference implementation.
constexpr std::uint64_t kMaxHeaderSize = 100 * 1024 * 1024;

std::size_t element_size(const std::string& dtype) {
    static const std::map<std::string, std::size_t> sizes = {
        {"F64", 8}, {"F32", 4}, {"F16", 2}, {"BF16", 2}, {"I64", 8},
        {"I32", 4}, {"I16", 2}, {"I8", 1},  {"U8", 1},   {"BOOL", 1},
    };
    const auto it = sizes.find(dtype);
    return it == sizes.end() ? 0 : it->second;
}

std::size_t to_size(const json::Value& v) {
    const std::int64_t n = v.as_int();
    if (n < 0) throw std::runtime_error("negative size or offset");
    return static_cast<std::size_t>(n);
}

// The header is untrusted: without this check, a huge shape could wrap around to a
// small byte count that passes validation.
std::size_t checked_mul(std::size_t a, std::size_t b) {
    std::size_t out;
    if (__builtin_mul_overflow(a, b, &out)) throw std::runtime_error("shape overflows");
    return out;
}

TensorInfo parse_entry(const json::Value& entry) {
    TensorInfo t;
    t.dtype = entry.at("dtype").as_string();
    std::size_t expected = element_size(t.dtype);
    if (expected == 0) throw std::runtime_error("unsupported dtype " + t.dtype);
    for (const auto& d : entry.at("shape").as_array()) {
        t.shape.push_back(to_size(d));
        expected = checked_mul(expected, t.shape.back());
    }
    const auto& offsets = entry.at("data_offsets").as_array();
    if (offsets.size() != 2) throw std::runtime_error("data_offsets needs two numbers");
    t.begin = to_size(offsets[0]);
    t.end = to_size(offsets[1]);
    if (t.end < t.begin || t.nbytes() != expected)
        throw std::runtime_error("data_offsets disagree with shape*dtype, which needs " +
                                 std::to_string(expected) + " bytes");
    return t;
}

}  // namespace

std::size_t TensorInfo::numel() const {
    std::size_t n = 1;
    for (const std::size_t d : shape) n *= d;
    return n;
}

void bf16_to_f32(const std::byte* src, float* dst, std::size_t n) {
    // memcpy is how C++ spells "reinterpret these bits", and it also handles
    // unaligned sources. The compiler turns this loop into plain vector shifts.
    for (std::size_t i = 0; i < n; ++i) {
        std::uint16_t half;
        std::memcpy(&half, src + 2 * i, 2);
        const std::uint32_t bits = static_cast<std::uint32_t>(half) << 16;
        std::memcpy(dst + i, &bits, 4);
    }
}

SafeTensorsFile::SafeTensorsFile(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error(path + ": " + std::strerror(errno));
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        throw std::runtime_error(path + ": too small to be a safetensors file");
    }
    file_size_ = static_cast<std::size_t>(st.st_size);
    void* p = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd, 0);
    const int err = errno;
    ::close(fd);  // the mapping keeps the file alive by itself
    if (p == MAP_FAILED) throw std::runtime_error(path + ": mmap: " + std::strerror(err));
    map_ = static_cast<const std::byte*>(p);

    try {
        parse();
    } catch (const std::exception& e) {
        // A constructor that throws never runs its destructor, so unmap here.
        ::munmap(p, file_size_);
        throw std::runtime_error(path + ": " + e.what());
    }
}

SafeTensorsFile::~SafeTensorsFile() { ::munmap(const_cast<std::byte*>(map_), file_size_); }

void SafeTensorsFile::parse() {
    std::uint64_t header_size;
    std::memcpy(&header_size, map_, 8);  // little-endian file, little-endian CPU
    if (header_size > kMaxHeaderSize || header_size > file_size_ - 8)
        throw std::runtime_error("implausible header size " + std::to_string(header_size));
    data_start_ = 8 + static_cast<std::size_t>(header_size);

    const json::Value header = json::parse(
        {reinterpret_cast<const char*>(map_) + 8, static_cast<std::size_t>(header_size)});
    for (const auto& [name, entry] : header.as_object()) {
        if (name == "__metadata__") {
            if (entry.is_null()) continue;
            for (const auto& [k, v] : entry.as_object()) metadata_[k] = v.as_string();
            continue;
        }
        try {
            if (!tensors_.emplace(name, parse_entry(entry)).second)
                throw std::runtime_error("duplicate tensor");
        } catch (const std::exception& e) {
            throw std::runtime_error(name + ": " + e.what());
        }
    }

    // Sorted by offset, the tensors must tile the buffer exactly. This is also what
    // makes raw() safe: every range is now known to lie inside the file.
    std::vector<const std::pair<const std::string, TensorInfo>*> order;
    for (const auto& kv : tensors_) order.push_back(&kv);
    std::sort(order.begin(), order.end(), [](const auto* a, const auto* b) {
        return std::pair(a->second.begin, a->second.end) < std::pair(b->second.begin, b->second.end);
    });
    std::size_t cursor = 0;
    for (const auto* kv : order) {
        if (kv->second.begin != cursor)
            throw std::runtime_error(kv->first + ": starts at " + std::to_string(kv->second.begin) +
                                     ", expected " + std::to_string(cursor) + " (gap or overlap)");
        cursor = kv->second.end;
    }
    if (cursor != file_size_ - data_start_)
        throw std::runtime_error("tensors cover " + std::to_string(cursor) + " bytes but the buffer is " +
                                 std::to_string(file_size_ - data_start_) + " bytes");
}

const TensorInfo& SafeTensorsFile::info(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("no tensor named " + name);
    return it->second;
}

const std::byte* SafeTensorsFile::raw(const std::string& name) const {
    return map_ + data_start_ + info(name).begin;
}

std::vector<float> SafeTensorsFile::load_f32(const std::string& name) const {
    const TensorInfo& t = info(name);
    std::vector<float> out(t.numel());
    if (t.dtype == "BF16") bf16_to_f32(raw(name), out.data(), out.size());
    else if (t.dtype == "F32") { if (!out.empty()) std::memcpy(out.data(), raw(name), t.nbytes()); }
    else throw std::runtime_error(name + ": cannot load " + t.dtype + " as float32");
    return out;
}
