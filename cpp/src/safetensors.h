// Memory-mapped safetensors reader. File layout, little-endian throughout:
//
//   [u64 header size N] [N bytes of JSON] [tensor bytes, back to back, to EOF]
//
// The JSON maps each name to {dtype, shape, data_offsets: [begin, end)}, with the
// offsets counted from the start of the tensor bytes.
// See docs/phase1-safetensors.md for a walkthrough of the format.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct TensorInfo {
    std::string dtype;  // as written in the file, e.g. "BF16"
    std::vector<std::size_t> shape;
    std::size_t begin = 0;  // byte offsets into the data buffer
    std::size_t end = 0;

    std::size_t nbytes() const { return end - begin; }
    std::size_t numel() const;
};

// bfloat16 is the top half of a float32, so shifting it back up is exact.
void bf16_to_f32(const std::byte* src, float* dst, std::size_t n);

class SafeTensorsFile {
public:
    explicit SafeTensorsFile(const std::string& path);  // throws std::runtime_error
    ~SafeTensorsFile();
    // Owns a memory mapping, so it can't be copied.
    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;

    const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }
    const std::map<std::string, std::string>& metadata() const { return metadata_; }
    const TensorInfo& info(const std::string& name) const;

    // The stored bytes, straight from the mapping: no copy. Valid while this object
    // lives. May be unaligned for the element type, since the format doesn't promise it.
    const std::byte* raw(const std::string& name) const;

    // A float32 copy. Accepts F32 and BF16 tensors.
    std::vector<float> load_f32(const std::string& name) const;

private:
    void parse();

    const std::byte* map_ = nullptr;
    std::size_t file_size_ = 0;
    std::size_t data_start_ = 0;
    std::map<std::string, TensorInfo> tensors_;
    std::map<std::string, std::string> metadata_;
};
