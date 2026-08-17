#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace aicraft {

struct SafeTensorInfo {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0;
  uint64_t end = 0;
};

// Metadata reader for Hugging Face safetensors files. It does not allocate or
// copy tensor payloads; callers can use offsets to stream weights to GPU memory.
class SafeTensorIndex {
 public:
  static SafeTensorIndex open(const std::string& path);

  bool contains(const std::string& name) const noexcept;
  const SafeTensorInfo& at(const std::string& name) const;
  std::vector<uint8_t> read_bytes(const std::string& name) const;
  std::vector<float> read_f32(const std::string& name) const;
  const std::unordered_map<std::string, SafeTensorInfo>& tensors() const noexcept { return tensors_; }
  uint64_t data_offset() const noexcept { return data_offset_; }
  uint64_t file_size() const noexcept { return file_size_; }

 private:
  std::string path_;
  uint64_t data_offset_ = 0;
  uint64_t file_size_ = 0;
  std::unordered_map<std::string, SafeTensorInfo> tensors_;
};

}  // namespace aicraft
