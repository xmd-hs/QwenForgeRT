#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace aicraft {

// Dependency-free tokenizer for runtime smoke tests and synthetic models.
// Production Qwen/Llama adapters can implement the same encode/decode boundary.
class ByteTokenizer {
 public:
  explicit ByteTokenizer(int32_t bos_id = 256, int32_t eos_id = 257) noexcept;

  std::vector<int32_t> encode(std::string_view text, bool add_bos = true) const;
  std::string decode(const std::vector<int32_t>& ids) const;
  int32_t bos_id() const noexcept { return bos_id_; }
  int32_t eos_id() const noexcept { return eos_id_; }

 private:
  int32_t bos_id_;
  int32_t eos_id_;
};

}  // namespace aicraft
