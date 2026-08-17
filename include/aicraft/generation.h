#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "aicraft/tokenizer.h"

namespace aicraft {

struct GenerationConfig {
  int32_t max_new_tokens = 32;
  int32_t eos_id = 257;
  float temperature = 0.0f;  // <= 0 keeps deterministic greedy decoding.
  int32_t top_k = 0;         // <= 0 considers the full vocabulary.
  float top_p = 1.0f;
  float repetition_penalty = 1.0f;
  float frequency_penalty = 0.0f;
  float presence_penalty = 0.0f;
  uint64_t seed = 0;         // Used only when sampling is enabled.
};

// The model callback receives the complete token history and returns logits.
// This intentionally keeps the runtime independent from a particular model format.
using NextLogits = std::function<std::vector<float>(const std::vector<int32_t>&)>;

class Generator {
 public:
  Generator(const ByteTokenizer& tokenizer, NextLogits next_logits);
  std::string generate(std::string_view prompt, const GenerationConfig& config = {}) const;
  std::vector<int32_t> generate_ids(std::vector<int32_t> ids, const GenerationConfig& config = {}) const;

 private:
  const ByteTokenizer& tokenizer_;
  NextLogits next_logits_;
};

}  // namespace aicraft
