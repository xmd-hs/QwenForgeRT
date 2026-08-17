#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace aicraft {

struct QwenModelConfig {
  int32_t vocab_size = 0;
  int32_t hidden_size = 0;
  int32_t intermediate_size = 0;
  int32_t num_hidden_layers = 0;
  int32_t num_attention_heads = 0;
  int32_t num_key_value_heads = 0;
  int32_t max_position_embeddings = 0;
  float rms_norm_eps = 0.0f;
  float rope_theta = 0.0f;
  std::string torch_dtype;

  int32_t head_dim() const noexcept;
  void validate() const;
};

QwenModelConfig parse_qwen_config(std::string_view json);
QwenModelConfig load_qwen_config(const std::string& path);

}  // namespace aicraft
