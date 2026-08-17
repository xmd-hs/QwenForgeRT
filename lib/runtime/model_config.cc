#include "aicraft/model_config.h"

#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace aicraft {
namespace {
std::string value_for(std::string_view json, std::string_view key) {
  const std::string needle = "\"" + std::string(key) + "\"";
  const size_t key_pos = json.find(needle);
  if (key_pos == std::string_view::npos) throw std::runtime_error("missing config key: " + std::string(key));
  const size_t colon = json.find(':', key_pos + needle.size());
  if (colon == std::string_view::npos) throw std::runtime_error("invalid config value: " + std::string(key));
  size_t begin = colon + 1;
  while (begin < json.size() && std::isspace(static_cast<unsigned char>(json[begin]))) ++begin;
  size_t end = begin;
  if (begin < json.size() && json[begin] == '"') {
    ++begin;
    end = json.find('"', begin);
  } else {
    while (end < json.size() && json[end] != ',' && json[end] != '}' && !std::isspace(static_cast<unsigned char>(json[end]))) ++end;
  }
  if (end == std::string_view::npos || end == begin) throw std::runtime_error("invalid config value: " + std::string(key));
  return std::string(json.substr(begin, end - begin));
}
int32_t integer_for(std::string_view json, std::string_view key) { return std::stoi(value_for(json, key)); }
float float_for(std::string_view json, std::string_view key) { return std::stof(value_for(json, key)); }
}  // namespace

int32_t QwenModelConfig::head_dim() const noexcept {
  return num_attention_heads == 0 ? 0 : hidden_size / num_attention_heads;
}

void QwenModelConfig::validate() const {
  if (vocab_size <= 0 || hidden_size <= 0 || intermediate_size <= 0 || num_hidden_layers <= 0 ||
      num_attention_heads <= 0 || num_key_value_heads <= 0 || max_position_embeddings <= 0)
    throw std::runtime_error("Qwen config has non-positive dimensions");
  if (hidden_size % num_attention_heads != 0)
    throw std::runtime_error("hidden_size must be divisible by num_attention_heads");
  if (num_attention_heads % num_key_value_heads != 0)
    throw std::runtime_error("num_attention_heads must be divisible by num_key_value_heads");
  if (rms_norm_eps <= 0.0f || rope_theta <= 0.0f)
    throw std::runtime_error("Qwen config has invalid normalization or RoPE parameters");
}

QwenModelConfig parse_qwen_config(std::string_view json) {
  QwenModelConfig config;
  config.vocab_size = integer_for(json, "vocab_size");
  config.hidden_size = integer_for(json, "hidden_size");
  config.intermediate_size = integer_for(json, "intermediate_size");
  config.num_hidden_layers = integer_for(json, "num_hidden_layers");
  config.num_attention_heads = integer_for(json, "num_attention_heads");
  config.num_key_value_heads = integer_for(json, "num_key_value_heads");
  config.max_position_embeddings = integer_for(json, "max_position_embeddings");
  config.rms_norm_eps = float_for(json, "rms_norm_eps");
  config.rope_theta = float_for(json, "rope_theta");
  config.torch_dtype = value_for(json, "torch_dtype");
  config.validate();
  return config;
}

QwenModelConfig load_qwen_config(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open model config: " + path);
  std::ostringstream content;
  content << input.rdbuf();
  return parse_qwen_config(content.str());
}

}  // namespace aicraft
