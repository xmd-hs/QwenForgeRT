#include "aicraft/qwen_weights.h"

#include <string>

namespace aicraft {

QwenTensorNames qwen_tensor_names(const QwenModelConfig& config) {
  QwenTensorNames names;
  names.embedding = "model.embed_tokens.weight";
  names.final_norm = "model.norm.weight";
  names.lm_head = "lm_head.weight";
  names.layer.reserve(static_cast<size_t>(config.num_hidden_layers) * 9);
  for (int32_t layer = 0; layer < config.num_hidden_layers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer) + ".";
    names.layer.push_back(prefix + "input_layernorm.weight");
    names.layer.push_back(prefix + "self_attn.q_proj.weight");
    names.layer.push_back(prefix + "self_attn.k_proj.weight");
    names.layer.push_back(prefix + "self_attn.v_proj.weight");
    names.layer.push_back(prefix + "self_attn.o_proj.weight");
    names.layer.push_back(prefix + "post_attention_layernorm.weight");
    names.layer.push_back(prefix + "mlp.gate_proj.weight");
    names.layer.push_back(prefix + "mlp.up_proj.weight");
    names.layer.push_back(prefix + "mlp.down_proj.weight");
  }
  return names;
}

std::vector<std::string> missing_qwen_tensors(const SafeTensorIndex& index,
                                              const QwenTensorNames& names) {
  std::vector<std::string> required;
  required.reserve(names.layer.size() + 3);
  required.push_back(names.embedding);
  required.push_back(names.final_norm);
  required.push_back(names.lm_head);
  required.insert(required.end(), names.layer.begin(), names.layer.end());
  std::vector<std::string> missing;
  for (const std::string& name : required) {
    // Qwen2.5 ties lm_head to the embedding matrix and therefore omits a
    // duplicate lm_head.weight tensor from the safetensors file.
    if (name == names.lm_head && !index.contains(name) && index.contains(names.embedding)) continue;
    if (!index.contains(name)) missing.push_back(name);
  }
  return missing;
}

}  // namespace aicraft
