#include "aicraft/qwen_weights.h"

#include <iostream>

int main() {
  aicraft::QwenModelConfig config;
  config.num_hidden_layers = 24;
  const auto names = aicraft::qwen_tensor_names(config);
  if (names.embedding != "model.embed_tokens.weight" || names.layer.size() != 216 ||
      names.layer[1] != "model.layers.0.self_attn.q_proj.weight" ||
      names.layer.back() != "model.layers.23.mlp.down_proj.weight") return 1;
  std::cout << "qwen_weight_names=OK tensors=" << names.layer.size() + 3 << '\n';
  return 0;
}
