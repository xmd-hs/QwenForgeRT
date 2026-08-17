#include "aicraft/model_config.h"

#include <iostream>

int main() {
  constexpr const char* config = R"({
    "vocab_size": 151936, "hidden_size": 896, "intermediate_size": 4864,
    "num_hidden_layers": 24, "num_attention_heads": 14, "num_key_value_heads": 2,
    "max_position_embeddings": 32768, "rms_norm_eps": 0.000001,
    "rope_theta": 1000000.0, "torch_dtype": "bfloat16"
  })";
  const aicraft::QwenModelConfig parsed = aicraft::parse_qwen_config(config);
  std::cout << "qwen_config=OK hidden=" << parsed.hidden_size
            << " head_dim=" << parsed.head_dim() << " layers=" << parsed.num_hidden_layers << '\n';
  return 0;
}
