#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "aicraft/model_config.h"
#include "aicraft/safetensors.h"

namespace aicraft {

struct QwenTensorNames {
  std::string embedding;
  std::string final_norm;
  std::string lm_head;
  std::vector<std::string> layer;
};

QwenTensorNames qwen_tensor_names(const QwenModelConfig& config);
std::vector<std::string> missing_qwen_tensors(const SafeTensorIndex& index,
                                              const QwenTensorNames& names);

}  // namespace aicraft
