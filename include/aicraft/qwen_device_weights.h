#pragma once

#include "aicraft/qwen_block.h"
#include "aicraft/safetensors.h"

namespace aicraft {

class QwenLayerDeviceWeights {
 public:
  static QwenLayerDeviceWeights load(const SafeTensorIndex& index, int layer);
  QwenBlockWeights view() const noexcept;
  size_t elements() const noexcept;

 private:
  CudaTensor input_norm_;
  CudaTensor q_proj_;
  CudaTensor k_proj_;
  CudaTensor v_proj_;
  CudaTensor o_proj_;
  CudaTensor post_attention_norm_;
  CudaTensor gate_proj_;
  CudaTensor up_proj_;
  CudaTensor down_proj_;
};

}  // namespace aicraft
