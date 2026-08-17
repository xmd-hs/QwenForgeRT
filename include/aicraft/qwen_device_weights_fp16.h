#pragma once
#include "aicraft/cuda_half_tensor.h"
#include "aicraft/safetensors.h"
namespace aicraft {
struct QwenBlockWeightsFp16 { const CudaHalfTensor* input_norm; const CudaHalfTensor* q_proj; const CudaHalfTensor* k_proj; const CudaHalfTensor* v_proj; const CudaHalfTensor* o_proj; const CudaHalfTensor* post_attention_norm; const CudaHalfTensor* gate_proj; const CudaHalfTensor* up_proj; const CudaHalfTensor* down_proj; };
class QwenLayerDeviceWeightsFp16 {
 public:
  static QwenLayerDeviceWeightsFp16 load(const SafeTensorIndex& index, int layer);
  QwenBlockWeightsFp16 view() const noexcept;
 private:
  CudaHalfTensor input_norm_, q_proj_, k_proj_, v_proj_, o_proj_, post_attention_norm_, gate_proj_, up_proj_, down_proj_;
};
}
