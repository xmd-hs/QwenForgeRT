#pragma once

#include "aicraft/qwen_block.h"
#include "aicraft/qwen_device_weights_fp16.h"
#include "aicraft/tensor_parallel.h"

namespace aicraft {

// Per-rank Qwen layer weights. Q/K/V and Gate/Up are row-parallel; O/Down
// are column-parallel. RMSNorm vectors are replicated on every rank.
class QwenTensorParallelLayerWeightsFp16 {
 public:
  static QwenTensorParallelLayerWeightsFp16 load(const SafeTensorIndex& index,
                                                  int layer,
                                                  const QwenBlockConfig& config,
                                                  const TensorParallelShard& shard);
  QwenBlockWeightsFp16 view() const noexcept;
 private:
  CudaHalfTensor input_norm_, q_proj_, k_proj_, v_proj_, o_proj_;
  CudaHalfTensor post_attention_norm_, gate_proj_, up_proj_, down_proj_;
};

}  // namespace aicraft
