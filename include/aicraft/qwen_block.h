#pragma once

#include "aicraft/cuda_tensor.h"

namespace aicraft {

struct QwenBlockConfig {
  int hidden_size;
  int intermediate_size;
  int num_attention_heads;
  int num_key_value_heads;
  float rms_norm_eps;
  float rope_theta;
};

// All matrices use the original Hugging Face layout [out_features, in_features].
struct QwenBlockWeights {
  const CudaTensor* input_norm;
  const CudaTensor* q_proj;
  const CudaTensor* k_proj;
  const CudaTensor* v_proj;
  const CudaTensor* o_proj;
  const CudaTensor* post_attention_norm;
  const CudaTensor* gate_proj;
  const CudaTensor* up_proj;
  const CudaTensor* down_proj;
};

class QwenBlockExecutor {
 public:
  explicit QwenBlockExecutor(QwenBlockConfig config);

  // Mutates hidden in place. cache_k/cache_v are [max_tokens, kv_heads, head_dim].
  int decode(float* hidden, const QwenBlockWeights& weights, float* cache_k,
             float* cache_v, int position) noexcept;

  // Causal prefill over contiguous [tokens, hidden_size] activations. The
  // initial implementation reuses decode to preserve the same numerics.
  int prefill(float* hidden, int tokens, const QwenBlockWeights& weights,
              float* cache_k, float* cache_v, int position_offset = 0) noexcept;

 private:
  QwenBlockConfig config_;
  int head_dim_;
  CudaTensor norm_;
  CudaTensor q_;
  CudaTensor k_;
  CudaTensor v_;
  CudaTensor attention_;
  CudaTensor projection_;
  CudaTensor gate_;
  CudaTensor up_;
  CudaTensor mlp_;
};

}  // namespace aicraft
