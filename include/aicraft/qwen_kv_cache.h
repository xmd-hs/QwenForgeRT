#pragma once

#include "aicraft/cuda_tensor.h"

namespace aicraft {

// Layer-major persistent KV storage used by Prefill and autoregressive Decode.
class QwenKvCache {
 public:
  QwenKvCache(int layers, int max_tokens, int kv_heads, int head_dim);
  float* key(int layer) noexcept;
  float* value(int layer) noexcept;
  int max_tokens() const noexcept { return max_tokens_; }

 private:
  int layers_;
  int max_tokens_;
  size_t layer_elements_;
  CudaTensor keys_;
  CudaTensor values_;
};

}  // namespace aicraft
