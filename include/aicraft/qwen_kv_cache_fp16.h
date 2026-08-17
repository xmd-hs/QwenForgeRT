#pragma once

#include <cuda_fp16.h>
#include "aicraft/cuda_half_tensor.h"

namespace aicraft {

class QwenKvCacheFp16 {
 public:
  QwenKvCacheFp16(int layers, int max_tokens, int kv_heads, int head_dim);
  __half* key(int layer) noexcept;
  __half* value(int layer) noexcept;
  int max_tokens() const noexcept { return max_tokens_; }

 private:
  int layers_;
  int max_tokens_;
  size_t layer_elements_;
  CudaHalfTensor keys_;
  CudaHalfTensor values_;
};

}  // namespace aicraft
