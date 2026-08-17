#include "aicraft/qwen_kv_cache_fp16.h"

#include <cuda_fp16.h>
#include <stdexcept>

namespace aicraft {
QwenKvCacheFp16::QwenKvCacheFp16(int layers, int max_tokens, int kv_heads, int head_dim)
    : layers_(layers), max_tokens_(max_tokens),
      layer_elements_(static_cast<size_t>(max_tokens) * kv_heads * head_dim),
      keys_(CudaHalfTensor::allocate(static_cast<size_t>(layers) * layer_elements_)),
      values_(CudaHalfTensor::allocate(static_cast<size_t>(layers) * layer_elements_)) {
  if (layers <= 0 || max_tokens <= 0 || kv_heads <= 0 || head_dim <= 0)
    throw std::invalid_argument("invalid FP16 Qwen KV cache shape");
}
__half* QwenKvCacheFp16::key(int layer) noexcept {
  return layer >= 0 && layer < layers_ ? reinterpret_cast<__half*>(keys_.data()) + static_cast<size_t>(layer) * layer_elements_ : nullptr;
}
__half* QwenKvCacheFp16::value(int layer) noexcept {
  return layer >= 0 && layer < layers_ ? reinterpret_cast<__half*>(values_.data()) + static_cast<size_t>(layer) * layer_elements_ : nullptr;
}
}  // namespace aicraft
