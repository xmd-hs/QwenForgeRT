#include "aicraft/qwen_kv_cache.h"

#include <stdexcept>

namespace aicraft {
QwenKvCache::QwenKvCache(int layers, int max_tokens, int kv_heads, int head_dim)
    : layers_(layers), max_tokens_(max_tokens),
      layer_elements_(static_cast<size_t>(max_tokens) * kv_heads * head_dim),
      keys_(CudaTensor::allocate(static_cast<size_t>(layers) * layer_elements_)),
      values_(CudaTensor::allocate(static_cast<size_t>(layers) * layer_elements_)) {
  if (layers <= 0 || max_tokens <= 0 || kv_heads <= 0 || head_dim <= 0)
    throw std::invalid_argument("invalid Qwen KV cache shape");
}
float* QwenKvCache::key(int layer) noexcept { return layer >= 0 && layer < layers_ ? keys_.data() + static_cast<size_t>(layer) * layer_elements_ : nullptr; }
float* QwenKvCache::value(int layer) noexcept { return layer >= 0 && layer < layers_ ? values_.data() + static_cast<size_t>(layer) * layer_elements_ : nullptr; }
}  // namespace aicraft
