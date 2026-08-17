#include "aicraft/qwen_block.h"

#include "aicraft/cuda_ops.h"

#include <cuda_runtime.h>
#include <stdexcept>

namespace aicraft {
namespace {
bool valid(const CudaTensor* tensor, size_t elements) {
  return tensor && tensor->data() && tensor->size() == elements;
}
}  // namespace

QwenBlockExecutor::QwenBlockExecutor(QwenBlockConfig config)
    : config_(config),
      head_dim_(config.hidden_size / config.num_attention_heads),
      norm_(CudaTensor::allocate(config.hidden_size)),
      q_(CudaTensor::allocate(config.hidden_size)),
      k_(CudaTensor::allocate(config.num_key_value_heads * head_dim_)),
      v_(CudaTensor::allocate(config.num_key_value_heads * head_dim_)),
      attention_(CudaTensor::allocate(config.hidden_size)),
      projection_(CudaTensor::allocate(config.hidden_size)),
      gate_(CudaTensor::allocate(config.intermediate_size)),
      up_(CudaTensor::allocate(config.intermediate_size)),
      mlp_(CudaTensor::allocate(config.hidden_size)) {
  if (config.hidden_size <= 0 || config.intermediate_size <= 0 || config.num_attention_heads <= 0 ||
      config.num_key_value_heads <= 0 || config.hidden_size % config.num_attention_heads != 0 ||
      config.num_attention_heads % config.num_key_value_heads != 0)
    throw std::invalid_argument("invalid Qwen block configuration");
}

int QwenBlockExecutor::decode(float* hidden, const QwenBlockWeights& w, float* cache_k,
                               float* cache_v, int position) noexcept {
  const int hidden_size = config_.hidden_size;
  const int kv = config_.num_key_value_heads * head_dim_;
  const int intermediate = config_.intermediate_size;
  if (!hidden || !cache_k || !cache_v || position < 0 ||
      !valid(w.input_norm, hidden_size) || !valid(w.q_proj, static_cast<size_t>(hidden_size) * hidden_size) ||
      !valid(w.k_proj, static_cast<size_t>(kv) * hidden_size) || !valid(w.v_proj, static_cast<size_t>(kv) * hidden_size) ||
      !valid(w.o_proj, static_cast<size_t>(hidden_size) * hidden_size) || !valid(w.post_attention_norm, hidden_size) ||
      !valid(w.gate_proj, static_cast<size_t>(intermediate) * hidden_size) || !valid(w.up_proj, static_cast<size_t>(intermediate) * hidden_size) ||
      !valid(w.down_proj, static_cast<size_t>(hidden_size) * intermediate)) return 1;
  cudaError_t status = aicraft_launch_rmsnorm(hidden, w.input_norm->data(), norm_.data(), hidden_size, config_.rms_norm_eps, nullptr);
  if (status == cudaSuccess) status = aicraft_launch_linear(norm_.data(), w.q_proj->data(), q_.data(), 1, hidden_size, hidden_size, nullptr);
  if (status == cudaSuccess) status = aicraft_launch_linear(norm_.data(), w.k_proj->data(), k_.data(), 1, hidden_size, kv, nullptr);
  if (status == cudaSuccess) status = aicraft_launch_linear(norm_.data(), w.v_proj->data(), v_.data(), 1, hidden_size, kv, nullptr);
  if (status == cudaSuccess) status = aicraft_launch_rope(q_.data(), k_.data(), config_.num_attention_heads, config_.num_key_value_heads, 1, head_dim_, position, config_.rope_theta, nullptr);
  if (status == cudaSuccess) status = aicraft_launch_kv_append(k_.data(), v_.data(), cache_k, cache_v, 1, config_.num_key_value_heads, head_dim_, position, nullptr);
  if (status == cudaSuccess) status = aicraft_launch_gqa_attention_decode(q_.data(), cache_k, cache_v, attention_.data(), config_.num_attention_heads, config_.num_key_value_heads, position + 1, head_dim_, nullptr);
  if (status == cudaSuccess) status = aicraft_launch_linear(attention_.data(), w.o_proj->data(), projection_.data(), 1, hidden_size, hidden_size, nullptr);
  if (status == cudaSuccess) status = aicraft_launch_residual(hidden, projection_.data(), hidden, hidden_size, nullptr);
  if (status == cudaSuccess) status = aicraft_launch_rmsnorm(hidden, w.post_attention_norm->data(), norm_.data(), hidden_size, config_.rms_norm_eps, nullptr);
  if (status == cudaSuccess) status = aicraft_launch_linear(norm_.data(), w.gate_proj->data(), gate_.data(), 1, hidden_size, intermediate, nullptr);
  if (status == cudaSuccess) status = aicraft_launch_linear(norm_.data(), w.up_proj->data(), up_.data(), 1, hidden_size, intermediate, nullptr);
  if (status == cudaSuccess) status = aicraft_launch_swiglu(gate_.data(), up_.data(), gate_.data(), intermediate, nullptr);
  if (status == cudaSuccess) status = aicraft_launch_linear(gate_.data(), w.down_proj->data(), mlp_.data(), 1, intermediate, hidden_size, nullptr);
  if (status == cudaSuccess) status = aicraft_launch_residual(hidden, mlp_.data(), hidden, hidden_size, nullptr);
  return status == cudaSuccess ? 0 : 2;
}

int QwenBlockExecutor::prefill(float* hidden, int tokens, const QwenBlockWeights& weights,
                               float* cache_k, float* cache_v, int position_offset) noexcept {
  if (!hidden || !cache_k || !cache_v || tokens <= 0 || position_offset < 0) return 1;
  try {
    const int h = config_.hidden_size, kv = config_.num_key_value_heads * head_dim_, m = config_.intermediate_size;
    auto norm = CudaTensor::allocate(static_cast<size_t>(tokens) * h);
    auto q = CudaTensor::allocate(static_cast<size_t>(tokens) * h);
    auto k = CudaTensor::allocate(static_cast<size_t>(tokens) * kv);
    auto v = CudaTensor::allocate(static_cast<size_t>(tokens) * kv);
    auto attn = CudaTensor::allocate(static_cast<size_t>(tokens) * h);
    auto proj = CudaTensor::allocate(static_cast<size_t>(tokens) * h);
    auto gate = CudaTensor::allocate(static_cast<size_t>(tokens) * m);
    auto up = CudaTensor::allocate(static_cast<size_t>(tokens) * m);
    auto mlp = CudaTensor::allocate(static_cast<size_t>(tokens) * h);
    cudaError_t status = aicraft_launch_rmsnorm_rows(hidden, weights.input_norm->data(), norm.data(), tokens, h, config_.rms_norm_eps, nullptr);
    if (status == cudaSuccess) status = aicraft_launch_linear(norm.data(), weights.q_proj->data(), q.data(), tokens, h, h, nullptr);
    if (status == cudaSuccess) status = aicraft_launch_linear(norm.data(), weights.k_proj->data(), k.data(), tokens, h, kv, nullptr);
    if (status == cudaSuccess) status = aicraft_launch_linear(norm.data(), weights.v_proj->data(), v.data(), tokens, h, kv, nullptr);
    if (status == cudaSuccess) status = aicraft_launch_rope(q.data(), k.data(), config_.num_attention_heads, config_.num_key_value_heads, tokens, head_dim_, position_offset, config_.rope_theta, nullptr);
    if (status == cudaSuccess) status = aicraft_launch_kv_append(k.data(), v.data(), cache_k, cache_v, tokens, config_.num_key_value_heads, head_dim_, position_offset, nullptr);
    if (status == cudaSuccess) status = aicraft_launch_gqa_attention_prefill(q.data(), cache_k, cache_v, attn.data(), tokens, config_.num_attention_heads, config_.num_key_value_heads, head_dim_, nullptr);
    if (status == cudaSuccess) status = aicraft_launch_linear(attn.data(), weights.o_proj->data(), proj.data(), tokens, h, h, nullptr);
    if (status == cudaSuccess) status = aicraft_launch_residual(hidden, proj.data(), hidden, tokens * h, nullptr);
    if (status == cudaSuccess) status = aicraft_launch_rmsnorm_rows(hidden, weights.post_attention_norm->data(), norm.data(), tokens, h, config_.rms_norm_eps, nullptr);
    if (status == cudaSuccess) status = aicraft_launch_linear(norm.data(), weights.gate_proj->data(), gate.data(), tokens, h, m, nullptr);
    if (status == cudaSuccess) status = aicraft_launch_linear(norm.data(), weights.up_proj->data(), up.data(), tokens, h, m, nullptr);
    if (status == cudaSuccess) status = aicraft_launch_swiglu(gate.data(), up.data(), gate.data(), tokens * m, nullptr);
    if (status == cudaSuccess) status = aicraft_launch_linear(gate.data(), weights.down_proj->data(), mlp.data(), tokens, m, h, nullptr);
    if (status == cudaSuccess) status = aicraft_launch_residual(hidden, mlp.data(), hidden, tokens * h, nullptr);
    return status == cudaSuccess ? 0 : 2;
  } catch (...) { return 1; }
}

}  // namespace aicraft
