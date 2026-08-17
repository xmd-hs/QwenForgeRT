#include "aicraft/qwen_tensor_parallel_block_fp16.h"

#include "aicraft/cuda_ops.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace aicraft {
namespace {
void check(cudaError_t status, const char* action) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
}
const __half* half(const CudaHalfTensor* tensor) {
  return reinterpret_cast<const __half*>(tensor ? tensor->data() : nullptr);
}
__half* half(CudaHalfTensor& tensor) { return reinterpret_cast<__half*>(tensor.data()); }
void require(const CudaHalfTensor* tensor, size_t size, const char* name) {
  if (!tensor || !tensor->data() || tensor->size() != size) throw std::invalid_argument(std::string("invalid tensor-parallel weight: ") + name);
}
}

struct QwenTensorParallelBlockExecutorFp16::State {
  struct Scratch {
    CudaHalfTensor norm, q, k, v, attention, projection, gate, up, mlp;
  };
  State(QwenBlockConfig value, TensorParallelPlan value_plan)
      : config(value), plan(std::move(value_plan)), communicator(plan.shards().empty() ? std::vector<int32_t>{} : devices()) {
    if (config.hidden_size <= 0 || config.intermediate_size <= 0 || config.num_attention_heads <= 0 ||
        config.num_key_value_heads <= 0 || config.hidden_size % config.num_attention_heads != 0)
      throw std::invalid_argument("invalid tensor-parallel Qwen block configuration");
    head_dim = config.hidden_size / config.num_attention_heads;
    scratch.reserve(plan.shards().size());
    for (const auto& shard : plan.shards()) {
      check(cudaSetDevice(shard.device_id), "select tensor-parallel device for scratch allocation");
      Scratch rank;
      rank.norm = CudaHalfTensor::allocate(config.hidden_size);
      rank.q = CudaHalfTensor::allocate(size_t(shard.attention_head_count) * head_dim);
      rank.k = CudaHalfTensor::allocate(size_t(shard.key_value_head_count) * head_dim);
      rank.v = CudaHalfTensor::allocate(size_t(shard.key_value_head_count) * head_dim);
      rank.attention = CudaHalfTensor::allocate(size_t(shard.attention_head_count) * head_dim);
      rank.projection = CudaHalfTensor::allocate(config.hidden_size);
      rank.gate = CudaHalfTensor::allocate(shard.intermediate_count);
      rank.up = CudaHalfTensor::allocate(shard.intermediate_count);
      rank.mlp = CudaHalfTensor::allocate(config.hidden_size);
      scratch.push_back(std::move(rank));
    }
  }
  std::vector<int32_t> devices() const {
    std::vector<int32_t> result;
    for (const auto& shard : plan.shards()) result.push_back(shard.device_id);
    return result;
  }
  QwenBlockConfig config;
  TensorParallelPlan plan;
  NcclTensorParallelCommunicator communicator;
  int head_dim = 0;
  std::vector<Scratch> scratch;
};

QwenTensorParallelBlockExecutorFp16::QwenTensorParallelBlockExecutorFp16(
    QwenBlockConfig config, TensorParallelPlan plan)
    : state_(std::make_unique<State>(config, std::move(plan))) {}
QwenTensorParallelBlockExecutorFp16::~QwenTensorParallelBlockExecutorFp16() = default;
const TensorParallelPlan& QwenTensorParallelBlockExecutorFp16::plan() const noexcept { return state_->plan; }

void QwenTensorParallelBlockExecutorFp16::decode(
    const std::vector<uint16_t*>& hidden, const std::vector<const QwenTensorParallelLayerWeightsFp16*>& weights,
    const std::vector<QwenKvCacheFp16*>& caches, int layer, int position) {
  const size_t world = state_->plan.shards().size();
  if (hidden.size() != world || weights.size() != world || caches.size() != world || position < 0)
    throw std::invalid_argument("tensor-parallel Qwen decode rank inputs are inconsistent");
  std::vector<uint16_t*> reductions(world);
  std::vector<void*> streams(world, nullptr);
  for (size_t rank = 0; rank < world; ++rank) {
    const auto& shard = state_->plan.shard(static_cast<int32_t>(rank));
    auto& scratch = state_->scratch[rank];
    if (!weights[rank]) throw std::invalid_argument("tensor-parallel layer weights are null");
    const auto weight = weights[rank]->view();
    const int q_width = shard.attention_head_count * state_->head_dim;
    const int kv_width = shard.key_value_head_count * state_->head_dim;
    if (!hidden[rank] || !caches[rank]) throw std::invalid_argument("tensor-parallel hidden state or KV cache is null");
    require(weight.input_norm, state_->config.hidden_size, "input_norm");
    require(weight.q_proj, size_t(q_width) * state_->config.hidden_size, "q_proj");
    require(weight.k_proj, size_t(kv_width) * state_->config.hidden_size, "k_proj");
    require(weight.v_proj, size_t(kv_width) * state_->config.hidden_size, "v_proj");
    require(weight.o_proj, size_t(state_->config.hidden_size) * q_width, "o_proj");
    check(cudaSetDevice(shard.device_id), "select tensor-parallel attention device");
    __half* state_hidden = reinterpret_cast<__half*>(hidden[rank]);
    check(aicraft_launch_rmsnorm_fp16(state_hidden, half(weight.input_norm), half(scratch.norm), state_->config.hidden_size, state_->config.rms_norm_eps, nullptr), "tensor-parallel attention norm");
    check(aicraft_launch_linear_fp16(half(scratch.norm), half(weight.q_proj), half(scratch.q), 1, state_->config.hidden_size, q_width, nullptr), "tensor-parallel q projection");
    check(aicraft_launch_linear_fp16(half(scratch.norm), half(weight.k_proj), half(scratch.k), 1, state_->config.hidden_size, kv_width, nullptr), "tensor-parallel k projection");
    check(aicraft_launch_linear_fp16(half(scratch.norm), half(weight.v_proj), half(scratch.v), 1, state_->config.hidden_size, kv_width, nullptr), "tensor-parallel v projection");
    check(aicraft_launch_rope_fp16(half(scratch.q), half(scratch.k), shard.attention_head_count, shard.key_value_head_count, 1, state_->head_dim, position, state_->config.rope_theta, nullptr), "tensor-parallel RoPE");
    check(aicraft_launch_kv_append_fp16(half(scratch.k), half(scratch.v), caches[rank]->key(layer), caches[rank]->value(layer), 1, shard.key_value_head_count, state_->head_dim, position, nullptr), "tensor-parallel KV append");
    check(aicraft_launch_gqa_attention_decode_fp16(half(scratch.q), caches[rank]->key(layer), caches[rank]->value(layer), half(scratch.attention), shard.attention_head_count, shard.key_value_head_count, position + 1, state_->head_dim, nullptr), "tensor-parallel attention");
    check(aicraft_launch_linear_fp16(half(scratch.attention), half(weight.o_proj), half(scratch.projection), 1, q_width, state_->config.hidden_size, nullptr), "tensor-parallel output projection");
    reductions[rank] = scratch.projection.data();
  }
  state_->communicator.all_reduce_sum_fp16(reductions, state_->config.hidden_size, streams);
  for (size_t rank = 0; rank < world; ++rank) {
    const auto& shard = state_->plan.shard(static_cast<int32_t>(rank));
    auto& scratch = state_->scratch[rank];
    if (!weights[rank]) throw std::invalid_argument("tensor-parallel layer weights are null");
    const auto weight = weights[rank]->view();
    check(cudaSetDevice(shard.device_id), "select tensor-parallel MLP device");
    __half* state_hidden = reinterpret_cast<__half*>(hidden[rank]);
    check(aicraft_launch_residual_fp16(state_hidden, half(scratch.projection), state_hidden, state_->config.hidden_size, nullptr), "tensor-parallel attention residual");
    require(weight.post_attention_norm, state_->config.hidden_size, "post_attention_norm");
    require(weight.gate_proj, size_t(shard.intermediate_count) * state_->config.hidden_size, "gate_proj");
    require(weight.up_proj, size_t(shard.intermediate_count) * state_->config.hidden_size, "up_proj");
    require(weight.down_proj, size_t(state_->config.hidden_size) * shard.intermediate_count, "down_proj");
    check(aicraft_launch_rmsnorm_fp16(state_hidden, half(weight.post_attention_norm), half(scratch.norm), state_->config.hidden_size, state_->config.rms_norm_eps, nullptr), "tensor-parallel MLP norm");
    check(aicraft_launch_linear_fp16(half(scratch.norm), half(weight.gate_proj), half(scratch.gate), 1, state_->config.hidden_size, shard.intermediate_count, nullptr), "tensor-parallel gate projection");
    check(aicraft_launch_linear_fp16(half(scratch.norm), half(weight.up_proj), half(scratch.up), 1, state_->config.hidden_size, shard.intermediate_count, nullptr), "tensor-parallel up projection");
    check(aicraft_launch_swiglu_fp16(half(scratch.gate), half(scratch.up), half(scratch.gate), shard.intermediate_count, nullptr), "tensor-parallel SwiGLU");
    check(aicraft_launch_linear_fp16(half(scratch.gate), half(weight.down_proj), half(scratch.mlp), 1, shard.intermediate_count, state_->config.hidden_size, nullptr), "tensor-parallel down projection");
    reductions[rank] = scratch.mlp.data();
  }
  state_->communicator.all_reduce_sum_fp16(reductions, state_->config.hidden_size, streams);
  for (size_t rank = 0; rank < world; ++rank) {
    check(cudaSetDevice(state_->plan.shard(static_cast<int32_t>(rank)).device_id), "select tensor-parallel residual device");
    check(aicraft_launch_residual_fp16(reinterpret_cast<__half*>(hidden[rank]), half(state_->scratch[rank].mlp), reinterpret_cast<__half*>(hidden[rank]), state_->config.hidden_size, nullptr), "tensor-parallel MLP residual");
  }
}

void QwenTensorParallelBlockExecutorFp16::prefill(
    const std::vector<uint16_t*>& hidden, int tokens, const std::vector<const QwenTensorParallelLayerWeightsFp16*>& weights,
    const std::vector<QwenKvCacheFp16*>& caches, int layer, int position_offset) {
  if (tokens <= 0 || position_offset < 0) throw std::invalid_argument("invalid tensor-parallel prefill range");
  for (int token = 0; token < tokens; ++token) {
    std::vector<uint16_t*> current(hidden.size());
    for (size_t rank = 0; rank < hidden.size(); ++rank) current[rank] = hidden[rank] + size_t(token) * state_->config.hidden_size;
    decode(current, weights, caches, layer, position_offset + token);
  }
}
}  // namespace aicraft
