#include "aicraft/qwen_tensor_parallel_weights_fp16.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace aicraft {
namespace {
std::string name_for(int layer, const char* suffix) {
  return "model.layers." + std::to_string(layer) + "." + suffix;
}

std::vector<float> rows(const SafeTensorIndex& index, const std::string& name,
                        int expected_rows, int columns, int begin, int count) {
  const auto& info = index.at(name);
  if (info.shape.size() != 2 || info.shape[0] != expected_rows || info.shape[1] != columns ||
      begin < 0 || count <= 0 || begin + count > expected_rows)
    throw std::invalid_argument("invalid tensor-parallel row shard: " + name);
  const auto all = index.read_f32(name);
  return {all.begin() + size_t(begin) * columns, all.begin() + size_t(begin + count) * columns};
}

std::vector<float> columns(const SafeTensorIndex& index, const std::string& name,
                           int rows_count, int expected_columns, int begin, int count) {
  const auto& info = index.at(name);
  if (info.shape.size() != 2 || info.shape[0] != rows_count || info.shape[1] != expected_columns ||
      begin < 0 || count <= 0 || begin + count > expected_columns)
    throw std::invalid_argument("invalid tensor-parallel column shard: " + name);
  const auto all = index.read_f32(name);
  std::vector<float> result(size_t(rows_count) * count);
  for (int row = 0; row < rows_count; ++row) {
    const auto source = all.begin() + size_t(row) * expected_columns + begin;
    std::copy_n(source, count, result.begin() + size_t(row) * count);
  }
  return result;
}

CudaHalfTensor vector(const SafeTensorIndex& index, const std::string& name, int size) {
  const auto& info = index.at(name);
  if (info.shape.size() != 1 || info.shape[0] != size) throw std::invalid_argument("invalid replicated tensor: " + name);
  return CudaHalfTensor::upload_f32(index.read_f32(name));
}
}  // namespace

QwenTensorParallelLayerWeightsFp16 QwenTensorParallelLayerWeightsFp16::load(
    const SafeTensorIndex& index, int layer, const QwenBlockConfig& config,
    const TensorParallelShard& shard) {
  if (layer < 0 || config.hidden_size <= 0 || config.intermediate_size <= 0 ||
      config.num_attention_heads <= 0 || config.num_key_value_heads <= 0 ||
      config.hidden_size % config.num_attention_heads != 0)
    throw std::invalid_argument("invalid Qwen tensor-parallel layer configuration");
  const int head_dim = config.hidden_size / config.num_attention_heads;
  const int q_begin = shard.attention_head_begin * head_dim;
  const int q_count = shard.attention_head_count * head_dim;
  const int kv_begin = shard.key_value_head_begin * head_dim;
  const int kv_count = shard.key_value_head_count * head_dim;
  if (shard.attention_head_count <= 0 || shard.key_value_head_count <= 0 ||
      shard.intermediate_count <= 0 || q_begin + q_count > config.hidden_size ||
      kv_begin + kv_count > config.num_key_value_heads * head_dim ||
      shard.intermediate_begin + shard.intermediate_count > config.intermediate_size)
    throw std::invalid_argument("invalid Qwen tensor-parallel shard range");

  QwenTensorParallelLayerWeightsFp16 weights;
  weights.input_norm_ = vector(index, name_for(layer, "input_layernorm.weight"), config.hidden_size);
  weights.q_proj_ = CudaHalfTensor::upload_f32(rows(index, name_for(layer, "self_attn.q_proj.weight"), config.hidden_size, config.hidden_size, q_begin, q_count));
  weights.k_proj_ = CudaHalfTensor::upload_f32(rows(index, name_for(layer, "self_attn.k_proj.weight"), config.num_key_value_heads * head_dim, config.hidden_size, kv_begin, kv_count));
  weights.v_proj_ = CudaHalfTensor::upload_f32(rows(index, name_for(layer, "self_attn.v_proj.weight"), config.num_key_value_heads * head_dim, config.hidden_size, kv_begin, kv_count));
  weights.o_proj_ = CudaHalfTensor::upload_f32(columns(index, name_for(layer, "self_attn.o_proj.weight"), config.hidden_size, config.hidden_size, q_begin, q_count));
  weights.post_attention_norm_ = vector(index, name_for(layer, "post_attention_layernorm.weight"), config.hidden_size);
  weights.gate_proj_ = CudaHalfTensor::upload_f32(rows(index, name_for(layer, "mlp.gate_proj.weight"), config.intermediate_size, config.hidden_size, shard.intermediate_begin, shard.intermediate_count));
  weights.up_proj_ = CudaHalfTensor::upload_f32(rows(index, name_for(layer, "mlp.up_proj.weight"), config.intermediate_size, config.hidden_size, shard.intermediate_begin, shard.intermediate_count));
  weights.down_proj_ = CudaHalfTensor::upload_f32(columns(index, name_for(layer, "mlp.down_proj.weight"), config.hidden_size, config.intermediate_size, shard.intermediate_begin, shard.intermediate_count));
  return weights;
}

QwenBlockWeightsFp16 QwenTensorParallelLayerWeightsFp16::view() const noexcept {
  return {&input_norm_, &q_proj_, &k_proj_, &v_proj_, &o_proj_, &post_attention_norm_,
          &gate_proj_, &up_proj_, &down_proj_};
}
}  // namespace aicraft
