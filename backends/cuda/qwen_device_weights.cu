#include "aicraft/qwen_device_weights.h"

#include <stdexcept>
#include <string>

namespace aicraft {
namespace {
CudaTensor load_tensor(const SafeTensorIndex& index, const std::string& name) {
  return CudaTensor::upload(index.read_f32(name));
}
std::string name_for(int layer, const char* suffix) {
  return "model.layers." + std::to_string(layer) + "." + suffix;
}
}  // namespace

QwenLayerDeviceWeights QwenLayerDeviceWeights::load(const SafeTensorIndex& index, int layer) {
  if (layer < 0) throw std::invalid_argument("layer index must be non-negative");
  QwenLayerDeviceWeights weights;
  weights.input_norm_ = load_tensor(index, name_for(layer, "input_layernorm.weight"));
  weights.q_proj_ = load_tensor(index, name_for(layer, "self_attn.q_proj.weight"));
  weights.k_proj_ = load_tensor(index, name_for(layer, "self_attn.k_proj.weight"));
  weights.v_proj_ = load_tensor(index, name_for(layer, "self_attn.v_proj.weight"));
  weights.o_proj_ = load_tensor(index, name_for(layer, "self_attn.o_proj.weight"));
  weights.post_attention_norm_ = load_tensor(index, name_for(layer, "post_attention_layernorm.weight"));
  weights.gate_proj_ = load_tensor(index, name_for(layer, "mlp.gate_proj.weight"));
  weights.up_proj_ = load_tensor(index, name_for(layer, "mlp.up_proj.weight"));
  weights.down_proj_ = load_tensor(index, name_for(layer, "mlp.down_proj.weight"));
  return weights;
}

QwenBlockWeights QwenLayerDeviceWeights::view() const noexcept {
  return {&input_norm_, &q_proj_, &k_proj_, &v_proj_, &o_proj_, &post_attention_norm_,
          &gate_proj_, &up_proj_, &down_proj_};
}

size_t QwenLayerDeviceWeights::elements() const noexcept {
  return input_norm_.size() + q_proj_.size() + k_proj_.size() + v_proj_.size() + o_proj_.size() +
         post_attention_norm_.size() + gate_proj_.size() + up_proj_.size() + down_proj_.size();
}

}  // namespace aicraft
