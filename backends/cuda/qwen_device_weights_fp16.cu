#include "aicraft/qwen_device_weights_fp16.h"
#include <stdexcept>
namespace aicraft { namespace {
CudaHalfTensor load_tensor(const SafeTensorIndex& i, const std::string& n) { return CudaHalfTensor::upload_f32(i.read_f32(n)); }
std::string name_for(int l, const char* s) { return "model.layers." + std::to_string(l) + "." + s; }
}
QwenLayerDeviceWeightsFp16 QwenLayerDeviceWeightsFp16::load(const SafeTensorIndex& i, int l) {
 if (l < 0) throw std::invalid_argument("layer index must be non-negative"); QwenLayerDeviceWeightsFp16 w;
 w.input_norm_=load_tensor(i,name_for(l,"input_layernorm.weight")); w.q_proj_=load_tensor(i,name_for(l,"self_attn.q_proj.weight")); w.k_proj_=load_tensor(i,name_for(l,"self_attn.k_proj.weight")); w.v_proj_=load_tensor(i,name_for(l,"self_attn.v_proj.weight")); w.o_proj_=load_tensor(i,name_for(l,"self_attn.o_proj.weight")); w.post_attention_norm_=load_tensor(i,name_for(l,"post_attention_layernorm.weight")); w.gate_proj_=load_tensor(i,name_for(l,"mlp.gate_proj.weight")); w.up_proj_=load_tensor(i,name_for(l,"mlp.up_proj.weight")); w.down_proj_=load_tensor(i,name_for(l,"mlp.down_proj.weight")); return w;
}
QwenBlockWeightsFp16 QwenLayerDeviceWeightsFp16::view() const noexcept { return {&input_norm_,&q_proj_,&k_proj_,&v_proj_,&o_proj_,&post_attention_norm_,&gate_proj_,&up_proj_,&down_proj_}; }
}
