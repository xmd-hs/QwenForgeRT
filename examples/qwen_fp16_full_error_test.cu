#include "aicraft/model_config.h"
#include "aicraft/cuda_ops.h"
#include "aicraft/qwen_block.h"
#include "aicraft/qwen_block_fp16.h"
#include "aicraft/qwen_device_weights.h"
#include "aicraft/qwen_device_weights_fp16.h"
#include "aicraft/qwen_kv_cache.h"
#include "aicraft/qwen_kv_cache_fp16.h"
#include "aicraft/safetensors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <vector>
int main(int argc,char**argv) {
  if(argc!=2){std::cerr<<"usage: aicraft_qwen_fp16_full_error_test <model-dir>\n";return 1;}
  try {
    std::filesystem::path model(argv[1]);auto c=aicraft::load_qwen_config((model/"config.json").string());auto index=aicraft::SafeTensorIndex::open((model/"model.safetensors").string());auto embedding=index.read_f32("model.embed_tokens.weight");
    std::vector<float> input(embedding.begin(),embedding.begin()+c.hidden_size);auto fp32=aicraft::CudaTensor::upload(input);auto fp16=aicraft::CudaHalfTensor::upload_f32(input);
    aicraft::QwenBlockConfig bc{c.hidden_size,c.intermediate_size,c.num_attention_heads,c.num_key_value_heads,c.rms_norm_eps,c.rope_theta};
    aicraft::QwenKvCache cache32(c.num_hidden_layers,1,c.num_key_value_heads,c.head_dim());aicraft::QwenKvCacheFp16 cache16(c.num_hidden_layers,1,c.num_key_value_heads,c.head_dim());
    for(int layer=0;layer<c.num_hidden_layers;++layer){
      auto w32=aicraft::QwenLayerDeviceWeights::load(index,layer);auto w16=aicraft::QwenLayerDeviceWeightsFp16::load(index,layer);aicraft::QwenBlockExecutor b32(bc);aicraft::QwenBlockExecutorFp16 b16(bc);
      if(b32.decode(fp32.data(),w32.view(),cache32.key(layer),cache32.value(layer),0)||b16.decode(reinterpret_cast<__half*>(fp16.data()),w16.view(),cache16.key(layer),cache16.value(layer),0)||cudaDeviceSynchronize()!=cudaSuccess)return 2;
    }
    auto a=fp32.download();auto raw=fp16.download();double maximum=0,mean=0;for(size_t i=0;i<a.size();++i){double e=std::abs(double(a[i])-double(__half2float(*reinterpret_cast<const __half*>(&raw[i]))));maximum=std::max(maximum,e);mean+=e;}mean/=a.size();
    auto final_norm32=aicraft::CudaTensor::upload(index.read_f32("model.norm.weight"));auto final_norm16=aicraft::CudaHalfTensor::upload_f32(index.read_f32("model.norm.weight"));
    auto lm32=aicraft::CudaTensor::upload(embedding);auto lm16=aicraft::CudaHalfTensor::upload_f32(embedding);auto normalized32=aicraft::CudaTensor::allocate(c.hidden_size);auto normalized16=aicraft::CudaHalfTensor::allocate(c.hidden_size);auto logits32=aicraft::CudaTensor::allocate(c.vocab_size);auto logits16=aicraft::CudaHalfTensor::allocate(c.vocab_size);auto id32=aicraft::CudaTensor::allocate(1);auto id16=aicraft::CudaTensor::allocate(1);
    if(aicraft_launch_rmsnorm(fp32.data(),final_norm32.data(),normalized32.data(),c.hidden_size,c.rms_norm_eps,nullptr)!=cudaSuccess||aicraft_launch_linear(normalized32.data(),lm32.data(),logits32.data(),1,c.hidden_size,c.vocab_size,nullptr)!=cudaSuccess||aicraft_launch_rmsnorm_fp16(reinterpret_cast<const __half*>(fp16.data()),reinterpret_cast<const __half*>(final_norm16.data()),reinterpret_cast<__half*>(normalized16.data()),c.hidden_size,c.rms_norm_eps,nullptr)!=cudaSuccess||aicraft_launch_linear_fp16(reinterpret_cast<const __half*>(normalized16.data()),reinterpret_cast<const __half*>(lm16.data()),reinterpret_cast<__half*>(logits16.data()),1,c.hidden_size,c.vocab_size,nullptr)!=cudaSuccess||aicraft_launch_argmax(logits32.data(),c.vocab_size,reinterpret_cast<int*>(id32.data()),nullptr)!=cudaSuccess||aicraft_launch_argmax_fp16(reinterpret_cast<const __half*>(logits16.data()),c.vocab_size,reinterpret_cast<int*>(id16.data()),nullptr)!=cudaSuccess||cudaDeviceSynchronize()!=cudaSuccess)return 3;
    int32_t token32=0,token16=0;cudaMemcpy(&token32,id32.data(),sizeof(token32),cudaMemcpyDeviceToHost);cudaMemcpy(&token16,id16.data(),sizeof(token16),cudaMemcpyDeviceToHost);auto l32=logits32.download();auto l16=logits16.download();double logits_max=0,logits_mean=0;for(size_t i=0;i<l32.size();++i){double e=std::abs(double(l32[i])-double(__half2float(*reinterpret_cast<const __half*>(&l16[i]))));logits_max=std::max(logits_max,e);logits_mean+=e;}logits_mean/=l32.size();
    std::cout<<"qwen_fp16_full_error=OK layers="<<c.num_hidden_layers<<" hidden_max_abs_error="<<maximum<<" hidden_mean_abs_error="<<mean<<" logits_max_abs_error="<<logits_max<<" logits_mean_abs_error="<<logits_mean<<" fp32_token="<<token32<<" fp16_token="<<token16<<" greedy_match="<<(token32==token16)<<'\n';if(token32!=token16)return 4;
  }catch(const std::exception&e){std::cerr<<"full error test failed: "<<e.what()<<'\n';return 3;}return 0;
}
