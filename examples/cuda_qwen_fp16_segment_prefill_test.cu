#include "aicraft/model_config.h"
#include "aicraft/qwen_block_fp16.h"
#include "aicraft/qwen_device_weights_fp16.h"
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
  if(argc!=2) return 1;
  try {
    std::filesystem::path model(argv[1]); auto c=aicraft::load_qwen_config((model/"config.json").string());
    auto index=aicraft::SafeTensorIndex::open((model/"model.safetensors").string()); auto e=index.read_f32("model.embed_tokens.weight");
    std::vector<float> input(size_t(3)*c.hidden_size);
    for(int t=0;t<3;++t) std::copy_n(e.data()+size_t(t)*c.hidden_size,c.hidden_size,input.data()+size_t(t)*c.hidden_size);
    auto all=aicraft::CudaHalfTensor::upload_f32(input); auto split=aicraft::CudaHalfTensor::upload_f32(input);
    auto w=aicraft::QwenLayerDeviceWeightsFp16::load(index,0); aicraft::QwenBlockConfig bc{c.hidden_size,c.intermediate_size,c.num_attention_heads,c.num_key_value_heads,c.rms_norm_eps,c.rope_theta};
    aicraft::QwenBlockExecutorFp16 batch(bc), segmented(bc); aicraft::QwenKvCacheFp16 ca(1,3,c.num_key_value_heads,c.head_dim()), cb(1,3,c.num_key_value_heads,c.head_dim());
    if(batch.prefill(reinterpret_cast<__half*>(all.data()),3,w.view(),ca.key(0),ca.value(0),0) ||
       segmented.decode(reinterpret_cast<__half*>(split.data()),w.view(),cb.key(0),cb.value(0),0) ||
       segmented.prefill(reinterpret_cast<__half*>(split.data())+c.hidden_size,2,w.view(),cb.key(0),cb.value(0),1) || cudaDeviceSynchronize()!=cudaSuccess) return 2;
    auto a=all.download(), b=split.download(); double mx=0;
    for(size_t i=0;i<a.size();++i) mx=std::max(mx,std::abs(double(__half2float(*reinterpret_cast<const __half*>(&a[i])))-double(__half2float(*reinterpret_cast<const __half*>(&b[i])))));
    std::cout<<"qwen_fp16_segment_prefill=OK tokens=3 layer=0 max_abs_error="<<mx<<"\n";
  } catch(const std::exception&e) { std::cerr<<e.what()<<'\n'; return 3; }
  return 0;
}
