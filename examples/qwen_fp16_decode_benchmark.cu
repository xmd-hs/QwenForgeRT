#include "aicraft/model_config.h"
#include "aicraft/qwen_block_fp16.h"
#include "aicraft/qwen_device_weights_fp16.h"
#include "aicraft/qwen_kv_cache_fp16.h"
#include "aicraft/safetensors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) { std::cerr << "usage: aicraft_qwen_fp16_decode_benchmark <model-dir> [tokens]\n"; return 1; }
  try {
    const int tokens = argc == 3 ? std::max(1, std::stoi(argv[2])) : 16;
    std::filesystem::path model(argv[1]); auto c=aicraft::load_qwen_config((model/"config.json").string());
    auto index=aicraft::SafeTensorIndex::open((model/"model.safetensors").string()); auto embedding=index.read_f32("model.embed_tokens.weight");
    std::vector<aicraft::QwenLayerDeviceWeightsFp16> weights; std::vector<aicraft::QwenBlockExecutorFp16> blocks;
    aicraft::QwenBlockConfig bc{c.hidden_size,c.intermediate_size,c.num_attention_heads,c.num_key_value_heads,c.rms_norm_eps,c.rope_theta};
    for(int layer=0;layer<c.num_hidden_layers;++layer){weights.push_back(aicraft::QwenLayerDeviceWeightsFp16::load(index,layer));blocks.emplace_back(bc);}
    aicraft::QwenKvCacheFp16 cache(c.num_hidden_layers,tokens+1,c.num_key_value_heads,c.head_dim());
    std::vector<float> host(c.hidden_size); std::copy_n(embedding.data(),c.hidden_size,host.data());
    auto input=aicraft::CudaHalfTensor::upload_f32(host); auto hidden=aicraft::CudaHalfTensor::allocate(c.hidden_size);
    size_t free_bytes=0,total_bytes=0; cudaMemGetInfo(&free_bytes,&total_bytes);
    if(cudaMemcpy(hidden.data(),input.data(),size_t(c.hidden_size)*sizeof(uint16_t),cudaMemcpyDeviceToDevice)!=cudaSuccess)return 2;
    for(int layer=0;layer<c.num_hidden_layers;++layer)if(blocks[layer].decode(reinterpret_cast<__half*>(hidden.data()),weights[layer].view(),cache.key(layer),cache.value(layer),0))return 3;
    if(cudaDeviceSynchronize()!=cudaSuccess)return 3;
    cudaEvent_t start,stop; cudaEventCreate(&start);cudaEventCreate(&stop);std::vector<float> latency;latency.reserve(tokens);
    for(int position=1;position<=tokens;++position){
      if(cudaMemcpy(hidden.data(),input.data(),size_t(c.hidden_size)*sizeof(uint16_t),cudaMemcpyDeviceToDevice)!=cudaSuccess) return 2;
      cudaEventRecord(start);
      for(int layer=0;layer<c.num_hidden_layers;++layer) if(blocks[layer].decode(reinterpret_cast<__half*>(hidden.data()),weights[layer].view(),cache.key(layer),cache.value(layer),position)) return 3;
      cudaEventRecord(stop);cudaEventSynchronize(stop);float ms=0;cudaEventElapsedTime(&ms,start,stop);latency.push_back(ms);
    }
    cudaEventDestroy(start);cudaEventDestroy(stop);const float average=std::accumulate(latency.begin(),latency.end(),0.0f)/tokens;std::sort(latency.begin(),latency.end());
    auto percentile=[&](double p){return latency[std::min(latency.size()-1,size_t(p*(latency.size()-1)))];};
    std::cout<<"qwen_fp16_decode_benchmark=OK layers="<<c.num_hidden_layers<<" tokens="<<tokens<<" avg_ms="<<average<<" p50_ms="<<percentile(0.50)<<" p95_ms="<<percentile(0.95)<<" p99_ms="<<percentile(0.99)<<" tokens_per_s="<<1000.0/average<<" gpu_used_mib="<<(total_bytes-free_bytes)/(1024.0*1024.0)<<'\n';
  } catch(const std::exception&e){std::cerr<<"benchmark failed: "<<e.what()<<'\n';return 4;}
  return 0;
}
