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
int main(int argc,char**argv) {
  if(argc<2||argc>4){std::cerr<<"usage: aicraft_qwen_fp16_prefill_benchmark <model-dir> [tokens] [iterations]\n";return 1;}
  try {
    int tokens=argc>=3?std::max(2,std::stoi(argv[2])):8;int iterations=argc==4?std::max(1,std::stoi(argv[3])):5; std::filesystem::path model(argv[1]);
    auto c=aicraft::load_qwen_config((model/"config.json").string()); auto index=aicraft::SafeTensorIndex::open((model/"model.safetensors").string()); auto embedding=index.read_f32("model.embed_tokens.weight");
    std::vector<aicraft::QwenLayerDeviceWeightsFp16> weights;std::vector<aicraft::QwenBlockExecutorFp16> blocks; aicraft::QwenBlockConfig bc{c.hidden_size,c.intermediate_size,c.num_attention_heads,c.num_key_value_heads,c.rms_norm_eps,c.rope_theta};
    for(int l=0;l<c.num_hidden_layers;++l){weights.push_back(aicraft::QwenLayerDeviceWeightsFp16::load(index,l));blocks.emplace_back(bc);}
    std::vector<float> host(size_t(tokens)*c.hidden_size);for(int t=0;t<tokens;++t)std::copy_n(embedding.data()+size_t(t)*c.hidden_size,c.hidden_size,host.data()+size_t(t)*c.hidden_size);
    auto input=aicraft::CudaHalfTensor::upload_f32(host);auto hidden=aicraft::CudaHalfTensor::allocate(size_t(tokens)*c.hidden_size);aicraft::QwenKvCacheFp16 cache(c.num_hidden_layers,tokens,c.num_key_value_heads,c.head_dim());size_t free_bytes=0,total_bytes=0;cudaMemGetInfo(&free_bytes,&total_bytes);
    auto run=[&](){if(cudaMemcpy(hidden.data(),input.data(),host.size()*sizeof(uint16_t),cudaMemcpyDeviceToDevice)!=cudaSuccess)return false;for(int l=0;l<c.num_hidden_layers;++l)if(blocks[l].prefill(reinterpret_cast<__half*>(hidden.data()),tokens,weights[l].view(),cache.key(l),cache.value(l),0))return false;return true;};
    if(!run()||cudaDeviceSynchronize()!=cudaSuccess)return 2;cudaEvent_t start,stop;cudaEventCreate(&start);cudaEventCreate(&stop);std::vector<float> latency;latency.reserve(iterations);
    for(int i=0;i<iterations;++i){if(cudaMemcpy(hidden.data(),input.data(),host.size()*sizeof(uint16_t),cudaMemcpyDeviceToDevice)!=cudaSuccess)return 2;cudaEventRecord(start);for(int l=0;l<c.num_hidden_layers;++l)if(blocks[l].prefill(reinterpret_cast<__half*>(hidden.data()),tokens,weights[l].view(),cache.key(l),cache.value(l),0))return 2;cudaEventRecord(stop);cudaEventSynchronize(stop);float ms=0;cudaEventElapsedTime(&ms,start,stop);latency.push_back(ms);}
    cudaEventDestroy(start);cudaEventDestroy(stop);float average=std::accumulate(latency.begin(),latency.end(),0.0f)/iterations;std::sort(latency.begin(),latency.end());auto pct=[&](double p){return latency[std::min(latency.size()-1,size_t(p*(latency.size()-1)))];};
    std::cout<<"qwen_fp16_prefill_benchmark=OK layers="<<c.num_hidden_layers<<" tokens="<<tokens<<" iterations="<<iterations<<" avg_ms="<<average<<" p50_ms="<<pct(.5)<<" p95_ms="<<pct(.95)<<" p99_ms="<<pct(.99)<<" prefill_tokens_per_s="<<(1000.0*tokens/average)<<" gpu_used_mib="<<(total_bytes-free_bytes)/(1024.0*1024.0)<<'\n';
  }catch(const std::exception&e){std::cerr<<"benchmark failed: "<<e.what()<<'\n';return 3;}return 0;
}
