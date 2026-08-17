#include "aicraft/model_config.h"
#include "aicraft/paged_kv_cache_fp16.h"
#include "aicraft/qwen_block_fp16.h"
#include "aicraft/qwen_device_weights_fp16.h"
#include "aicraft/safetensors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <vector>
#include <cstdlib>

int main(int argc,char**argv){if(argc!=2)return 1;try{
 const std::filesystem::path model(argv[1]);auto c=aicraft::load_qwen_config((model/"config.json").string());auto index=aicraft::SafeTensorIndex::open((model/"model.safetensors").string());
 auto embedding=index.read_f32("model.embed_tokens.weight");std::vector<float>input(c.hidden_size);std::copy_n(embedding.data()+size_t(151643)*c.hidden_size,c.hidden_size,input.data());
 auto regular=aicraft::CudaHalfTensor::upload_f32(input),captured=aicraft::CudaHalfTensor::upload_f32(input);auto weights=aicraft::QwenLayerDeviceWeightsFp16::load(index,0);
 auto pool=std::make_shared<aicraft::PagedKvPoolFp16>(c.num_hidden_layers,4,16,c.num_key_value_heads,c.head_dim());aicraft::PagedKvCacheFp16 cache_a(pool,1),cache_b(pool,1);
 aicraft::QwenBlockConfig bc{c.hidden_size,c.intermediate_size,c.num_attention_heads,c.num_key_value_heads,c.rms_norm_eps,c.rope_theta};aicraft::QwenBlockExecutorFp16 block_a(bc),block_b(bc);
 if(block_a.decode(reinterpret_cast<__half*>(regular.data()),weights.view(),cache_a,0,0)||block_b.decode_graph(reinterpret_cast<__half*>(captured.data()),weights.view(),cache_b,0,0))return 2;
 auto a=regular.download(),b=captured.download();float error=0;for(size_t i=0;i<a.size();++i)error=std::max(error,std::abs(__half2float(__ushort_as_half(a[i]))-__half2float(__ushort_as_half(b[i]))));if(error!=0||block_b.graph_captures()!=1)return 3;
 if(block_b.decode_graph(reinterpret_cast<__half*>(captured.data()),weights.view(),cache_b,0,0)||block_b.graph_replays()!=1)return 5;
#ifdef _WIN32
 _putenv_s("AICRAFT_DISABLE_CUDA_GRAPH","1");
#else
 setenv("AICRAFT_DISABLE_CUDA_GRAPH","1",1);
#endif
 auto fallback=aicraft::CudaHalfTensor::upload_f32(input);aicraft::PagedKvCacheFp16 cache_c(pool,1);aicraft::QwenBlockExecutorFp16 block_c(bc);
 if(block_c.decode_graph(reinterpret_cast<__half*>(fallback.data()),weights.view(),cache_c,0,0)||block_c.graph_captures()!=0)return 6;
 auto f=fallback.download();float fallback_error=0;for(size_t i=0;i<a.size();++i)fallback_error=std::max(fallback_error,std::abs(__half2float(__ushort_as_half(a[i]))-__half2float(__ushort_as_half(f[i]))));if(fallback_error!=0)return 7;
 std::cout<<"qwen_fp16_graph=OK captures="<<block_b.graph_captures()<<" replays="<<block_b.graph_replays()<<" max_abs_error="<<error<<" fallback_error="<<fallback_error<<'\n';return 0;
 }catch(const std::exception&e){std::cerr<<"qwen fp16 graph failed: "<<e.what()<<'\n';return 6;}}
