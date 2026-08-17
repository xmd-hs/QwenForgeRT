#include "aicraft/model_config.h"
#include "aicraft/paged_kv_cache_fp16.h"
#include "aicraft/qwen_block_fp16.h"
#include "aicraft/qwen_device_weights_fp16.h"
#include "aicraft/safetensors.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <vector>

static std::vector<float> embedding(const std::vector<float>&table,int token,int hidden){return std::vector<float>(table.begin()+size_t(token)*hidden,table.begin()+size_t(token+1)*hidden);}
static float difference(const std::vector<uint16_t>&a,const std::vector<uint16_t>&b,size_t offset){float e=0;for(size_t i=0;i<a.size();++i)e=std::max(e,std::abs(__half2float(__ushort_as_half(a[i]))-__half2float(__ushort_as_half(b[offset+i]))));return e;}
int main(int argc,char**argv){if(argc!=2)return 1;try{std::filesystem::path model(argv[1]);auto c=aicraft::load_qwen_config((model/"config.json").string());auto index=aicraft::SafeTensorIndex::open((model/"model.safetensors").string());auto table=index.read_f32("model.embed_tokens.weight");auto w=aicraft::QwenLayerDeviceWeightsFp16::load(index,0);aicraft::QwenBlockConfig bc{c.hidden_size,c.intermediate_size,c.num_attention_heads,c.num_key_value_heads,c.rms_norm_eps,c.rope_theta};auto pool=std::make_shared<aicraft::PagedKvPoolFp16>(c.num_hidden_layers,8,16,c.num_key_value_heads,c.head_dim());
 aicraft::PagedKvCacheFp16 ref0(pool,2),ref1(pool,2),bat0(pool,2),bat1(pool,2);aicraft::QwenBlockExecutorFp16 r0(bc),r1(bc),seed(bc),batcher(bc);auto seed_ref=aicraft::CudaHalfTensor::upload_f32(embedding(table,151643,c.hidden_size)),seed_batch=aicraft::CudaHalfTensor::upload_f32(embedding(table,151643,c.hidden_size));if(seed.decode(reinterpret_cast<__half*>(seed_ref.data()),w.view(),ref1,0,0)||seed.decode(reinterpret_cast<__half*>(seed_batch.data()),w.view(),bat1,0,0))return 2;
 auto h0=embedding(table,9707,c.hidden_size),h1=embedding(table,3838,c.hidden_size);auto d0=aicraft::CudaHalfTensor::upload_f32(h0),d1=aicraft::CudaHalfTensor::upload_f32(h1);if(r0.decode(reinterpret_cast<__half*>(d0.data()),w.view(),ref0,0,0)||r1.decode(reinterpret_cast<__half*>(d1.data()),w.view(),ref1,0,1))return 3;std::vector<float>joined=h0;joined.insert(joined.end(),h1.begin(),h1.end());auto db=aicraft::CudaHalfTensor::upload_f32(joined);std::vector<aicraft::PagedKvCacheFp16*>caches{&bat0,&bat1};aicraft::QwenBatchDecodeMetadataFp16 metadata;if(metadata.prepare(caches,{0,1})||metadata.preparations()!=1||batcher.decode_batch(reinterpret_cast<__half*>(db.data()),w.view(),0,metadata))return 4;
 auto a=d0.download(),b=d1.download(),got=db.download();float e0=difference(a,got,0),e1=difference(b,got,a.size());auto other_pool=std::make_shared<aicraft::PagedKvPoolFp16>(c.num_hidden_layers,2,16,c.num_key_value_heads,c.head_dim());aicraft::PagedKvCacheFp16 other(other_pool,2);if(metadata.prepare(caches,{0})==0||metadata.prepare({&bat0,&other},{0,0})==0||metadata.preparations()!=1)return 5;std::cout<<"qwen_fp16_batch_decode=OK batch=2 positions=0,1 metadata_preparations="<<metadata.preparations()<<" max_abs_error="<<std::max(e0,e1)<<'\n';return std::max(e0,e1)<=0.001f?0:6;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 7;}}
