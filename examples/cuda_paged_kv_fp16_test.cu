#include "aicraft/cuda_ops.h"
#include "aicraft/paged_kv_cache_fp16.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>
int main(){
 constexpr int L=2,P=2,H=2,D=4,T=5;auto pool=std::make_shared<aicraft::PagedKvPoolFp16>(L,8,P,H,D);int initial=pool->free_pages();
 std::unique_ptr<aicraft::PagedKvCacheFp16> shared;
 {aicraft::PagedKvCacheFp16 cache(pool,T);std::vector<float> host(T*H*D);for(size_t i=0;i<host.size();++i)host[i]=float(i)*.01f;
  auto input=aicraft::CudaHalfTensor::upload_f32(host),outk=aicraft::CudaHalfTensor::allocate(host.size()),outv=aicraft::CudaHalfTensor::allocate(host.size());
  for(int token=0;token<T;++token)if(cache.ensure(token))return 1;
  if(cache.allocated_pages()!=3||aicraft_launch_paged_kv_append_fp16(reinterpret_cast<const __half*>(input.data()),reinterpret_cast<const __half*>(input.data()),cache.keys(),cache.values(),cache.page_table(),L,1,P,T,H,D,0,nullptr)!=cudaSuccess||
    aicraft_launch_paged_kv_read_fp16(cache.keys(),cache.values(),reinterpret_cast<__half*>(outk.data()),reinterpret_cast<__half*>(outv.data()),cache.page_table(),L,1,P,T,H,D,0,nullptr)!=cudaSuccess||cudaDeviceSynchronize()!=cudaSuccess)return 2;
  auto raw=outk.download();double maximum=0;for(size_t i=0;i<host.size();++i)maximum=std::max(maximum,std::abs(double(host[i])-double(__half2float(*reinterpret_cast<const __half*>(&raw[i])))));
  if(maximum>.001)return 3;shared=std::make_unique<aicraft::PagedKvCacheFp16>(pool,T);if(shared->attach_prefix(cache.page_ids(3)))return 4;
  std::cout<<"paged_kv_fp16=OK pages="<<cache.allocated_pages()<<" max_abs_error="<<maximum<<" free_during="<<pool->free_pages()<<'\n';}
 if(pool->free_pages()!=initial-3)return 5;shared.reset();if(pool->free_pages()!=initial)return 6;std::cout<<"paged_kv_reclaim=OK free_pages="<<pool->free_pages()<<'\n';return 0;}
