#include "aicraft/paged_kv_cache_fp16.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace aicraft {
PagedKvPoolFp16::PagedKvPoolFp16(int layers,int total_pages,int page_tokens,int kv_heads,int head_dim)
  : layers_(layers),total_pages_(total_pages),page_tokens_(page_tokens),kv_heads_(kv_heads),head_dim_(head_dim),
    keys_(CudaHalfTensor::allocate(size_t(layers)*total_pages*page_tokens*kv_heads*head_dim)),
    values_(CudaHalfTensor::allocate(size_t(layers)*total_pages*page_tokens*kv_heads*head_dim)),free_(total_pages),references_(total_pages,0) {
  if(layers<=0||total_pages<=0||page_tokens<=0||kv_heads<=0||head_dim<=0)throw std::invalid_argument("invalid paged KV pool shape");
  std::iota(free_.rbegin(),free_.rend(),0);
}
int PagedKvPoolFp16::acquire(){std::lock_guard<std::mutex> lock(mutex_);if(free_.empty())return -1;int page=free_.back();free_.pop_back();references_[page]=1;return page;}
void PagedKvPoolFp16::retain(int page){if(page<0||page>=total_pages_)throw std::invalid_argument("invalid KV page");std::lock_guard<std::mutex> lock(mutex_);if(references_[page]<=0)throw std::runtime_error("retaining free KV page");++references_[page];}
void PagedKvPoolFp16::release(int page){if(page<0||page>=total_pages_)return;std::lock_guard<std::mutex> lock(mutex_);if(references_[page]<=0)return;if(--references_[page]==0)free_.push_back(page);}
int PagedKvPoolFp16::free_pages()const{std::lock_guard<std::mutex> lock(mutex_);return int(free_.size());}
PagedKvCacheFp16::PagedKvCacheFp16(std::shared_ptr<PagedKvPoolFp16> pool,int max_tokens)
  :pool_(std::move(pool)),host_table_((max_tokens+pool_->page_tokens()-1)/pool_->page_tokens(),-1),table_(CudaTensor::allocate(host_table_.size())){
  if(max_tokens<=0)throw std::invalid_argument("invalid paged KV request length");
  cudaMemcpy(table_.data(),host_table_.data(),host_table_.size()*sizeof(int),cudaMemcpyHostToDevice);
}
PagedKvCacheFp16::~PagedKvCacheFp16(){for(int page:host_table_)if(page>=0)pool_->release(page);}
int PagedKvCacheFp16::ensure(int token_position){
  if(token_position<0)return 1;int logical=token_position/pool_->page_tokens();if(logical>=int(host_table_.size()))return 1;
  if(host_table_[logical]>=0)return 0;int physical=pool_->acquire();if(physical<0)return 2;host_table_[logical]=physical;++allocated_;
  return cudaMemcpy(reinterpret_cast<int*>(table_.data())+logical,&physical,sizeof(int),cudaMemcpyHostToDevice)==cudaSuccess?0:3;
}
int PagedKvCacheFp16::attach_prefix(const std::vector<int>& pages){
 if(allocated_||pages.size()>host_table_.size())return 1;for(size_t i=0;i<pages.size();++i){pool_->retain(pages[i]);host_table_[i]=pages[i];++allocated_;}
 return cudaMemcpy(table_.data(),host_table_.data(),host_table_.size()*sizeof(int),cudaMemcpyHostToDevice)==cudaSuccess?0:2;
}
std::vector<int> PagedKvCacheFp16::page_ids(int count)const{if(count<0)count=0;count=std::min(count,allocated_);return std::vector<int>(host_table_.begin(),host_table_.begin()+count);}
}

__global__ void paged_append(const __half*k,const __half*v,__half*pk,__half*pv,const int*table,int layers,int layer,int page_tokens,int tokens,int heads,int dim,int offset){
 int i=blockIdx.x*blockDim.x+threadIdx.x,total=tokens*heads*dim;if(i>=total)return;int t=i/(heads*dim),r=i%(heads*dim),position=offset+t;
 int page=table[position/page_tokens],inside=position%page_tokens;size_t base=(size_t(page)*layers+layer)*page_tokens*heads*dim;
 pk[base+size_t(inside)*heads*dim+r]=k[i];pv[base+size_t(inside)*heads*dim+r]=v[i];
}
__global__ void paged_read(const __half*pk,const __half*pv,__half*k,__half*v,const int*table,int layers,int layer,int page_tokens,int tokens,int heads,int dim,int offset){
 int i=blockIdx.x*blockDim.x+threadIdx.x,total=tokens*heads*dim;if(i>=total)return;int t=i/(heads*dim),r=i%(heads*dim),position=offset+t;
 int page=table[position/page_tokens],inside=position%page_tokens;size_t base=(size_t(page)*layers+layer)*page_tokens*heads*dim;
 k[i]=pk[base+size_t(inside)*heads*dim+r];v[i]=pv[base+size_t(inside)*heads*dim+r];
}
extern "C" cudaError_t aicraft_launch_paged_kv_append_fp16(const __half*k,const __half*v,__half*pk,__half*pv,const int*table,int layers,int layer,int page_tokens,int tokens,int heads,int dim,int offset,cudaStream_t stream){
 int total=tokens*heads*dim;if(!k||!v||!pk||!pv||!table||layers<=0||layer<0||layer>=layers||page_tokens<=0||tokens<=0||heads<=0||dim<=0||offset<0)return cudaErrorInvalidValue;
 paged_append<<<(total+255)/256,256,0,stream>>>(k,v,pk,pv,table,layers,layer,page_tokens,tokens,heads,dim,offset);return cudaGetLastError();}
extern "C" cudaError_t aicraft_launch_paged_kv_read_fp16(const __half*pk,const __half*pv,__half*k,__half*v,const int*table,int layers,int layer,int page_tokens,int tokens,int heads,int dim,int offset,cudaStream_t stream){
 int total=tokens*heads*dim;if(!k||!v||!pk||!pv||!table||layers<=0||layer<0||layer>=layers||page_tokens<=0||tokens<=0||heads<=0||dim<=0||offset<0)return cudaErrorInvalidValue;
 paged_read<<<(total+255)/256,256,0,stream>>>(pk,pv,k,v,table,layers,layer,page_tokens,tokens,heads,dim,offset);return cudaGetLastError();}
__global__ void paged_append_batch(const __half*k,const __half*v,__half*pk,__half*pv,const int*tables,const int*positions,int batch,int max_pages,int layers,int layer,int page_tokens,int heads,int dim){int i=blockIdx.x*blockDim.x+threadIdx.x,total=batch*heads*dim;if(i>=total)return;int item=i/(heads*dim),r=i%(heads*dim),position=positions[item],page=tables[item*max_pages+position/page_tokens],inside=position%page_tokens;size_t base=(size_t(page)*layers+layer)*page_tokens*heads*dim+size_t(inside)*heads*dim;pk[base+r]=k[i];pv[base+r]=v[i];}
extern "C" cudaError_t aicraft_launch_paged_kv_append_batch_fp16(const __half*k,const __half*v,__half*pk,__half*pv,const int*tables,const int*positions,int batch,int max_pages,int layers,int layer,int page_tokens,int heads,int dim,cudaStream_t stream){int total=batch*heads*dim;if(!k||!v||!pk||!pv||!tables||!positions||batch<=0||max_pages<=0||layers<=0||layer<0||layer>=layers||page_tokens<=0||heads<=0||dim<=0)return cudaErrorInvalidValue;paged_append_batch<<<(total+255)/256,256,0,stream>>>(k,v,pk,pv,tables,positions,batch,max_pages,layers,layer,page_tokens,heads,dim);return cudaGetLastError();}
