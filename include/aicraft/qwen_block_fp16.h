#pragma once
#include "aicraft/cuda_half_tensor.h"
#include "aicraft/qwen_block.h"
#include "aicraft/qwen_device_weights_fp16.h"
#include "aicraft/qwen_kv_cache_fp16.h"
#include "aicraft/paged_kv_cache_fp16.h"
#include <cstdint>
#include <memory>
#include <vector>
namespace aicraft {
class QwenBatchDecodeMetadataFp16 {
 public:
  QwenBatchDecodeMetadataFp16();
  int prepare(const std::vector<PagedKvCacheFp16*>& caches,
              const std::vector<int>& positions) noexcept;
  int batch() const noexcept { return batch_; }
  int max_pages() const noexcept { return max_pages_; }
  const int* page_tables() const noexcept { return reinterpret_cast<const int*>(tables_.data()); }
  const int* positions() const noexcept { return reinterpret_cast<const int*>(positions_.data()); }
  const std::shared_ptr<PagedKvPoolFp16>& pool() const noexcept { return pool_; }
  uint64_t preparations() const noexcept { return preparations_; }

 private:
  CudaTensor tables_, positions_;
  std::shared_ptr<PagedKvPoolFp16> pool_;
  int batch_ = 0;
  int max_pages_ = 0;
  uint64_t preparations_ = 0;
};

class QwenBlockExecutorFp16 {
 public:
  explicit QwenBlockExecutorFp16(QwenBlockConfig config);
  int decode(__half* hidden, const QwenBlockWeightsFp16& w, __half* cache_k, __half* cache_v, int position) noexcept;
  int prefill(__half* hidden, int tokens, const QwenBlockWeightsFp16& w, __half* cache_k, __half* cache_v, int offset=0) noexcept;
  int decode(__half* hidden,const QwenBlockWeightsFp16& w,PagedKvCacheFp16& cache,int layer,int position) noexcept;
  int decode_graph(__half* hidden,const QwenBlockWeightsFp16& w,PagedKvCacheFp16& cache,int layer,int position) noexcept;
  int decode_batch(__half* hidden,int batch,const QwenBlockWeightsFp16& w,
                   const std::vector<PagedKvCacheFp16*>& caches,int layer,
                   const std::vector<int>& positions) noexcept;
  int decode_batch(__half* hidden, const QwenBlockWeightsFp16& w, int layer,
                   const QwenBatchDecodeMetadataFp16& metadata) noexcept;
  int prefill(__half* hidden,int tokens,const QwenBlockWeightsFp16& w,PagedKvCacheFp16& cache,int layer,int offset=0) noexcept;
  uint64_t graph_captures() const noexcept;
  uint64_t graph_replays() const noexcept;
 private:
  struct GraphState;
  QwenBlockConfig c_; int head_dim_;
  CudaHalfTensor norm_,q_,k_,v_,attn_,proj_,gate_,up_,mlp_;
  CudaHalfTensor batch_norm_,batch_q_,batch_k_,batch_v_,batch_attn_,batch_proj_,batch_gate_,batch_up_,batch_mlp_;
  std::shared_ptr<GraphState> graph_;
};
}
