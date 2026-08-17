#pragma once
#include "aicraft/cuda_half_tensor.h"
#include "aicraft/cuda_tensor.h"
#include <cuda_fp16.h>
#include <memory>
#include <mutex>
#include <vector>

namespace aicraft {
class PagedKvPoolFp16 {
 public:
  PagedKvPoolFp16(int layers, int total_pages, int page_tokens, int kv_heads, int head_dim);
  int acquire();
  void retain(int page);
  void release(int page);
  __half* keys() noexcept { return reinterpret_cast<__half*>(keys_.data()); }
  __half* values() noexcept { return reinterpret_cast<__half*>(values_.data()); }
  int layers() const noexcept { return layers_; }
  int page_tokens() const noexcept { return page_tokens_; }
  int kv_heads() const noexcept { return kv_heads_; }
  int head_dim() const noexcept { return head_dim_; }
  int free_pages() const;
 private:
  int layers_, total_pages_, page_tokens_, kv_heads_, head_dim_;
  CudaHalfTensor keys_, values_;
  mutable std::mutex mutex_;
  std::vector<int> free_;
  std::vector<int> references_;
};

class PagedKvCacheFp16 {
 public:
  PagedKvCacheFp16(std::shared_ptr<PagedKvPoolFp16> pool, int max_tokens);
  ~PagedKvCacheFp16();
  PagedKvCacheFp16(const PagedKvCacheFp16&) = delete;
  PagedKvCacheFp16& operator=(const PagedKvCacheFp16&) = delete;
  int ensure(int token_position);
  int attach_prefix(const std::vector<int>& pages);
  std::vector<int> page_ids(int count) const;
  const int* page_table() const noexcept { return reinterpret_cast<const int*>(table_.data()); }
  __half* keys() noexcept { return pool_->keys(); }
  __half* values() noexcept { return pool_->values(); }
  int page_tokens() const noexcept { return pool_->page_tokens(); }
  int max_pages() const noexcept { return int(host_table_.size()); }
  int allocated_pages() const noexcept { return allocated_; }
  const std::shared_ptr<PagedKvPoolFp16>& pool() const noexcept { return pool_; }
 private:
  std::shared_ptr<PagedKvPoolFp16> pool_;
  std::vector<int> host_table_;
  CudaTensor table_;
  int allocated_ = 0;
};
}
