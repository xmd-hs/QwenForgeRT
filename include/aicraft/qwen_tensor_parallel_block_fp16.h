#pragma once

#include "aicraft/nccl_tensor_parallel.h"
#include "aicraft/qwen_block.h"
#include "aicraft/qwen_kv_cache_fp16.h"
#include "aicraft/qwen_tensor_parallel_weights_fp16.h"
#include "aicraft/tensor_parallel.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace aicraft {

// Executes one Qwen layer over replicated hidden states and rank-local weights.
// Each rank owns local Q/K/V heads and local KV cache; projection results are
// reduced before each residual connection.
class QwenTensorParallelBlockExecutorFp16 {
 public:
  QwenTensorParallelBlockExecutorFp16(QwenBlockConfig config, TensorParallelPlan plan);
  ~QwenTensorParallelBlockExecutorFp16();
  QwenTensorParallelBlockExecutorFp16(const QwenTensorParallelBlockExecutorFp16&) = delete;
  QwenTensorParallelBlockExecutorFp16& operator=(const QwenTensorParallelBlockExecutorFp16&) = delete;

  void decode(const std::vector<uint16_t*>& hidden_per_rank,
              const std::vector<const QwenTensorParallelLayerWeightsFp16*>& weights_per_rank,
              const std::vector<QwenKvCacheFp16*>& caches_per_rank,
              int layer, int position);
  void prefill(const std::vector<uint16_t*>& hidden_per_rank,
               int tokens,
               const std::vector<const QwenTensorParallelLayerWeightsFp16*>& weights_per_rank,
               const std::vector<QwenKvCacheFp16*>& caches_per_rank,
               int layer, int position_offset = 0);

  const TensorParallelPlan& plan() const noexcept;
 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace aicraft
