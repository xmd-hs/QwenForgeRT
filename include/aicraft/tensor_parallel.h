#pragma once

#include <cstdint>
#include <vector>

namespace aicraft {

struct TensorParallelConfig {
  int32_t world_size = 1;
  std::vector<int32_t> device_ids;
  int32_t attention_heads = 0;
  int32_t key_value_heads = 0;
  int32_t intermediate_size = 0;
};

struct TensorParallelShard {
  int32_t rank = 0;
  int32_t device_id = 0;
  int32_t attention_head_begin = 0;
  int32_t attention_head_count = 0;
  int32_t key_value_head_begin = 0;
  int32_t key_value_head_count = 0;
  int32_t intermediate_begin = 0;
  int32_t intermediate_count = 0;
};

// Defines the static ownership of row-parallel Q/K/V and MLP weights. The
// collective transport is intentionally outside this type.
class TensorParallelPlan {
 public:
  static TensorParallelPlan create(const TensorParallelConfig& config);

  int32_t world_size() const noexcept { return static_cast<int32_t>(shards_.size()); }
  const TensorParallelShard& shard(int32_t rank) const;
  const std::vector<TensorParallelShard>& shards() const noexcept { return shards_; }

 private:
  std::vector<TensorParallelShard> shards_;
};

}  // namespace aicraft
