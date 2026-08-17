#include "aicraft/tensor_parallel.h"

#include <stdexcept>
#include <unordered_set>

namespace aicraft {

TensorParallelPlan TensorParallelPlan::create(const TensorParallelConfig& config) {
  if (config.world_size <= 0) throw std::invalid_argument("tensor parallel world size must be positive");
  if (static_cast<int32_t>(config.device_ids.size()) != config.world_size)
    throw std::invalid_argument("tensor parallel device count must equal world size");
  if (config.attention_heads <= 0 || config.key_value_heads <= 0 || config.intermediate_size <= 0)
    throw std::invalid_argument("tensor parallel dimensions must be positive");
  if (config.attention_heads % config.world_size != 0 ||
      config.key_value_heads % config.world_size != 0 ||
      config.intermediate_size % config.world_size != 0)
    throw std::invalid_argument("tensor parallel dimensions must divide evenly across ranks");

  std::unordered_set<int32_t> seen;
  TensorParallelPlan plan;
  plan.shards_.reserve(config.world_size);
  const int32_t attention_count = config.attention_heads / config.world_size;
  const int32_t key_value_count = config.key_value_heads / config.world_size;
  const int32_t intermediate_count = config.intermediate_size / config.world_size;
  for (int32_t rank = 0; rank < config.world_size; ++rank) {
    const int32_t device_id = config.device_ids[rank];
    if (device_id < 0 || !seen.insert(device_id).second)
      throw std::invalid_argument("tensor parallel device IDs must be unique non-negative values");
    plan.shards_.push_back({rank, device_id, rank * attention_count, attention_count,
                            rank * key_value_count, key_value_count,
                            rank * intermediate_count, intermediate_count});
  }
  return plan;
}

const TensorParallelShard& TensorParallelPlan::shard(int32_t rank) const {
  if (rank < 0 || rank >= world_size()) throw std::out_of_range("tensor parallel rank is out of range");
  return shards_[rank];
}

}  // namespace aicraft
