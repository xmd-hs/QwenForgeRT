#include "aicraft/tensor_parallel.h"

#include <iostream>
#include <stdexcept>

int main() {
  const auto plan = aicraft::TensorParallelPlan::create({2, {3, 7}, 14, 2, 11008});
  const auto& first = plan.shard(0);
  const auto& second = plan.shard(1);
  if (plan.world_size() != 2 || first.device_id != 3 || second.device_id != 7 ||
      first.attention_head_begin != 0 || first.attention_head_count != 7 ||
      second.attention_head_begin != 7 || second.key_value_head_begin != 1 ||
      second.intermediate_begin != 5504) return 1;
  bool rejected = false;
  try { (void)aicraft::TensorParallelPlan::create({2, {0, 0}, 14, 2, 11008}); }
  catch (const std::invalid_argument&) { rejected = true; }
  if (!rejected) return 2;
  rejected = false;
  try { (void)aicraft::TensorParallelPlan::create({3, {0, 1, 2}, 14, 2, 11008}); }
  catch (const std::invalid_argument&) { rejected = true; }
  if (!rejected) return 3;
  std::cout << "tensor_parallel_plan=OK world_size=2 heads_per_rank=7 kv_heads_per_rank=1\n";
  return 0;
}
