#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace aicraft {

// Rank-synchronous all-reduce contract. A future NCCL transport can implement
// the same API while this coordinator remains useful for deterministic tests.
class TensorParallelCoordinator {
 public:
  explicit TensorParallelCoordinator(int32_t world_size);
  ~TensorParallelCoordinator();
  TensorParallelCoordinator(const TensorParallelCoordinator&) = delete;
  TensorParallelCoordinator& operator=(const TensorParallelCoordinator&) = delete;

  std::vector<float> all_reduce_sum(int32_t rank, uint64_t step,
                                    const std::vector<float>& values,
                                    std::chrono::milliseconds timeout);
  void fail(std::string message);
  int32_t world_size() const noexcept;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace aicraft
