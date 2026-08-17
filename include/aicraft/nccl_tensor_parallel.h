#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace aicraft {

// Dynamically loaded NCCL communicator for single-process tensor parallelism.
// Device buffers and streams must belong to the corresponding rank device.
class NcclTensorParallelCommunicator {
 public:
  explicit NcclTensorParallelCommunicator(std::vector<int32_t> device_ids);
  ~NcclTensorParallelCommunicator();
  NcclTensorParallelCommunicator(const NcclTensorParallelCommunicator&) = delete;
  NcclTensorParallelCommunicator& operator=(const NcclTensorParallelCommunicator&) = delete;

  int32_t world_size() const noexcept;
  const std::vector<int32_t>& device_ids() const noexcept;

  // Launches one NCCL all-reduce on every rank in a single group. Every buffer
  // is overwritten in place with the sum across all ranks.
  void all_reduce_sum_fp32(const std::vector<float*>& device_buffers,
                           size_t elements,
                           const std::vector<void*>& streams);
  void all_reduce_sum_fp16(const std::vector<uint16_t*>& device_buffers,
                           size_t elements,
                           const std::vector<void*>& streams);

 private:
  struct State;
  std::unique_ptr<State> state_;
  void all_reduce_sum(const std::vector<void*>& device_buffers, size_t elements,
                      const std::vector<void*>& streams, int nccl_data_type);
};

}  // namespace aicraft
