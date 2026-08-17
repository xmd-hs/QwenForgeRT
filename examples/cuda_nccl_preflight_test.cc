#include "aicraft/nccl_tensor_parallel.h"

#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 1) return 1;
  try {
    aicraft::NcclTensorParallelCommunicator communicator({0, device_count});
    std::cerr << "NCCL accepted an unavailable device\n";
    return 2;
  } catch (const std::invalid_argument& error) {
    std::cout << "nccl_preflight=OK message=" << error.what() << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "unexpected NCCL preflight error: " << error.what() << '\n';
    return 3;
  }
}
