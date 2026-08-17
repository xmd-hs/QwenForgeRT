#include "aicraft/cuda_ops.h"
#include "aicraft/cuda_tensor.h"

#include <cuda_runtime.h>

#include <cmath>
#include <iostream>
#include <vector>

int main() {
  try {
    const std::vector<float> logits{0.5f, 9.0f, 3.0f, 7.0f, 8.0f, 1.0f};
    auto input = aicraft::CudaTensor::upload(logits);
    auto argmax = aicraft::CudaTensor::allocate(1);
    auto values = aicraft::CudaTensor::allocate(3);
    auto indices = aicraft::CudaTensor::allocate(3);
    if (aicraft_launch_argmax(input.data(), static_cast<int>(logits.size()),
                              reinterpret_cast<int*>(argmax.data()), nullptr) != cudaSuccess ||
        aicraft_launch_topk(input.data(), static_cast<int>(logits.size()), 3, values.data(),
                            reinterpret_cast<int*>(indices.data()), nullptr) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) return 2;
    int argmax_host = -1;
    cudaMemcpy(&argmax_host, argmax.data(), sizeof(argmax_host), cudaMemcpyDeviceToHost);
    const auto values_host = values.download();
    const auto indices_raw = indices.download();
    const auto* indices_host = reinterpret_cast<const int*>(indices_raw.data());
    if (argmax_host != 1 || indices_host[0] != 1 || indices_host[1] != 4 || indices_host[2] != 3 ||
        std::fabs(values_host[0] - 9.0f) > 1e-5f || std::fabs(values_host[1] - 8.0f) > 1e-5f ||
        std::fabs(values_host[2] - 7.0f) > 1e-5f) return 3;
    std::cout << "cuda_sampling=OK argmax=" << argmax_host << " topk="
              << indices_host[0] << ',' << indices_host[1] << ',' << indices_host[2] << '\n';
  } catch (const std::exception& error) {
    std::cerr << "cuda sampling failed: " << error.what() << '\n';
    return 4;
  }
  return 0;
}
