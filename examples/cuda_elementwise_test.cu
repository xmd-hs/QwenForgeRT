#include "aicraft/cuda_ops.h"

#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  const std::vector<float> gate{-2.0f, -0.5f, 0.0f, 1.0f, 3.0f};
  const std::vector<float> up{0.5f, 1.0f, -2.0f, 3.0f, -1.0f};
  std::vector<float> output(gate.size()), residual(gate.size());
  float *d_gate = nullptr, *d_up = nullptr, *d_output = nullptr;
  cudaMalloc(&d_gate, gate.size() * sizeof(float)); cudaMalloc(&d_up, up.size() * sizeof(float)); cudaMalloc(&d_output, output.size() * sizeof(float));
  cudaMemcpy(d_gate, gate.data(), gate.size() * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_up, up.data(), up.size() * sizeof(float), cudaMemcpyHostToDevice);
  if (aicraft_launch_swiglu(d_gate, d_up, d_output, static_cast<int>(gate.size()), nullptr) != cudaSuccess ||
      aicraft_launch_residual(d_gate, d_up, d_gate, static_cast<int>(gate.size()), nullptr) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 1;
  cudaMemcpy(output.data(), d_output, output.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(residual.data(), d_gate, residual.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d_gate); cudaFree(d_up); cudaFree(d_output);
  float maximum_error = 0.0f;
  for (size_t i = 0; i < gate.size(); ++i) {
    maximum_error = fmaxf(maximum_error, fabsf(output[i] - gate[i] / (1.0f + expf(-gate[i])) * up[i]));
    maximum_error = fmaxf(maximum_error, fabsf(residual[i] - (gate[i] + up[i])));
  }
  std::cout << "elementwise_max_abs_error=" << maximum_error << '\n';
  return maximum_error < 1e-6f ? 0 : 2;
}
