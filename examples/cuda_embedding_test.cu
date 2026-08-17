#include "aicraft/cuda_ops.h"

#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  constexpr int vocab = 5, hidden = 4, tokens = 3;
  const std::vector<int> ids{3, 1, 4};
  std::vector<float> table(vocab * hidden);
  for (int i = 0; i < static_cast<int>(table.size()); ++i) table[i] = static_cast<float>(i) / 10.0f;
  int* d_ids = nullptr; float *d_table = nullptr, *d_output = nullptr;
  cudaMalloc(&d_ids, ids.size() * sizeof(int)); cudaMalloc(&d_table, table.size() * sizeof(float)); cudaMalloc(&d_output, tokens * hidden * sizeof(float));
  cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_table, table.data(), table.size() * sizeof(float), cudaMemcpyHostToDevice);
  if (aicraft_launch_embedding(d_ids, d_table, d_output, tokens, vocab, hidden, nullptr) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 1;
  std::vector<float> output(tokens * hidden);
  cudaMemcpy(output.data(), d_output, output.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d_ids); cudaFree(d_table); cudaFree(d_output);
  float maximum_error = 0.0f;
  for (int t = 0; t < tokens; ++t) for (int h = 0; h < hidden; ++h)
    maximum_error = fmaxf(maximum_error, fabsf(output[t * hidden + h] - table[ids[t] * hidden + h]));
  std::cout << "embedding_max_abs_error=" << maximum_error << '\n';
  return maximum_error < 1e-6f ? 0 : 2;
}
