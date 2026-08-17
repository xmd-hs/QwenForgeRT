#include "aicraft/cuda_ops.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  constexpr int heads = 2, kv_heads = 1, tokens = 2, dim = 4;
  std::vector<float> q(heads * tokens * dim, 0.0f), k(kv_heads * tokens * dim, 0.0f);
  for (int i = 0; i < static_cast<int>(q.size()); ++i) q[i] = 0.1f * (i + 1);
  for (int i = 0; i < static_cast<int>(k.size()); ++i) k[i] = -0.1f * (i + 1);
  const std::vector<float> q_reference = q, k_reference = k;
  float *d_q = nullptr, *d_k = nullptr;
  cudaMalloc(&d_q, q.size() * sizeof(float)); cudaMalloc(&d_k, k.size() * sizeof(float));
  cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_k, k.data(), k.size() * sizeof(float), cudaMemcpyHostToDevice);
  if (aicraft_launch_rope(d_q, d_k, heads, kv_heads, tokens, dim, 1, 10000.0f, nullptr) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 1;
  cudaMemcpy(q.data(), d_q, q.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(k.data(), d_k, k.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d_q); cudaFree(d_k);
  auto maximum_error = [&](const std::vector<float>& actual, const std::vector<float>& reference, int count_heads) {
    float result = 0.0f;
    for (int h = 0; h < count_heads; ++h) for (int t = 0; t < tokens; ++t) for (int pair = 0; pair < dim / 2; ++pair) {
      const int index = (t * count_heads + h) * dim + pair * 2;
      const float angle = (1 + t) * powf(10000.0f, -static_cast<float>(2 * pair) / dim);
      const float x = reference[index], y = reference[index + 1];
      result = fmaxf(result, fabsf(actual[index] - (x * cosf(angle) - y * sinf(angle))));
      result = fmaxf(result, fabsf(actual[index + 1] - (x * sinf(angle) + y * cosf(angle))));
    }
    return result;
  };
  const float q_error = maximum_error(q, q_reference, heads);
  const float k_error = maximum_error(k, k_reference, kv_heads);
  std::vector<__half> q_half(q_reference.size()), k_half(k_reference.size());
  for (size_t index = 0; index < q_half.size(); ++index) q_half[index] = __float2half(q_reference[index]);
  for (size_t index = 0; index < k_half.size(); ++index) k_half[index] = __float2half(k_reference[index]);
  __half *d_q_half = nullptr, *d_k_half = nullptr;
  cudaMalloc(&d_q_half, q_half.size() * sizeof(__half)); cudaMalloc(&d_k_half, k_half.size() * sizeof(__half));
  cudaMemcpy(d_q_half, q_half.data(), q_half.size() * sizeof(__half), cudaMemcpyHostToDevice);
  cudaMemcpy(d_k_half, k_half.data(), k_half.size() * sizeof(__half), cudaMemcpyHostToDevice);
  if (aicraft_launch_rope_fp16(d_q_half, d_k_half, heads, kv_heads, tokens, dim, 1, 10000.0f, nullptr) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 1;
  cudaMemcpy(q_half.data(), d_q_half, q_half.size() * sizeof(__half), cudaMemcpyDeviceToHost);
  cudaMemcpy(k_half.data(), d_k_half, k_half.size() * sizeof(__half), cudaMemcpyDeviceToHost);
  cudaFree(d_q_half); cudaFree(d_k_half);
  std::vector<float> q_half_actual(q_half.size()), k_half_actual(k_half.size()), q_half_reference(q_half.size()), k_half_reference(k_half.size());
  for (size_t index = 0; index < q_half.size(); ++index) { q_half_actual[index] = __half2float(q_half[index]); q_half_reference[index] = __half2float(__float2half(q_reference[index])); }
  for (size_t index = 0; index < k_half.size(); ++index) { k_half_actual[index] = __half2float(k_half[index]); k_half_reference[index] = __half2float(__float2half(k_reference[index])); }
  const float q_half_error = maximum_error(q_half_actual, q_half_reference, heads);
  const float k_half_error = maximum_error(k_half_actual, k_half_reference, kv_heads);
  std::cout << "rope_q_max_abs_error=" << q_error << " rope_k_max_abs_error=" << k_error
            << " rope_fp16_q_max_abs_error=" << q_half_error << " rope_fp16_k_max_abs_error=" << k_half_error << '\n';
  return q_error < 1e-6f && k_error < 1e-6f && q_half_error < 1e-3f && k_half_error < 1e-3f ? 0 : 2;
}
