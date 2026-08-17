#include "aicraft/cuda_ops.h"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  constexpr int hidden = 1024;
  std::vector<float> hx(hidden), hw(hidden), hy(hidden);
  for (int i = 0; i < hidden; ++i) { hx[i] = std::sin(i * 0.01f); hw[i] = 1.0f + 0.001f * i; }
  float sum = 0.0f; for (float v : hx) sum += v * v;
  float inv = 1.0f / std::sqrt(sum / hidden + 1e-6f);
  for (int i = 0; i < hidden; ++i) hy[i] = hx[i] * inv * hw[i];
  float *dx = nullptr, *dw = nullptr, *dy = nullptr;
  if (cudaMalloc(&dx, hidden * sizeof(float)) != cudaSuccess || cudaMalloc(&dw, hidden * sizeof(float)) != cudaSuccess || cudaMalloc(&dy, hidden * sizeof(float)) != cudaSuccess) return 2;
  cudaMemcpy(dx, hx.data(), hidden * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dw, hw.data(), hidden * sizeof(float), cudaMemcpyHostToDevice);
  cudaError_t err = aicraft_launch_rmsnorm(dx, dw, dy, hidden, 1e-6f, nullptr);
  cudaDeviceSynchronize();
  if (err != cudaSuccess) { std::cerr << cudaGetErrorString(err) << "\n"; return 3; }
  std::vector<float> got(hidden); cudaMemcpy(got.data(), dy, hidden * sizeof(float), cudaMemcpyDeviceToHost);
  float max_err = 0.0f; for (int i = 0; i < hidden; ++i) max_err = std::max(max_err, std::abs(got[i] - hy[i]));
  cudaFree(dx); cudaFree(dy);
  constexpr int rows = 2;
  std::vector<float> batch(static_cast<size_t>(rows) * hidden), expected(batch.size());
  for (int row = 0; row < rows; ++row) {
    float row_sum = 0.0f;
    for (int i = 0; i < hidden; ++i) { batch[row * hidden + i] = hx[i] + 0.1f * row; row_sum += batch[row * hidden + i] * batch[row * hidden + i]; }
    const float row_inv = 1.0f / std::sqrt(row_sum / hidden + 1e-6f);
    for (int i = 0; i < hidden; ++i) expected[row * hidden + i] = batch[row * hidden + i] * row_inv * hw[i];
  }
  float *bx = nullptr, *by = nullptr;
  cudaMalloc(&bx, batch.size() * sizeof(float)); cudaMalloc(&by, batch.size() * sizeof(float));
  cudaMemcpy(bx, batch.data(), batch.size() * sizeof(float), cudaMemcpyHostToDevice);
  err = aicraft_launch_rmsnorm_rows(bx, dw, by, rows, hidden, 1e-6f, nullptr);
  cudaDeviceSynchronize();
  std::vector<float> batch_got(batch.size()); cudaMemcpy(batch_got.data(), by, batch.size() * sizeof(float), cudaMemcpyDeviceToHost);
  float batch_err = 0.0f; for (size_t i = 0; i < batch.size(); ++i) batch_err = std::max(batch_err, std::abs(batch_got[i] - expected[i]));
  cudaFree(bx); cudaFree(by); cudaFree(dw);
  std::cout << "rmsnorm_max_abs_error=" << max_err << " rows_max_abs_error=" << batch_err << "\n";
  return max_err < 1e-5f && batch_err < 1e-5f ? 0 : 1;
}
