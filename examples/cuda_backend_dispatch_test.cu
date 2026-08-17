#include "aicraft/cuda_backend.h"

#include <cuda_runtime.h>

#include <cmath>
#include <iostream>
#include <vector>

namespace {
aicraft::TensorView view(float* data, const std::vector<int64_t>& shape) {
  return {data, shape.data(), nullptr, static_cast<int32_t>(shape.size()), 0, 0};
}

bool check(cudaError_t status, const char* action) {
  if (status == cudaSuccess) return true;
  std::cerr << action << ": " << cudaGetErrorString(status) << '\n';
  return false;
}
}  // namespace

int main() {
  constexpr int heads = 2, seq = 8, dim = 16;
  float *q = nullptr, *k = nullptr, *v = nullptr, *out = nullptr;
  const size_t attention_bytes = static_cast<size_t>(heads) * seq * dim * sizeof(float);
  const size_t decode_bytes = static_cast<size_t>(heads) * dim * sizeof(float);
  if (!check(cudaMalloc(&q, decode_bytes), "allocate q") ||
      !check(cudaMalloc(&k, attention_bytes), "allocate k") ||
      !check(cudaMalloc(&v, attention_bytes), "allocate v") ||
      !check(cudaMalloc(&out, decode_bytes), "allocate output")) return 1;

  std::vector<float> host_q(heads * dim, 0.1f);
  std::vector<float> host_k(heads * seq * dim, 0.01f);
  std::vector<float> host_v(heads * seq * dim, 0.25f);
  cudaMemcpy(q, host_q.data(), decode_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(k, host_k.data(), attention_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(v, host_v.data(), attention_bytes, cudaMemcpyHostToDevice);

  const std::vector<int64_t> q_shape{heads, dim};
  const std::vector<int64_t> cache_shape{seq, heads, dim};
  auto backend = aicraft::create_cuda_backend();
  aicraft::TensorView inputs[] = {view(q, q_shape), view(k, cache_shape), view(v, cache_shape)};
  aicraft::TensorView output = view(out, q_shape);
  const int launch_status = backend->launch("DecodeAttention", inputs, 3, &output);
  if (launch_status != 0 || !check(cudaDeviceSynchronize(), "decode dispatch")) return 2;

  std::vector<float> host_out(heads * dim);
  cudaMemcpy(host_out.data(), out, decode_bytes, cudaMemcpyDeviceToHost);
  cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(out);
  for (float value : host_out) {
    if (std::fabs(value - 0.25f) > 1e-5f) {
      std::cerr << "unexpected decode result: " << value << '\n';
      return 3;
    }
  }
  std::cout << "cuda_backend_dispatch=OK\n";
  return 0;
}
