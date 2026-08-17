#include "aicraft/cuda_ops.h"
#include "aicraft/cuda_half_tensor.h"
#include "aicraft/cuda_tensor.h"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  auto logits = aicraft::CudaHalfTensor::upload_f32({1.0f, 4.0f, 3.0f, 2.0f});
  auto result = aicraft::CudaTensor::allocate(1); int argmax = -1;
  if (aicraft_launch_argmax_fp16(reinterpret_cast<const __half*>(logits.data()), 4, reinterpret_cast<int*>(result.data()), nullptr) != cudaSuccess || cudaMemcpy(&argmax, result.data(), sizeof(argmax), cudaMemcpyDeviceToHost) != cudaSuccess || argmax != 1) return 1;
  auto values = aicraft::CudaHalfTensor::allocate(3); auto indices = aicraft::CudaTensor::allocate(3);
  if (aicraft_launch_topk_fp16(reinterpret_cast<const __half*>(logits.data()), 4, 3, reinterpret_cast<__half*>(values.data()), reinterpret_cast<int*>(indices.data()), nullptr) != cudaSuccess) return 2;
  int first = -1, second = -1;
  if (aicraft_launch_sample_topk_fp16(reinterpret_cast<const __half*>(values.data()), reinterpret_cast<const int*>(indices.data()), 3, 0.7f, 0.7f, 42, reinterpret_cast<int*>(result.data()), nullptr) != cudaSuccess || cudaMemcpy(&first, result.data(), sizeof(first), cudaMemcpyDeviceToHost) != cudaSuccess || aicraft_launch_sample_topk_fp16(reinterpret_cast<const __half*>(values.data()), reinterpret_cast<const int*>(indices.data()), 3, 0.7f, 0.7f, 42, reinterpret_cast<int*>(result.data()), nullptr) != cudaSuccess || cudaMemcpy(&second, result.data(), sizeof(second), cudaMemcpyDeviceToHost) != cudaSuccess || first != second) return 3;
  auto sorted_values = aicraft::CudaTensor::allocate(4); auto sorted_indices = aicraft::CudaTensor::allocate(4);
  if (aicraft_launch_sort_logits_fp16(reinterpret_cast<const __half*>(logits.data()), 4, sorted_values.data(), reinterpret_cast<int*>(sorted_indices.data()), nullptr) != cudaSuccess || aicraft_launch_sample_sorted(sorted_values.data(), reinterpret_cast<const int*>(sorted_indices.data()), 4, 0.7f, 0.5f, 7, reinterpret_cast<int*>(result.data()), nullptr) != cudaSuccess || cudaMemcpy(&first, result.data(), sizeof(first), cudaMemcpyDeviceToHost) != cudaSuccess || first != 1) return 4;
  auto penalized = aicraft::CudaHalfTensor::upload_f32({1.0f, 4.0f, 3.5f, 2.0f}); auto history = aicraft::CudaTensor::allocate(2); auto small_counts = aicraft::CudaTensor::allocate(4); int host_history[2] = {1, 1}; cudaMemcpy(history.data(), host_history, sizeof(host_history), cudaMemcpyHostToDevice);
  if (aicraft_launch_apply_penalties_fp16_with_counts(reinterpret_cast<__half*>(penalized.data()), 4, reinterpret_cast<const int*>(history.data()), 2, 2.0f, 0.5f, 0.5f, reinterpret_cast<int*>(small_counts.data()), nullptr) != cudaSuccess || aicraft_launch_argmax_fp16(reinterpret_cast<const __half*>(penalized.data()), 4, reinterpret_cast<int*>(result.data()), nullptr) != cudaSuccess || cudaMemcpy(&first, result.data(), sizeof(first), cudaMemcpyDeviceToHost) != cudaSuccess || first != 2) return 5;
  auto penalized_host = penalized.download(); if (std::abs(__half2float(__ushort_as_half(penalized_host[1])) - 0.5f) > 0.001f ||
      aicraft_launch_apply_penalties_fp16_with_counts(reinterpret_cast<__half*>(penalized.data()), 4, reinterpret_cast<const int*>(history.data()), 2, 2.0f, 0.5f, 0.5f, nullptr, nullptr) != cudaErrorInvalidValue) return 6;
  auto unified_values = aicraft::CudaTensor::allocate(4); auto unified_indices = aicraft::CudaTensor::allocate(4);
  if (aicraft_launch_sample_logits_fp16(reinterpret_cast<const __half*>(logits.data()), 4, 0.7f, 1, 0.9f, 17,
        unified_values.data(), reinterpret_cast<int*>(unified_indices.data()), reinterpret_cast<int*>(result.data()), nullptr) != cudaSuccess ||
      cudaMemcpy(&first, result.data(), sizeof(first), cudaMemcpyDeviceToHost) != cudaSuccess || first != 1 ||
      aicraft_launch_sample_logits_fp16(reinterpret_cast<const __half*>(logits.data()), 4, 0.7f, 3, 0.9f, 23,
        unified_values.data(), reinterpret_cast<int*>(unified_indices.data()), reinterpret_cast<int*>(result.data()), nullptr) != cudaSuccess ||
      cudaMemcpy(&first, result.data(), sizeof(first), cudaMemcpyDeviceToHost) != cudaSuccess ||
      aicraft_launch_sample_logits_fp16(reinterpret_cast<const __half*>(logits.data()), 4, 0.7f, 3, 0.9f, 23,
        unified_values.data(), reinterpret_cast<int*>(unified_indices.data()), reinterpret_cast<int*>(result.data()), nullptr) != cudaSuccess ||
      cudaMemcpy(&second, result.data(), sizeof(second), cudaMemcpyDeviceToHost) != cudaSuccess || first != second) return 7;

  constexpr int vocab = 151936, history_size = 4096, iterations = 20;
  std::vector<float> large_logits(vocab); for (int i = 0; i < vocab; ++i) large_logits[i] = std::sin(float(i) * 0.001f) * 4.0f + float(i % 97) * 0.0001f;
  std::vector<int> large_history(history_size); for (int i = 0; i < history_size; ++i) large_history[i] = (i * 37) % vocab;
  auto device_logits = aicraft::CudaHalfTensor::upload_f32(large_logits); auto workspace_values = aicraft::CudaTensor::allocate(vocab);
  auto workspace_indices = aicraft::CudaTensor::allocate(vocab); auto counts = aicraft::CudaTensor::allocate(vocab); auto device_history = aicraft::CudaTensor::allocate(history_size);
  auto legacy_values = aicraft::CudaHalfTensor::allocate(40); auto legacy_indices = aicraft::CudaTensor::allocate(40);
  if (cudaMemcpy(device_history.data(), large_history.data(), large_history.size() * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
      aicraft_launch_sample_logits_fp16(reinterpret_cast<const __half*>(device_logits.data()), vocab, 0.8f, 40, 0.9f, 99,
        workspace_values.data(), reinterpret_cast<int*>(workspace_indices.data()), reinterpret_cast<int*>(result.data()), nullptr) != cudaSuccess ||
      aicraft_launch_apply_penalties_fp16_with_counts(reinterpret_cast<__half*>(device_logits.data()), vocab,
        reinterpret_cast<const int*>(device_history.data()), history_size, 1.05f, 0.1f, 0.1f,
        reinterpret_cast<int*>(counts.data()), nullptr) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 8;
  cudaEvent_t start, stop; cudaEventCreate(&start); cudaEventCreate(&stop); size_t free_before = 0, free_after = 0, total = 0; cudaMemGetInfo(&free_before, &total);
  cudaEventRecord(start); for (int i = 0; i < iterations; ++i) if (aicraft_launch_sample_logits_fp16(
      reinterpret_cast<const __half*>(device_logits.data()), vocab, 0.8f, 40, 0.9f, 100 + i,
      workspace_values.data(), reinterpret_cast<int*>(workspace_indices.data()), reinterpret_cast<int*>(result.data()), nullptr) != cudaSuccess) return 9;
  cudaEventRecord(stop); cudaEventSynchronize(stop); float sampling_ms = 0.0f; cudaEventElapsedTime(&sampling_ms, start, stop);
  cudaEventRecord(start); if (aicraft_launch_topk_fp16(reinterpret_cast<const __half*>(device_logits.data()), vocab, 40,
      reinterpret_cast<__half*>(legacy_values.data()), reinterpret_cast<int*>(legacy_indices.data()), nullptr) != cudaSuccess ||
      aicraft_launch_sample_topk_fp16(reinterpret_cast<const __half*>(legacy_values.data()), reinterpret_cast<const int*>(legacy_indices.data()),
      40, 0.8f, 0.9f, 100, reinterpret_cast<int*>(result.data()), nullptr) != cudaSuccess) return 10;
  cudaEventRecord(stop); cudaEventSynchronize(stop); float legacy_ms = 0.0f; cudaEventElapsedTime(&legacy_ms, start, stop);
  cudaEventRecord(start); for (int i = 0; i < iterations; ++i) if (aicraft_launch_apply_penalties_fp16_with_counts(
      reinterpret_cast<__half*>(device_logits.data()), vocab, reinterpret_cast<const int*>(device_history.data()), history_size,
      1.05f, 0.1f, 0.1f, reinterpret_cast<int*>(counts.data()), nullptr) != cudaSuccess) return 11;
  cudaEventRecord(stop); cudaEventSynchronize(stop); float penalty_ms = 0.0f; cudaEventElapsedTime(&penalty_ms, start, stop); cudaMemGetInfo(&free_after, &total);
  cudaEventDestroy(start); cudaEventDestroy(stop); cudaMemcpy(&first, result.data(), sizeof(first), cudaMemcpyDeviceToHost);
  if (first < 0 || first >= vocab || free_after < free_before || legacy_ms <= 0.0f) return 12;
  std::cout << "cuda_sampling_fp16=OK argmax=" << argmax << " top_p=" << second << " penalized_argmax=2"
            << " vocab=" << vocab << " history=" << history_size << " sample_avg_ms=" << sampling_ms / iterations
            << " legacy_topk_ms=" << legacy_ms << " speedup=" << legacy_ms / (sampling_ms / iterations)
            << " penalty_avg_ms=" << penalty_ms / iterations << " transient_bytes=0\n"; return 0;
}
