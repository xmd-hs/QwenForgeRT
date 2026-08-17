#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

namespace {
__device__ unsigned long long mix64(unsigned long long value) {
  value ^= value >> 30; value *= 0xbf58476d1ce4e5b9ULL;
  value ^= value >> 27; value *= 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

__global__ void sample_fp16_serial(const __half* logits, int count, float temperature,
                                   unsigned long long seed, int* index) {
  if (threadIdx.x || blockIdx.x) return;
  float maximum = -3.402823466e+38F;
  for (int i = 0; i < count; ++i) maximum = fmaxf(maximum, __half2float(logits[i]));
  double total = 0.0;
  for (int i = 0; i < count; ++i) total += expf((__half2float(logits[i]) - maximum) / temperature);
  double threshold = static_cast<double>(mix64(seed)) * (1.0 / 18446744073709551616.0) * total;
  for (int i = 0; i < count; ++i) {
    threshold -= expf((__half2float(logits[i]) - maximum) / temperature);
    if (threshold <= 0.0 || i + 1 == count) { index[0] = i; return; }
  }
}

__global__ void sample_topk_serial(const __half* values, const int* indices, int k,
                                   float temperature, float top_p,
                                   unsigned long long seed, int* index) {
  if (threadIdx.x || blockIdx.x) return;
  const float maximum = __half2float(values[0]); double total = 0.0;
  for (int i = 0; i < k; ++i) total += expf((__half2float(values[i]) - maximum) / temperature);
  const double nucleus = total * top_p; double cumulative = 0.0; int kept = k;
  for (int i = 0; i < k; ++i) { cumulative += expf((__half2float(values[i]) - maximum) / temperature); if (cumulative >= nucleus) { kept = i + 1; break; } }
  total = 0.0; for (int i = 0; i < kept; ++i) total += expf((__half2float(values[i]) - maximum) / temperature);
  double threshold = static_cast<double>(mix64(seed)) * (1.0 / 18446744073709551616.0) * total;
  for (int i = 0; i < kept; ++i) { threshold -= expf((__half2float(values[i]) - maximum) / temperature); if (threshold <= 0.0 || i + 1 == kept) { index[0] = indices[i]; return; } }
}

__global__ void convert_logits(const __half* logits, float* values, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) values[i] = __half2float(logits[i]);
}

__global__ void sorted_values_to_weights(float* values, int count, float inverse_temperature) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i > 0 && i < count) values[i] = expf((values[i] - values[0]) * inverse_temperature);
}
__global__ void set_first_weight(float* values) { if (!threadIdx.x && !blockIdx.x) values[0] = 1.0f; }

__global__ void sample_prefix(const float* prefix, const int* indices, int count,
                              float top_p, unsigned long long seed, int* result) {
  if (threadIdx.x || blockIdx.x) return;
  const float nucleus = prefix[count - 1] * top_p;
  int low = 0, high = count - 1;
  while (low < high) { const int middle = low + (high - low) / 2; if (prefix[middle] >= nucleus) high = middle; else low = middle + 1; }
  const int kept = low + 1;
  const float threshold = float(static_cast<double>(mix64(seed)) * (1.0 / 18446744073709551616.0) * prefix[kept - 1]);
  low = 0; high = kept - 1;
  while (low < high) { const int middle = low + (high - low) / 2; if (prefix[middle] >= threshold) high = middle; else low = middle + 1; }
  result[0] = indices ? indices[low] : low;
}

__global__ void count_history(const int* history, int history_size, int vocab_size, int* counts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < history_size) { const int token = history[i]; if (token >= 0 && token < vocab_size) atomicAdd(counts + token, 1); }
}

__global__ void apply_counts(__half* logits, const int* counts, int vocab_size,
                             float repetition, float frequency, float presence) {
  const int token = blockIdx.x * blockDim.x + threadIdx.x;
  if (token >= vocab_size || counts[token] == 0) return;
  float value = __half2float(logits[token]);
  if (repetition != 1.0f) value = value > 0.0f ? value / repetition : value * repetition;
  value -= presence + frequency * counts[token];
  logits[token] = __float2half(value);
}
}  // namespace

extern "C" cudaError_t aicraft_launch_sample_fp16(const __half* logits, int count, float temperature, unsigned long long seed, int* index, cudaStream_t stream) {
  if (!logits || !index || count <= 0 || !isfinite(temperature) || temperature <= 0.0f) return cudaErrorInvalidValue;
  sample_fp16_serial<<<1, 1, 0, stream>>>(logits, count, temperature, seed, index); return cudaGetLastError();
}
extern "C" cudaError_t aicraft_launch_sample_topk_fp16(const __half* values, const int* indices, int k, float temperature, float top_p, unsigned long long seed, int* index, cudaStream_t stream) {
  if (!values || !indices || !index || k <= 0 || !isfinite(temperature) || temperature <= 0.0f || !isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) return cudaErrorInvalidValue;
  sample_topk_serial<<<1, 1, 0, stream>>>(values, indices, k, temperature, top_p, seed, index); return cudaGetLastError();
}
extern "C" cudaError_t aicraft_launch_sort_logits_fp16(const __half* logits, int count, float* values, int* indices, cudaStream_t stream) {
  if (!logits || !values || !indices || count <= 0) return cudaErrorInvalidValue;
  convert_logits<<<(count + 255) / 256, 256, 0, stream>>>(logits, values, count); auto error = cudaGetLastError(); if (error != cudaSuccess) return error;
  thrust::device_ptr<float> v(values); thrust::device_ptr<int> i(indices);
  thrust::sequence(thrust::cuda::par.on(stream), i, i + count);
  thrust::stable_sort_by_key(thrust::cuda::par.on(stream), v, v + count, i, thrust::greater<float>());
  return cudaGetLastError();
}
extern "C" cudaError_t aicraft_launch_sample_sorted(float* values, const int* indices, int count, float temperature, float top_p, unsigned long long seed, int* index, cudaStream_t stream) {
  if (!values || !indices || !index || count <= 0 || !isfinite(temperature) || temperature <= 0.0f || !isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) return cudaErrorInvalidValue;
  sorted_values_to_weights<<<(count + 255) / 256, 256, 0, stream>>>(values, count, 1.0f / temperature); auto error = cudaGetLastError(); if (error != cudaSuccess) return error;
  set_first_weight<<<1, 1, 0, stream>>>(values); error = cudaGetLastError(); if (error != cudaSuccess) return error;
  thrust::device_ptr<float> v(values); thrust::inclusive_scan(thrust::cuda::par.on(stream), v, v + count, v);
  sample_prefix<<<1, 1, 0, stream>>>(values, indices, count, top_p, seed, index); return cudaGetLastError();
}
extern "C" cudaError_t aicraft_launch_sample_logits_fp16(const __half* logits, int count, float temperature, int top_k, float top_p, unsigned long long seed, float* workspace_values, int* workspace_indices, int* index, cudaStream_t stream) {
  if (!logits || !workspace_values || !workspace_indices || !index || count <= 0 || top_k < 0 || top_k > count || !isfinite(temperature) || temperature <= 0.0f || !isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) return cudaErrorInvalidValue;
  int candidates = count;
  if (top_k > 0 || top_p < 1.0f) {
    cudaError_t error = aicraft_launch_sort_logits_fp16(logits, count, workspace_values, workspace_indices, stream); if (error != cudaSuccess) return error;
    candidates = top_k > 0 ? top_k : count;
    return aicraft_launch_sample_sorted(workspace_values, workspace_indices, candidates, temperature, top_p, seed, index, stream);
  }
  cudaError_t error;
  convert_logits<<<(count + 255) / 256, 256, 0, stream>>>(logits, workspace_values, count); error = cudaGetLastError(); if (error != cudaSuccess) return error;
  thrust::device_ptr<float> v(workspace_values); thrust::device_ptr<int> i(workspace_indices);
  thrust::sequence(thrust::cuda::par.on(stream), i, i + count);
  thrust::stable_sort_by_key(thrust::cuda::par.on(stream), v, v + count, i, thrust::greater<float>());
  return aicraft_launch_sample_sorted(workspace_values, workspace_indices, count, temperature, 1.0f, seed, index, stream);
}
extern "C" cudaError_t aicraft_launch_apply_penalties_fp16_with_counts(__half* logits, int vocab_size, const int* history, int history_size, float repetition, float frequency, float presence, int* counts, cudaStream_t stream) {
  if (!logits || !counts || vocab_size <= 0 || history_size < 0 || (history_size > 0 && !history) || !isfinite(repetition) || repetition <= 0.0f || !isfinite(frequency) || !isfinite(presence)) return cudaErrorInvalidValue;
  if (history_size == 0 || (repetition == 1.0f && frequency == 0.0f && presence == 0.0f)) return cudaSuccess;
  cudaError_t error = cudaMemsetAsync(counts, 0, size_t(vocab_size) * sizeof(int), stream); if (error != cudaSuccess) return error;
  count_history<<<(history_size + 255) / 256, 256, 0, stream>>>(history, history_size, vocab_size, counts); error = cudaGetLastError(); if (error != cudaSuccess) return error;
  apply_counts<<<(vocab_size + 255) / 256, 256, 0, stream>>>(logits, counts, vocab_size, repetition, frequency, presence); return cudaGetLastError();
}
extern "C" cudaError_t aicraft_launch_apply_penalties_fp16(__half* logits, int vocab_size, const int* history, int history_size, float repetition, float frequency, float presence, cudaStream_t stream) {
  if (!logits || vocab_size <= 0 || history_size < 0 || (history_size > 0 && !history) || !isfinite(repetition) || repetition <= 0.0f || !isfinite(frequency) || !isfinite(presence)) return cudaErrorInvalidValue;
  if (history_size == 0 || (repetition == 1.0f && frequency == 0.0f && presence == 0.0f)) return cudaSuccess;
  int* counts = nullptr; cudaError_t error = cudaMalloc(&counts, size_t(vocab_size) * sizeof(int)); if (error != cudaSuccess) return error;
  error = aicraft_launch_apply_penalties_fp16_with_counts(logits, vocab_size, history, history_size, repetition, frequency, presence, counts, stream);
  if (error == cudaSuccess) error = cudaStreamSynchronize(stream);
  const cudaError_t free_error = cudaFree(counts); return error == cudaSuccess ? free_error : error;
}
