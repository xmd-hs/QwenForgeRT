#include <cuda_runtime.h>

#include <float.h>
#include <cuda_fp16.h>

__global__ void aicraft_argmax_kernel(const float* values, int count, int* output) {
  __shared__ float best_values[256];
  __shared__ int best_indices[256];
  const int thread = threadIdx.x;
  float best_value = -FLT_MAX;
  int best_index = 0;
  for (int index = thread; index < count; index += blockDim.x) {
    const float value = values[index];
    if (value > best_value || (value == best_value && index < best_index)) {
      best_value = value;
      best_index = index;
    }
  }
  best_values[thread] = best_value;
  best_indices[thread] = best_index;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (thread < stride) {
      const float other = best_values[thread + stride];
      const int other_index = best_indices[thread + stride];
      if (other > best_values[thread] || (other == best_values[thread] && other_index < best_indices[thread])) {
        best_values[thread] = other;
        best_indices[thread] = other_index;
      }
    }
    __syncthreads();
  }
  if (thread == 0) output[0] = best_indices[0];
}

extern "C" cudaError_t aicraft_launch_argmax(const float* logits, int count, int* index,
                                               cudaStream_t stream) {
  if (!logits || !index || count <= 0) return cudaErrorInvalidValue;
  aicraft_argmax_kernel<<<1, 256, 0, stream>>>(logits, count, index);
  return cudaGetLastError();
}

__global__ void aicraft_argmax_fp16_kernel(const __half* values, int count, int* output) {
  __shared__ float best_values[256]; __shared__ int best_indices[256];
  const int thread = threadIdx.x; float best_value = -FLT_MAX; int best_index = 0;
  for (int index = thread; index < count; index += blockDim.x) {
    const float value = __half2float(values[index]);
    if (value > best_value || (value == best_value && index < best_index)) { best_value = value; best_index = index; }
  }
  best_values[thread] = best_value; best_indices[thread] = best_index; __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) { if (thread < stride) {
    const float other = best_values[thread + stride]; const int other_index = best_indices[thread + stride];
    if (other > best_values[thread] || (other == best_values[thread] && other_index < best_indices[thread])) { best_values[thread] = other; best_indices[thread] = other_index; }
  } __syncthreads(); }
  if (thread == 0) output[0] = best_indices[0];
}
extern "C" cudaError_t aicraft_launch_argmax_fp16(const __half* logits, int count, int* index, cudaStream_t stream) {
  if (!logits || !index || count <= 0) return cudaErrorInvalidValue;
  aicraft_argmax_fp16_kernel<<<1, 256, 0, stream>>>(logits, count, index); return cudaGetLastError();
}
