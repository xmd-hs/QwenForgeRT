#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void aicraft_topk_kernel(const float* logits, int count, int k,
                                    float* values, int* indices) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  for (int rank = 0; rank < k; ++rank) {
    float best = -3.402823466e+38F;
    int best_index = 0;
    for (int index = 0; index < count; ++index) {
      bool used = false;
      for (int prior = 0; prior < rank; ++prior) if (indices[prior] == index) { used = true; break; }
      if (!used && (logits[index] > best || (logits[index] == best && index < best_index))) {
        best = logits[index]; best_index = index;
      }
    }
    values[rank] = best;
    indices[rank] = best_index;
  }
}

extern "C" cudaError_t aicraft_launch_topk(const float* logits, int count, int k,
                                             float* values, int* indices, cudaStream_t stream) {
  if (!logits || !values || !indices || count <= 0 || k <= 0 || k > count) return cudaErrorInvalidValue;
  aicraft_topk_kernel<<<1, 1, 0, stream>>>(logits, count, k, values, indices);
  return cudaGetLastError();
}

__global__ void aicraft_topk_fp16_kernel(const __half* logits, int count, int k, __half* values, int* indices) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  for (int rank = 0; rank < k; ++rank) { float best = -3.402823466e+38F; int best_index = 0;
    for (int index = 0; index < count; ++index) { bool used = false; for (int prior = 0; prior < rank; ++prior) if (indices[prior] == index) { used = true; break; }
      const float value = __half2float(logits[index]); if (!used && (value > best || (value == best && index < best_index))) { best = value; best_index = index; } }
    values[rank] = __float2half(best); indices[rank] = best_index;
  }
}
extern "C" cudaError_t aicraft_launch_topk_fp16(const __half* logits, int count, int k, __half* values, int* indices, cudaStream_t stream) {
  if (!logits || !values || !indices || count <= 0 || k <= 0 || k > count) return cudaErrorInvalidValue;
  aicraft_topk_fp16_kernel<<<1, 1, 0, stream>>>(logits, count, k, values, indices); return cudaGetLastError();
}
