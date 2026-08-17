#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

__global__ void aicraft_gqa_decode_fp16_kernel(const __half* q, const __half* cache_k,
                                               const __half* cache_v, __half* output,
                                               int heads, int kv_heads, int seq, int dim) {
  const int head = blockIdx.x;
  if (head >= heads) return;
  const int kv_head = head * kv_heads / heads;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const float scale = rsqrtf(static_cast<float>(dim));
  extern __shared__ float scores[];
  for (int base = 0; base < seq; base += 8) {
    const int token = base + warp;
    float partial = 0.0f;
    if (token < seq) for (int d = lane; d < dim; d += 32)
      partial += __half2float(q[head * dim + d]) * __half2float(cache_k[(token * kv_heads + kv_head) * dim + d]);
    for (int offset = 16; offset > 0; offset >>= 1) partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0 && token < seq) scores[token] = partial * scale;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float maximum = -3.402823466e+38F, sum = 0.0f;
    for (int token = 0; token < seq; ++token) maximum = fmaxf(maximum, scores[token]);
    for (int token = 0; token < seq; ++token) { scores[token] = expf(scores[token] - maximum); sum += scores[token]; }
    for (int token = 0; token < seq; ++token) scores[token] /= sum;
  }
  __syncthreads();
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float value = 0.0f;
    for (int token = 0; token < seq; ++token) value += scores[token] * __half2float(cache_v[(token * kv_heads + kv_head) * dim + d]);
    output[head * dim + d] = __float2half(value);
  }
}

// Long-context fallback: recomputes scores per output dimension to avoid a
// score array in dynamic shared memory. It is slower, but keeps correctness
// when sequence length exceeds the hardware shared-memory limit.
__global__ void aicraft_gqa_decode_fp16_long_kernel(const __half* q, const __half* cache_k,
                                                    const __half* cache_v, __half* output,
                                                    int heads, int kv_heads, int seq, int dim) {
  const int head = blockIdx.x;
  if (head >= heads) return;
  const int kv_head = head * kv_heads / heads;
  __shared__ float maximum, sum;
  if (threadIdx.x == 0) {
    const float scale = rsqrtf(static_cast<float>(dim)); maximum = -3.402823466e+38F;
    for (int token = 0; token < seq; ++token) { float dot = 0.0f; for (int d = 0; d < dim; ++d)
      dot += __half2float(q[head * dim + d]) * __half2float(cache_k[(token * kv_heads + kv_head) * dim + d]); maximum = fmaxf(maximum, dot * scale); }
    sum = 0.0f;
    for (int token = 0; token < seq; ++token) { float dot = 0.0f; for (int d = 0; d < dim; ++d)
      dot += __half2float(q[head * dim + d]) * __half2float(cache_k[(token * kv_heads + kv_head) * dim + d]); sum += expf(dot * scale - maximum); }
  }
  __syncthreads();
  const float scale = rsqrtf(static_cast<float>(dim));
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float value = 0.0f;
    for (int token = 0; token < seq; ++token) { float dot = 0.0f; for (int j = 0; j < dim; ++j)
      dot += __half2float(q[head * dim + j]) * __half2float(cache_k[(token * kv_heads + kv_head) * dim + j]);
      value += expf(dot * scale - maximum) / sum * __half2float(cache_v[(token * kv_heads + kv_head) * dim + d]); }
    output[head * dim + d] = __float2half(value);
  }
}

extern "C" cudaError_t aicraft_launch_gqa_attention_decode_fp16(const __half* q, const __half* cache_k,
                                                                   const __half* cache_v, __half* o, int heads,
                                                                   int kv_heads, int seq, int dim, cudaStream_t stream) {
  if (!q || !cache_k || !cache_v || !o || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 || seq <= 0 || dim <= 0)
    return cudaErrorInvalidValue;
  int shared_limit = 0;
  if (cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlock, 0) != cudaSuccess) return cudaErrorInvalidDevice;
  if (static_cast<size_t>(seq) * sizeof(float) <= static_cast<size_t>(shared_limit))
    aicraft_gqa_decode_fp16_kernel<<<heads, 256, static_cast<size_t>(seq) * sizeof(float), stream>>>(q, cache_k, cache_v, o, heads, kv_heads, seq, dim);
  else
    aicraft_gqa_decode_fp16_long_kernel<<<heads, 256, 0, stream>>>(q, cache_k, cache_v, o, heads, kv_heads, seq, dim);
  return cudaGetLastError();
}
