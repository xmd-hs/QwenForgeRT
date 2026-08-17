#include <cuda_runtime.h>
#include <math.h>

// GQA decode: one query head maps to one shared KV head. The storage layout is
// q[head, dim], cache[sequence, kv_head, dim], output[head, dim].
__global__ void aicraft_gqa_decode_kernel(const float* q, const float* cache_k,
                                          const float* cache_v, float* output,
                                          int heads, int kv_heads, int seq, int dim) {
  const int head = blockIdx.x;
  if (head >= heads) return;
  const int kv_head = head * kv_heads / heads;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const float scale = rsqrtf(static_cast<float>(dim));
  extern __shared__ float scores[];

  for (int base = 0; base < seq; base += 8) {
    const int token = base + warp;
    float partial = 0.0f;
    if (token < seq) {
      const float* q_head = q + head * dim;
      const float* k_head = cache_k + (token * kv_heads + kv_head) * dim;
      for (int d = lane; d < dim; d += 32) partial += q_head[d] * k_head[d];
    }
    for (int offset = 16; offset > 0; offset >>= 1)
      partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0 && token < seq) scores[token] = partial * scale;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float maximum = -3.402823466e+38F;
    for (int token = 0; token < seq; ++token) maximum = fmaxf(maximum, scores[token]);
    float sum = 0.0f;
    for (int token = 0; token < seq; ++token) { scores[token] = expf(scores[token] - maximum); sum += scores[token]; }
    for (int token = 0; token < seq; ++token) scores[token] /= sum;
  }
  __syncthreads();
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float value = 0.0f;
    for (int token = 0; token < seq; ++token)
      value += scores[token] * cache_v[(token * kv_heads + kv_head) * dim + d];
    output[head * dim + d] = value;
  }
}

extern "C" cudaError_t aicraft_launch_gqa_attention_decode(const float* q, const float* cache_k,
                                                             const float* cache_v, float* o, int heads,
                                                             int kv_heads, int seq, int dim, cudaStream_t stream) {
  if (!q || !cache_k || !cache_v || !o || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 ||
      seq <= 0 || dim <= 0) return cudaErrorInvalidValue;
  aicraft_gqa_decode_kernel<<<heads, 256, static_cast<size_t>(seq) * sizeof(float), stream>>>(
      q, cache_k, cache_v, o, heads, kv_heads, seq, dim);
  return cudaGetLastError();
}
