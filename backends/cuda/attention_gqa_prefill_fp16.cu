#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

__global__ void aicraft_gqa_prefill_fp16_kernel(const __half* q, const __half* k, const __half* v,
                                                __half* o, int tokens, int heads, int kv_heads, int dim,
                                                int position_offset) {
  const int query_token = blockIdx.x, head = blockIdx.y;
  if (query_token >= tokens || head >= heads) return;
  const int kv_head = head * kv_heads / heads, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int sequence = position_offset + query_token + 1;
  const float scale = rsqrtf(static_cast<float>(dim));
  extern __shared__ float scores[];
  for (int base = 0; base < sequence; base += 8) {
    const int key_token = base + warp;
    float partial = 0.0f;
    if (key_token < sequence) for (int d = lane; d < dim; d += 32)
      partial += __half2float(q[(query_token * heads + head) * dim + d]) * __half2float(k[(key_token * kv_heads + kv_head) * dim + d]);
    for (int offset = 16; offset > 0; offset >>= 1) partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0 && key_token < sequence) scores[key_token] = partial * scale;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float maximum = -3.402823466e+38F, sum = 0.0f;
    for (int token = 0; token < sequence; ++token) maximum = fmaxf(maximum, scores[token]);
    for (int token = 0; token < sequence; ++token) { scores[token] = expf(scores[token] - maximum); sum += scores[token]; }
    for (int token = 0; token < sequence; ++token) scores[token] /= sum;
  }
  __syncthreads();
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float result = 0.0f;
    for (int token = 0; token < sequence; ++token) result += scores[token] * __half2float(v[(token * kv_heads + kv_head) * dim + d]);
    o[(query_token * heads + head) * dim + d] = __float2half(result);
  }
}

extern "C" cudaError_t aicraft_launch_gqa_attention_prefill_fp16(const __half* q, const __half* k,
                                                                    const __half* v, __half* o, int tokens,
                                                                    int heads, int kv_heads, int dim,
                                                                    int position_offset,
                                                                    cudaStream_t stream) {
  if (!q || !k || !v || !o || tokens <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 || dim <= 0 || position_offset < 0)
    return cudaErrorInvalidValue;
  dim3 grid(tokens, heads, 1);
  aicraft_gqa_prefill_fp16_kernel<<<grid, 256, static_cast<size_t>(tokens + position_offset) * sizeof(float), stream>>>(q, k, v, o, tokens, heads, kv_heads, dim, position_offset);
  return cudaGetLastError();
}
