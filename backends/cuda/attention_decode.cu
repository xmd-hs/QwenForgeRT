#include <cuda_runtime.h>
#include <math.h>

// One block owns one attention head. Eight warps calculate QK scores in
// parallel; scores are cached once and then reused for every output channel.
__global__ void aicraft_decode_kernel(const float* q, const float* ck,
                                      const float* cv, float* o, int heads,
                                      int seq, int dim) {
  const int h = blockIdx.x;
  if (h >= heads) return;

  extern __shared__ float scores[];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const float scale = rsqrtf(static_cast<float>(dim));
  for (int base = 0; base < seq; base += 8) {
    const int t = base + warp;
    float partial = 0.0f;
    if (t < seq) {
      const float* qh = q + h * dim;
      const float* kh = ck + (t * heads + h) * dim;
      for (int d = lane; d < dim; d += 32) partial += qh[d] * kh[d];
    }
    for (int offset = 16; offset > 0; offset >>= 1)
      partial += __shfl_down_sync(0xffffffff, partial, offset);
    if (lane == 0 && t < seq) scores[t] = partial * scale;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    float maximum = -3.402823466e+38F;
    for (int t = 0; t < seq; ++t) maximum = fmaxf(maximum, scores[t]);
    float denominator = 0.0f;
    for (int t = 0; t < seq; ++t) {
      scores[t] = expf(scores[t] - maximum);
      denominator += scores[t];
    }
    for (int t = 0; t < seq; ++t) scores[t] /= denominator;
  }
  __syncthreads();

  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float value = 0.0f;
    for (int t = 0; t < seq; ++t)
      value += scores[t] * cv[(t * heads + h) * dim + d];
    o[h * dim + d] = value;
  }
}

extern "C" cudaError_t aicraft_launch_attention_decode(
    const float* q, const float* ck, const float* cv, float* o, int heads,
    int seq, int dim, cudaStream_t stream) {
  if (!q || !ck || !cv || !o || heads <= 0 || seq <= 0 || dim <= 0)
    return cudaErrorInvalidValue;
  constexpr int kThreads = 256;
  aicraft_decode_kernel<<<heads, kThreads, static_cast<size_t>(seq) * sizeof(float), stream>>>(
      q, ck, cv, o, heads, seq, dim);
  return cudaGetLastError();
}
