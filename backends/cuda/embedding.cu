#include <cuda_runtime.h>

__global__ void aicraft_embedding_kernel(const int* token_ids, const float* table,
                                         float* output, int tokens, int vocab, int hidden) {
  const int token_index = blockIdx.x;
  const int channel = blockIdx.y * blockDim.x + threadIdx.x;
  if (token_index >= tokens || channel >= hidden) return;
  const int token = token_ids[token_index];
  output[token_index * hidden + channel] =
      (token >= 0 && token < vocab) ? table[token * hidden + channel] : 0.0f;
}

extern "C" cudaError_t aicraft_launch_embedding(const int* token_ids, const float* table,
                                                  float* output, int tokens, int vocab, int hidden,
                                                  cudaStream_t stream) {
  if (!token_ids || !table || !output || tokens <= 0 || vocab <= 0 || hidden <= 0)
    return cudaErrorInvalidValue;
  constexpr int threads = 256;
  dim3 grid(tokens, (hidden + threads - 1) / threads);
  aicraft_embedding_kernel<<<grid, threads, 0, stream>>>(token_ids, table, output, tokens, vocab, hidden);
  return cudaGetLastError();
}
