#include <cuda_runtime.h>
#include <cuda_fp16.h>

template <int TILE>
__global__ void aicraft_gemm_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
  __shared__ float As[TILE][TILE], Bs[TILE][TILE];
  int row = blockIdx.y * TILE + threadIdx.y, col = blockIdx.x * TILE + threadIdx.x;
  float acc = 0.0f;
  for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
    int ak = t * TILE + threadIdx.x, bk = t * TILE + threadIdx.y;
    As[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? A[row * K + ak] : 0.0f;
    Bs[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? B[bk * N + col] : 0.0f;
    __syncthreads();
    for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();
  }
  if (row < M && col < N) C[row * N + col] = acc;
}

extern "C" cudaError_t aicraft_launch_gemm(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream) {
  constexpr int T = 16;
  dim3 block(T, T), grid((N + T - 1) / T, (M + T - 1) / T);
  aicraft_gemm_kernel<T><<<grid, block, 0, stream>>>(A, B, C, M, N, K);
  return cudaGetLastError();
}

template <int TILE>
__global__ void aicraft_gemm_fp16_kernel(const __half* A, const __half* B, __half* C, int M, int N, int K) {
  __shared__ __half As[TILE][TILE], Bs[TILE][TILE];
  const int row = blockIdx.y * TILE + threadIdx.y, col = blockIdx.x * TILE + threadIdx.x;
  float acc = 0.0f;
  for (int tile = 0; tile < (K + TILE - 1) / TILE; ++tile) {
    const int ak = tile * TILE + threadIdx.x, bk = tile * TILE + threadIdx.y;
    As[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? A[row * K + ak] : __float2half(0.0f);
    Bs[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? B[bk * N + col] : __float2half(0.0f);
    __syncthreads();
    for (int k = 0; k < TILE; ++k) acc += __half2float(As[threadIdx.y][k]) * __half2float(Bs[k][threadIdx.x]);
    __syncthreads();
  }
  if (row < M && col < N) C[row * N + col] = __float2half(acc);
}

extern "C" cudaError_t aicraft_launch_gemm_fp16(const __half* A, const __half* B, __half* C,
                                                  int M, int N, int K, cudaStream_t stream) {
  if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return cudaErrorInvalidValue;
  constexpr int T = 16;
  dim3 block(T, T), grid((N + T - 1) / T, (M + T - 1) / T);
  aicraft_gemm_fp16_kernel<T><<<grid, block, 0, stream>>>(A, B, C, M, N, K);
  return cudaGetLastError();
}
