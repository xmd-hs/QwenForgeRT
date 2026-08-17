#include <cuda_runtime.h>
#include <math.h>
__global__ void aicraft_softmax_kernel(const float* x, float* y, int rows, int cols) {
  int row = blockIdx.x; if (row >= rows) return;
  extern __shared__ float s[]; float local = -1e30f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) local = fmaxf(local, x[row * cols + c]);
  s[threadIdx.x] = local; __syncthreads();
  for (int d = blockDim.x / 2; d; d >>= 1) { if (threadIdx.x < d) s[threadIdx.x] = fmaxf(s[threadIdx.x], s[threadIdx.x+d]); __syncthreads(); }
  float m = s[0], sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += expf(x[row * cols + c] - m);
  s[threadIdx.x] = sum; __syncthreads();
  for (int d = blockDim.x / 2; d; d >>= 1) { if (threadIdx.x < d) s[threadIdx.x] += s[threadIdx.x+d]; __syncthreads(); }
  for (int c = threadIdx.x; c < cols; c += blockDim.x) y[row * cols + c] = expf(x[row * cols + c] - m) / s[0];
}
extern "C" cudaError_t aicraft_launch_softmax(const float* x, float* y, int rows, int cols, cudaStream_t stream) {
  aicraft_softmax_kernel<<<rows, 256, 256 * sizeof(float), stream>>>(x, y, rows, cols); return cudaGetLastError();
}
