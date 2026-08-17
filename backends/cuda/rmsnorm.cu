#include <cuda_runtime.h>
#include <cuda_fp16.h>
__global__ void aicraft_rmsnorm(const float* x, const float* weight, float* y, int hidden, float eps) {
  extern __shared__ float scratch[];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) sum += x[i] * x[i];
  scratch[threadIdx.x] = sum; __syncthreads();
  for (int stride = blockDim.x / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    __syncthreads();
  }
  float inv = rsqrtf(scratch[0] / hidden + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) y[i] = x[i] * inv * weight[i];
}
extern "C" cudaError_t aicraft_launch_rmsnorm(const float* x, const float* weight, float* y, int hidden, float eps, cudaStream_t stream) {
  aicraft_rmsnorm<<<1, 256, 256 * sizeof(float), stream>>>(x, weight, y, hidden, eps);
  return cudaGetLastError();
}

__global__ void aicraft_rmsnorm_rows(const float* x, const float* weight, float* y,
                                     int rows, int hidden, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  extern __shared__ float scratch[];
  const float* input = x + static_cast<size_t>(row) * hidden;
  float* output = y + static_cast<size_t>(row) * hidden;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) sum += input[i] * input[i];
  scratch[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(scratch[0] / hidden + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) output[i] = input[i] * inv * weight[i];
}

extern "C" cudaError_t aicraft_launch_rmsnorm_rows(const float* x, const float* weight,
                                                     float* y, int rows, int hidden, float eps,
                                                     cudaStream_t stream) {
  if (!x || !weight || !y || rows <= 0 || hidden <= 0 || eps <= 0.0f) return cudaErrorInvalidValue;
  aicraft_rmsnorm_rows<<<rows, 256, 256 * sizeof(float), stream>>>(x, weight, y, rows, hidden, eps);
  return cudaGetLastError();
}

__global__ void aicraft_rmsnorm_fp16(const __half* x, const __half* weight, __half* y,
                                     int hidden, float eps) {
  extern __shared__ float scratch[];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float value = __half2float(x[i]);
    sum += value * value;
  }
  scratch[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(scratch[0] / hidden + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x)
    y[i] = __float2half(__half2float(x[i]) * inv * __half2float(weight[i]));
}

extern "C" cudaError_t aicraft_launch_rmsnorm_fp16(const __half* x, const __half* weight,
                                                     __half* y, int hidden, float eps,
                                                     cudaStream_t stream) {
  if (!x || !weight || !y || hidden <= 0 || eps <= 0.0f) return cudaErrorInvalidValue;
  aicraft_rmsnorm_fp16<<<1, 256, 256 * sizeof(float), stream>>>(x, weight, y, hidden, eps);
  return cudaGetLastError();
}

__global__ void aicraft_rmsnorm_rows_fp16(const __half* x, const __half* weight, __half* y,
                                          int rows, int hidden, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  extern __shared__ float scratch[];
  const __half* input = x + static_cast<size_t>(row) * hidden;
  __half* output = y + static_cast<size_t>(row) * hidden;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) { float value = __half2float(input[i]); sum += value * value; }
  scratch[threadIdx.x] = sum; __syncthreads();
  for (int stride = blockDim.x / 2; stride; stride >>= 1) { if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride]; __syncthreads(); }
  const float inv = rsqrtf(scratch[0] / hidden + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) output[i] = __float2half(__half2float(input[i]) * inv * __half2float(weight[i]));
}
extern "C" cudaError_t aicraft_launch_rmsnorm_rows_fp16(const __half* x, const __half* weight,
                                                           __half* y, int rows, int hidden, float eps,
                                                           cudaStream_t stream) {
  if (!x || !weight || !y || rows <= 0 || hidden <= 0 || eps <= 0.0f) return cudaErrorInvalidValue;
  aicraft_rmsnorm_rows_fp16<<<rows, 256, 256 * sizeof(float), stream>>>(x, weight, y, rows, hidden, eps);
  return cudaGetLastError();
}
