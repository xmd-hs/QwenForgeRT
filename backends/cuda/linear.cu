#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Weight layout intentionally matches Hugging Face Qwen safetensors:
// weight[out_features, in_features].
template <int Tile>
__global__ void aicraft_linear_kernel(const float* input, const float* weight,
                                      float* output, int rows, int in_features, int out_features) {
  const int row = blockIdx.y * Tile + threadIdx.y;
  const int column = blockIdx.x * Tile + threadIdx.x;
  if (row >= rows || column >= out_features) return;
  float sum = 0.0f;
  const float* input_row = input + row * in_features;
  const float* weight_row = weight + column * in_features;
  for (int feature = 0; feature < in_features; ++feature) sum += input_row[feature] * weight_row[feature];
  output[row * out_features + column] = sum;
}

extern "C" cudaError_t aicraft_launch_linear(const float* input, const float* weight,
                                               float* output, int rows, int in_features,
                                               int out_features, cudaStream_t stream) {
  if (!input || !weight || !output || rows <= 0 || in_features <= 0 || out_features <= 0)
    return cudaErrorInvalidValue;
  constexpr int tile = 16;
  dim3 block(tile, tile);
  dim3 grid((out_features + tile - 1) / tile, (rows + tile - 1) / tile);
  aicraft_linear_kernel<tile><<<grid, block, 0, stream>>>(input, weight, output, rows, in_features, out_features);
  return cudaGetLastError();
}

__global__ void aicraft_linear_fp16_kernel(const __half* input, const __half* weight,
                                           __half* output, int rows, int in_features, int out_features) {
  const int row = blockIdx.y * 16 + threadIdx.y;
  const int column = blockIdx.x * 16 + threadIdx.x;
  if (row >= rows || column >= out_features) return;
  float sum = 0.0f;
  for (int feature = 0; feature < in_features; ++feature)
    sum += __half2float(input[row * in_features + feature]) * __half2float(weight[column * in_features + feature]);
  output[row * out_features + column] = __float2half(sum);
}

extern "C" cudaError_t aicraft_launch_linear_fp16(const __half* input, const __half* weight,
                                                    __half* output, int rows, int in_features,
                                                    int out_features, cudaStream_t stream) {
  if (!input || !weight || !output || rows <= 0 || in_features <= 0 || out_features <= 0) return cudaErrorInvalidValue;
  dim3 block(16, 16), grid((out_features + 15) / 16, (rows + 15) / 16);
  aicraft_linear_fp16_kernel<<<grid, block, 0, stream>>>(input, weight, output, rows, in_features, out_features);
  return cudaGetLastError();
}
