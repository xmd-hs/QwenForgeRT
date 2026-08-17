#include <cuda_runtime.h>
#include <math.h>
#include <cuda_fp16.h>

__global__ void aicraft_swiglu_kernel(const float* gate, const float* up, float* output, int elements) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < elements) {
    const float value = gate[index];
    output[index] = (value / (1.0f + expf(-value))) * up[index];
  }
}

__global__ void aicraft_residual_kernel(const float* x, const float* update, float* output, int elements) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < elements) output[index] = x[index] + update[index];
}
__global__ void aicraft_swiglu_fp16_kernel(const __half* gate, const __half* up, __half* output, int elements) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < elements) { float g=__half2float(gate[i]); float u=__half2float(up[i]); output[i]=__float2half((g/(1.0f+expf(-g)))*u); }
}
__global__ void aicraft_residual_fp16_kernel(const __half* x, const __half* update, __half* output, int elements) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < elements) output[i]=__float2half(__half2float(x[i])+__half2float(update[i]));
}

extern "C" cudaError_t aicraft_launch_swiglu(const float* gate, const float* up,
                                               float* output, int elements, cudaStream_t stream) {
  if (!gate || !up || !output || elements <= 0) return cudaErrorInvalidValue;
  constexpr int threads = 256;
  aicraft_swiglu_kernel<<<(elements + threads - 1) / threads, threads, 0, stream>>>(gate, up, output, elements);
  return cudaGetLastError();
}

extern "C" cudaError_t aicraft_launch_residual(const float* x, const float* update,
                                                 float* output, int elements, cudaStream_t stream) {
  if (!x || !update || !output || elements <= 0) return cudaErrorInvalidValue;
  constexpr int threads = 256;
  aicraft_residual_kernel<<<(elements + threads - 1) / threads, threads, 0, stream>>>(x, update, output, elements);
  return cudaGetLastError();
}
extern "C" cudaError_t aicraft_launch_swiglu_fp16(const __half* gate,const __half* up,__half* output,int elements,cudaStream_t stream){int t=256; aicraft_swiglu_fp16_kernel<<<(elements+t-1)/t,t,0,stream>>>(gate,up,output,elements); return cudaGetLastError();}
extern "C" cudaError_t aicraft_launch_residual_fp16(const __half* x,const __half* update,__half* output,int elements,cudaStream_t stream){int t=256; aicraft_residual_fp16_kernel<<<(elements+t-1)/t,t,0,stream>>>(x,update,output,elements); return cudaGetLastError();}
