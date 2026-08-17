#include "aicraft/cuda_ops.h"

#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  constexpr int rows = 3, input = 5, output = 4;
  std::vector<float> x(rows * input), weight(output * input), expected(rows * output), actual(rows * output);
  for (int i = 0; i < static_cast<int>(x.size()); ++i) x[i] = 0.1f * (i - 4);
  for (int i = 0; i < static_cast<int>(weight.size()); ++i) weight[i] = 0.05f * (i - 7);
  for (int r = 0; r < rows; ++r) for (int o = 0; o < output; ++o) for (int k = 0; k < input; ++k) expected[r * output + o] += x[r * input + k] * weight[o * input + k];
  float *dx=nullptr,*dw=nullptr,*do_=nullptr; cudaMalloc(&dx,x.size()*sizeof(float));cudaMalloc(&dw,weight.size()*sizeof(float));cudaMalloc(&do_,actual.size()*sizeof(float));
  cudaMemcpy(dx,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice);cudaMemcpy(dw,weight.data(),weight.size()*sizeof(float),cudaMemcpyHostToDevice);
  if(aicraft_launch_linear(dx,dw,do_,rows,input,output,nullptr)!=cudaSuccess||cudaDeviceSynchronize()!=cudaSuccess)return 1;
  cudaMemcpy(actual.data(),do_,actual.size()*sizeof(float),cudaMemcpyDeviceToHost);cudaFree(dx);cudaFree(dw);cudaFree(do_);
  float error=0;for(size_t i=0;i<actual.size();++i)error=fmaxf(error,fabsf(actual[i]-expected[i]));
  std::cout << "linear_max_abs_error=" << error << '\n'; return error < 1e-6f ? 0 : 2;
}
