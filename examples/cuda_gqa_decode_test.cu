#include "aicraft/cuda_ops.h"

#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  constexpr int heads = 4, kv_heads = 2, seq = 7, dim = 8;
  std::vector<float> q(heads * dim), k(seq * kv_heads * dim), v(seq * kv_heads * dim), expected(heads * dim), output(heads * dim);
  for (size_t i = 0; i < q.size(); ++i) q[i] = 0.01f * static_cast<float>(i + 1);
  for (size_t i = 0; i < k.size(); ++i) { k[i] = 0.02f * static_cast<float>((i % 17) - 8); v[i] = 0.03f * static_cast<float>((i % 13) - 6); }
  for (int h = 0; h < heads; ++h) {
    const int kh = h * kv_heads / heads;
    std::vector<float> score(seq); float maximum = -1e30f;
    for (int t = 0; t < seq; ++t) { for (int d = 0; d < dim; ++d) score[t] += q[h * dim + d] * k[(t * kv_heads + kh) * dim + d]; score[t] *= 1.0f / sqrtf(static_cast<float>(dim)); maximum = fmaxf(maximum, score[t]); }
    float sum = 0.0f; for (float& x : score) { x = expf(x - maximum); sum += x; } for (float& x : score) x /= sum;
    for (int d = 0; d < dim; ++d) for (int t = 0; t < seq; ++t) expected[h * dim + d] += score[t] * v[(t * kv_heads + kh) * dim + d];
  }
  float *dq=nullptr,*dk=nullptr,*dv=nullptr,*do_=nullptr;
  cudaMalloc(&dq,q.size()*sizeof(float)); cudaMalloc(&dk,k.size()*sizeof(float)); cudaMalloc(&dv,v.size()*sizeof(float)); cudaMalloc(&do_,output.size()*sizeof(float));
  cudaMemcpy(dq,q.data(),q.size()*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(dk,k.data(),k.size()*sizeof(float),cudaMemcpyHostToDevice); cudaMemcpy(dv,v.data(),v.size()*sizeof(float),cudaMemcpyHostToDevice);
  if (aicraft_launch_gqa_attention_decode(dq,dk,dv,do_,heads,kv_heads,seq,dim,nullptr)!=cudaSuccess || cudaDeviceSynchronize()!=cudaSuccess) return 1;
  cudaMemcpy(output.data(),do_,output.size()*sizeof(float),cudaMemcpyDeviceToHost); cudaFree(dq);cudaFree(dk);cudaFree(dv);cudaFree(do_);
  float error=0; for(size_t i=0;i<output.size();++i) error=fmaxf(error,fabsf(output[i]-expected[i]));
  std::cout << "gqa_decode_max_abs_error=" << error << '\n'; return error < 1e-5f ? 0 : 2;
}
