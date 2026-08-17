#include "aicraft/cuda_ops.h"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <vector>
int main() {
  const int M=37,N=29,K=41; std::vector<float> A(M*K),B(K*N),C(M*N),R(M*N);
  for(int i=0;i<M*K;++i) A[i]=std::sin(i*0.01f); for(int i=0;i<K*N;++i) B[i]=std::cos(i*0.02f);
  for(int r=0;r<M;++r) for(int c=0;c<N;++c) { float s=0; for(int k=0;k<K;++k) s+=A[r*K+k]*B[k*N+c]; R[r*N+c]=s; }
  float *da,*db,*dc; cudaMalloc(&da,A.size()*4); cudaMalloc(&db,B.size()*4); cudaMalloc(&dc,C.size()*4);
  cudaMemcpy(da,A.data(),A.size()*4,cudaMemcpyHostToDevice); cudaMemcpy(db,B.data(),B.size()*4,cudaMemcpyHostToDevice);
  if(aicraft_launch_gemm(da,db,dc,M,N,K,nullptr)!=cudaSuccess) return 2; cudaDeviceSynchronize(); cudaMemcpy(C.data(),dc,C.size()*4,cudaMemcpyDeviceToHost);
  float e=0; for(size_t i=0;i<C.size();++i) e=std::max(e,std::abs(C[i]-R[i])); cudaFree(da);cudaFree(db);cudaFree(dc); std::cout<<"gemm_max_abs_error="<<e<<"\n"; return e<1e-4f?0:1;
}
