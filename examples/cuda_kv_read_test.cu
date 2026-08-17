#include "aicraft/cuda_ops.h"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
int main(){const int T=3,H=2,D=4,O=5;std::vector<float>ck(O*H*D),cv(ck.size()),k(T*H*D),v(k.size()),rk(k.size()),rv(v.size());for(size_t i=0;i<ck.size();++i){ck[i]=i*.1f;cv[i]=-i*.2f;}float *dck,*dcv,*dk,*dv;cudaMalloc(&dck,ck.size()*4);cudaMalloc(&dcv,cv.size()*4);cudaMalloc(&dk,k.size()*4);cudaMalloc(&dv,v.size()*4);cudaMemcpy(dck,ck.data(),ck.size()*4,cudaMemcpyHostToDevice);cudaMemcpy(dcv,cv.data(),cv.size()*4,cudaMemcpyHostToDevice);if(aicraft_launch_kv_read(dck,dcv,dk,dv,T,H,D,1,nullptr)!=cudaSuccess)return 2;cudaDeviceSynchronize();cudaMemcpy(rk.data(),dk,rk.size()*4,cudaMemcpyDeviceToHost);cudaMemcpy(rv.data(),dv,rv.size()*4,cudaMemcpyDeviceToHost);float e=0;for(int t=0;t<T;++t)for(int r=0;r<H*D;++r){e=fmaxf(e,fabsf(rk[t*H*D+r]-ck[(t+1)*H*D+r]));e=fmaxf(e,fabsf(rv[t*H*D+r]-cv[(t+1)*H*D+r]));}cudaFree(dck);cudaFree(dcv);cudaFree(dk);cudaFree(dv);std::cout<<"kv_read_max_abs_error="<<e<<"\n";return e==0?0:1;}
