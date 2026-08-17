#include "aicraft/cuda_ops.h"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
int main(){const int T=3,H=2,D=4,O=5;std::vector<float>k(T*H*D),v(k.size()),ck(O*H*D,-1),cv(ck.size(),-1);for(size_t i=0;i<k.size();++i){k[i]=i*.1f;v[i]=-i*.2f;}float *dk,*dv,*dck,*dcv;cudaMalloc(&dk,k.size()*4);cudaMalloc(&dv,v.size()*4);cudaMalloc(&dck,ck.size()*4);cudaMalloc(&dcv,cv.size()*4);cudaMemcpy(dk,k.data(),k.size()*4,cudaMemcpyHostToDevice);cudaMemcpy(dv,v.data(),v.size()*4,cudaMemcpyHostToDevice);cudaMemcpy(dck,ck.data(),ck.size()*4,cudaMemcpyHostToDevice);cudaMemcpy(dcv,cv.data(),cv.size()*4,cudaMemcpyHostToDevice);if(aicraft_launch_kv_append(dk,dv,dck,dcv,T,H,D,1,nullptr)!=cudaSuccess)return 2;cudaDeviceSynchronize();cudaMemcpy(ck.data(),dck,ck.size()*4,cudaMemcpyDeviceToHost);cudaMemcpy(cv.data(),dcv,cv.size()*4,cudaMemcpyDeviceToHost);float e=0;for(int t=0;t<T;++t)for(int r=0;r<H*D;++r){e=fmaxf(e,fabsf(ck[((t+1)*H*D)+r]-k[t*H*D+r]));e=fmaxf(e,fabsf(cv[((t+1)*H*D)+r]-v[t*H*D+r]));}cudaFree(dk);cudaFree(dv);cudaFree(dck);cudaFree(dcv);std::cout<<"kv_append_max_abs_error="<<e<<"\n";return e==0?0:1;}
