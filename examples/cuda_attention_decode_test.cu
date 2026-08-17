#include "aicraft/cuda_ops.h"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <vector>
int main(){const int H=2,S=5,D=8;std::vector<float>q(H*D),k(S*H*D),v(k.size()),r(q.size()),o(q.size());for(size_t i=0;i<q.size();++i)q[i]=sinf(i*.03f);for(size_t i=0;i<k.size();++i){k[i]=cosf(i*.02f);v[i]=sinf(i*.05f);}for(int h=0;h<H;++h){float w[S],m=-1e30f,z=0;for(int t=0;t<S;++t){float s=0;for(int d=0;d<D;++d)s+=q[h*D+d]*k[(t*H+h)*D+d];w[t]=s/sqrtf((float)D);m=fmaxf(m,w[t]);}for(int t=0;t<S;++t){w[t]=expf(w[t]-m);z+=w[t];}for(int d=0;d<D;++d){float y=0;for(int t=0;t<S;++t)y+=w[t]/z*v[(t*H+h)*D+d];r[h*D+d]=y;}}
float *dq,*dk,*dv,*do_;cudaMalloc(&dq,q.size()*4);cudaMalloc(&dk,k.size()*4);cudaMalloc(&dv,v.size()*4);cudaMalloc(&do_,o.size()*4);cudaMemcpy(dq,q.data(),q.size()*4,cudaMemcpyHostToDevice);cudaMemcpy(dk,k.data(),k.size()*4,cudaMemcpyHostToDevice);cudaMemcpy(dv,v.data(),v.size()*4,cudaMemcpyHostToDevice);if(aicraft_launch_attention_decode(dq,dk,dv,do_,H,S,D,nullptr)!=cudaSuccess)return 2;cudaDeviceSynchronize();cudaMemcpy(o.data(),do_,o.size()*4,cudaMemcpyDeviceToHost);float e=0;for(size_t i=0;i<o.size();++i)e=fmaxf(e,fabsf(o[i]-r[i]));cudaFree(dq);cudaFree(dk);cudaFree(dv);cudaFree(do_);std::cout<<"attention_decode_max_abs_error="<<e<<"\n";return e<1e-4f?0:1;}
