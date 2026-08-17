#include "aicraft/cuda_ops.h"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <vector>
int main(){const int H=2,S=5,D=8;std::vector<float>q(H*S*D),k(q.size()),v(q.size()),o(q.size()),r(q.size());for(size_t i=0;i<q.size();++i){q[i]=sinf(i*.03f);k[i]=cosf(i*.02f);v[i]=sinf(i*.05f);}for(int h=0;h<H;++h)for(int qi=0;qi<S;++qi){float w[S],den=0,m=-1e30f;for(int kk=0;kk<S;++kk){float z=0;for(int d=0;d<D;++d)z+=q[(h*S+qi)*D+d]*k[(h*S+kk)*D+d];w[kk]=z/sqrtf((float)D);m=fmaxf(m,w[kk]);}for(int kk=0;kk<S;++kk){w[kk]=expf(w[kk]-m);den+=w[kk];}for(int d=0;d<D;++d){float z=0;for(int kk=0;kk<S;++kk)z+=w[kk]/den*v[(h*S+kk)*D+d];r[(h*S+qi)*D+d]=z;}}
float *dq,*dk,*dv,*do_;cudaMalloc(&dq,q.size()*4);cudaMalloc(&dk,k.size()*4);cudaMalloc(&dv,v.size()*4);cudaMalloc(&do_,o.size()*4);cudaMemcpy(dq,q.data(),q.size()*4,cudaMemcpyHostToDevice);cudaMemcpy(dk,k.data(),k.size()*4,cudaMemcpyHostToDevice);cudaMemcpy(dv,v.data(),v.size()*4,cudaMemcpyHostToDevice);if(aicraft_launch_attention(dq,dk,dv,do_,H,S,D,nullptr)!=cudaSuccess)return 2;cudaDeviceSynchronize();cudaMemcpy(o.data(),do_,o.size()*4,cudaMemcpyDeviceToHost);float e=0;for(size_t i=0;i<o.size();++i)e=fmaxf(e,fabsf(o[i]-r[i]));cudaFree(dq);cudaFree(dk);cudaFree(dv);cudaFree(do_);std::cout<<"attention_max_abs_error="<<e<<"\n";return e<1e-4f?0:1;}
