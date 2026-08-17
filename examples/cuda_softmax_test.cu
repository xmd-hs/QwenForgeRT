#include "aicraft/cuda_ops.h"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <vector>
int main() { const int R=7,C=31; std::vector<float>x(R*C),y(R*C),ref(R*C); for(int i=0;i<R*C;++i)x[i]=std::sin(i*.13f)*7;
 for(int r=0;r<R;++r){float m=-1e30f,s=0;for(int c=0;c<C;++c)m=std::max(m,x[r*C+c]);for(int c=0;c<C;++c)s+=std::exp(x[r*C+c]-m);for(int c=0;c<C;++c)ref[r*C+c]=std::exp(x[r*C+c]-m)/s;}
 float *dx,*dy;cudaMalloc(&dx,x.size()*4);cudaMalloc(&dy,y.size()*4);cudaMemcpy(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice);if(aicraft_launch_softmax(dx,dy,R,C,nullptr)!=cudaSuccess)return 2;cudaDeviceSynchronize();cudaMemcpy(y.data(),dy,y.size()*4,cudaMemcpyDeviceToHost);float e=0;for(size_t i=0;i<y.size();++i)e=std::max(e,std::abs(y[i]-ref[i]));cudaFree(dx);cudaFree(dy);std::cout<<"softmax_max_abs_error="<<e<<"\n";return e<1e-5f?0:1;}
