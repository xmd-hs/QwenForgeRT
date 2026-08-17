#include <cuda_runtime.h>
#include <math.h>
__global__ void aicraft_attention_kernel(const float* Q,const float* K,const float* V,float* O,int heads,int seq,int dim){
  int h=blockIdx.x, q=blockIdx.y*blockDim.x+threadIdx.x; if(h>=heads||q>=seq)return; float scale=rsqrtf((float)dim);
  float mx=-1e30f; for(int k=0;k<seq;++k){float s=0;for(int d=0;d<dim;++d)s+=Q[(h*seq+q)*dim+d]*K[(h*seq+k)*dim+d];mx=fmaxf(mx,s*scale);}
  float den=0; for(int k=0;k<seq;++k){float s=0;for(int d=0;d<dim;++d)s+=Q[(h*seq+q)*dim+d]*K[(h*seq+k)*dim+d];den+=expf(s*scale-mx);}
  for(int d=0;d<dim;++d){float out=0;for(int k=0;k<seq;++k){float s=0;for(int j=0;j<dim;++j)s+=Q[(h*seq+q)*dim+j]*K[(h*seq+k)*dim+j];out+=expf(s*scale-mx)/den*V[(h*seq+k)*dim+d];}O[(h*seq+q)*dim+d]=out;}
}
extern "C" cudaError_t aicraft_launch_attention(const float*Q,const float*K,const float*V,float*O,int heads,int seq,int dim,cudaStream_t stream){dim3 block(32),grid(heads,(seq+31)/32);aicraft_attention_kernel<<<grid,block,0,stream>>>(Q,K,V,O,heads,seq,dim);return cudaGetLastError();}
