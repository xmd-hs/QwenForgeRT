#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

__global__ void aicraft_rope_kernel(float* values, int heads, int tokens, int head_dim,
                                    int position_offset, float theta) {
  const int pair = blockIdx.x * blockDim.x + threadIdx.x;
  const int pairs_per_head = head_dim / 2;
  const int total = heads * tokens * pairs_per_head;
  if (pair >= total) return;
  const int feature_pair = pair % pairs_per_head;
  const int token = (pair / pairs_per_head) % tokens;
  const int head = pair / (pairs_per_head * tokens);
  const float frequency = powf(theta, -static_cast<float>(2 * feature_pair) / head_dim);
  const float angle = (position_offset + token) * frequency;
  const float cosine = cosf(angle);
  const float sine = sinf(angle);
  float* vector = values + (token * heads + head) * head_dim + 2 * feature_pair;
  const float first = vector[0];
  const float second = vector[1];
  vector[0] = first * cosine - second * sine;
  vector[1] = first * sine + second * cosine;
}

extern "C" cudaError_t aicraft_launch_rope(float* q, float* k, int heads, int kv_heads,
                                             int tokens, int head_dim, int position_offset,
                                             float theta, cudaStream_t stream) {
  if (!q || !k || heads <= 0 || kv_heads <= 0 || tokens <= 0 || head_dim <= 0 ||
      head_dim % 2 != 0 || theta <= 0.0f) return cudaErrorInvalidValue;
  constexpr int threads = 256;
  const int q_pairs = heads * tokens * (head_dim / 2);
  const int k_pairs = kv_heads * tokens * (head_dim / 2);
  aicraft_rope_kernel<<<(q_pairs + threads - 1) / threads, threads, 0, stream>>>(q, heads, tokens, head_dim, position_offset, theta);
  aicraft_rope_kernel<<<(k_pairs + threads - 1) / threads, threads, 0, stream>>>(k, kv_heads, tokens, head_dim, position_offset, theta);
  return cudaGetLastError();
}

__global__ void aicraft_rope_fp16_kernel(__half* values, int heads, int tokens, int head_dim,
                                         int position_offset, float theta) {
  const int pair = blockIdx.x * blockDim.x + threadIdx.x;
  const int pairs_per_head = head_dim / 2;
  const int total = heads * tokens * pairs_per_head;
  if (pair >= total) return;
  const int feature_pair = pair % pairs_per_head;
  const int token = (pair / pairs_per_head) % tokens;
  const int head = pair / (pairs_per_head * tokens);
  const float frequency = powf(theta, -static_cast<float>(2 * feature_pair) / head_dim);
  const float angle = (position_offset + token) * frequency;
  const float cosine = cosf(angle), sine = sinf(angle);
  __half* vector = values + (token * heads + head) * head_dim + 2 * feature_pair;
  const float first = __half2float(vector[0]), second = __half2float(vector[1]);
  vector[0] = __float2half(first * cosine - second * sine);
  vector[1] = __float2half(first * sine + second * cosine);
}

extern "C" cudaError_t aicraft_launch_rope_fp16(__half* q, __half* k, int heads, int kv_heads,
                                                   int tokens, int head_dim, int position_offset,
                                                   float theta, cudaStream_t stream) {
  if (!q || !k || heads <= 0 || kv_heads <= 0 || tokens <= 0 || head_dim <= 0 || head_dim % 2 != 0 || theta <= 0.0f)
    return cudaErrorInvalidValue;
  constexpr int threads = 256;
  const int q_pairs = heads * tokens * (head_dim / 2), k_pairs = kv_heads * tokens * (head_dim / 2);
  aicraft_rope_fp16_kernel<<<(q_pairs + threads - 1) / threads, threads, 0, stream>>>(q, heads, tokens, head_dim, position_offset, theta);
  aicraft_rope_fp16_kernel<<<(k_pairs + threads - 1) / threads, threads, 0, stream>>>(k, kv_heads, tokens, head_dim, position_offset, theta);
  return cudaGetLastError();
}
__global__ void aicraft_rope_batch_kernel(__half*values,const int*positions,int batch,int heads,int dim,float theta){int pair=blockIdx.x*blockDim.x+threadIdx.x,pairs=dim/2,total=batch*heads*pairs;if(pair>=total)return;int feature=pair%pairs,head=(pair/pairs)%heads,item=pair/(pairs*heads);float frequency=powf(theta,-float(2*feature)/dim),angle=positions[item]*frequency,c=cosf(angle),s=sinf(angle);__half*vector=values+(size_t(item)*heads+head)*dim+2*feature;float a=__half2float(vector[0]),b=__half2float(vector[1]);vector[0]=__float2half(a*c-b*s);vector[1]=__float2half(a*s+b*c);}
extern "C" cudaError_t aicraft_launch_rope_batch_fp16(__half*q,__half*k,const int*positions,int batch,int heads,int kv_heads,int dim,float theta,cudaStream_t stream){if(!q||!k||!positions||batch<=0||heads<=0||kv_heads<=0||dim<=0||dim%2||theta<=0)return cudaErrorInvalidValue;int qt=batch*heads*(dim/2),kt=batch*kv_heads*(dim/2);aicraft_rope_batch_kernel<<<(qt+255)/256,256,0,stream>>>(q,positions,batch,heads,dim,theta);aicraft_rope_batch_kernel<<<(kt+255)/256,256,0,stream>>>(k,positions,batch,kv_heads,dim,theta);return cudaGetLastError();}
