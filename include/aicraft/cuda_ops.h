#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>

extern "C" cudaError_t aicraft_launch_rmsnorm(const float* x, const float* weight,
                                                float* y, int hidden, float eps,
                                                cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_rmsnorm_rows(const float* x, const float* weight,
                                                     float* y, int rows, int hidden, float eps,
                                                     cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_rmsnorm_fp16(const __half* x, const __half* weight,
                                                     __half* y, int hidden, float eps,
                                                     cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_rmsnorm_rows_fp16(const __half* x, const __half* weight,
                                                          __half* y, int rows, int hidden, float eps,
                                                          cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_gemm(const float* A, const float* B, float* C,
                                             int M, int N, int K, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_gemm_fp16(const __half* A, const __half* B, __half* C,
                                                  int M, int N, int K, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_softmax(const float* x, float* y, int rows, int cols, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_attention(const float* Q, const float* K, const float* V, float* O, int heads, int seq, int dim, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_kv_append(const float* k, const float* v, float* cache_k, float* cache_v, int tokens, int heads, int dim, int offset, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_kv_read(const float* cache_k, const float* cache_v, float* k, float* v, int tokens, int heads, int dim, int offset, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_kv_append_fp16(const __half* k, const __half* v, __half* cache_k, __half* cache_v, int tokens, int heads, int dim, int offset, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_paged_kv_append_fp16(const __half* k,const __half* v,__half* pages_k,__half* pages_v,const int* page_table,int layers,int layer,int page_tokens,int tokens,int heads,int dim,int offset,cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_paged_kv_append_batch_fp16(const __half* k,const __half* v,__half* pages_k,__half* pages_v,const int* page_tables,const int* positions,int batch,int max_pages,int layers,int layer,int page_tokens,int heads,int dim,cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_paged_kv_read_fp16(const __half* pages_k,const __half* pages_v,__half* k,__half* v,const int* page_table,int layers,int layer,int page_tokens,int tokens,int heads,int dim,int offset,cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_kv_read_fp16(const __half* cache_k, const __half* cache_v, __half* k, __half* v, int tokens, int heads, int dim, int offset, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_attention_decode(const float* q, const float* cache_k, const float* cache_v, float* o, int heads, int seq, int dim, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_gqa_attention_decode(const float* q, const float* cache_k,
                                                             const float* cache_v, float* o, int heads,
                                                             int kv_heads, int seq, int dim, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_gqa_attention_decode_fp16(const __half* q, const __half* cache_k,
                                                                   const __half* cache_v, __half* o, int heads,
                                                                   int kv_heads, int seq, int dim, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_paged_gqa_attention_decode_fp16(const __half* q,const __half* pages_k,const __half* pages_v,const int* page_table,__half* output,int layers,int layer,int page_tokens,int heads,int kv_heads,int seq,int dim,cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_paged_gqa_attention_decode_batch_fp16(const __half* q,const __half* pages_k,const __half* pages_v,const int* page_tables,const int* positions,__half* output,int batch,int max_pages,int layers,int layer,int page_tokens,int heads,int kv_heads,int dim,cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_gqa_attention_prefill(const float* q, const float* k,
                                                               const float* v, float* o, int tokens,
                                                               int heads, int kv_heads, int dim,
                                                               cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_gqa_attention_prefill_fp16(const __half* q, const __half* k,
                                                                    const __half* v, __half* o, int tokens,
                                                                    int heads, int kv_heads, int dim,
                                                                    int position_offset,
                                                                    cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_embedding(const int* token_ids, const float* table,
                                                  float* output, int tokens, int vocab, int hidden,
                                                  cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_rope(float* q, float* k, int heads, int kv_heads,
                                             int tokens, int head_dim, int position_offset,
                                             float theta, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_rope_fp16(__half* q, __half* k, int heads, int kv_heads,
                                                   int tokens, int head_dim, int position_offset,
                                                   float theta, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_rope_batch_fp16(__half* q,__half* k,const int* positions,int batch,int heads,int kv_heads,int head_dim,float theta,cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_swiglu(const float* gate, const float* up,
                                               float* output, int elements, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_residual(const float* x, const float* update,
                                                 float* output, int elements, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_swiglu_fp16(const __half* gate, const __half* up,
                                                    __half* output, int elements, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_residual_fp16(const __half* x, const __half* update,
                                                     __half* output, int elements, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_linear(const float* input, const float* weight,
                                               float* output, int rows, int in_features,
                                               int out_features, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_linear_fp16(const __half* input, const __half* weight,
                                                    __half* output, int rows, int in_features,
                                                    int out_features, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_argmax(const float* logits, int count, int* index,
                                               cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_argmax_fp16(const __half* logits, int count, int* index,
                                                    cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_topk(const float* logits, int count, int k,
                                             float* values, int* indices, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_topk_fp16(const __half* logits, int count, int k,
                                                  __half* values, int* indices, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_sample_fp16(const __half* logits, int count, float temperature,
                                                    unsigned long long seed, int* index, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_sample_topk_fp16(const __half* values, const int* indices, int k,
                                                         float temperature, float top_p, unsigned long long seed,
                                                         int* index, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_sort_logits_fp16(const __half* logits, int count,
                                                          float* values, int* indices, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_sample_sorted(float* values, const int* indices, int count,
                                                       float temperature, float top_p, unsigned long long seed,
                                                       int* index, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_sample_logits_fp16(const __half* logits, int count,
                                                             float temperature, int top_k, float top_p,
                                                             unsigned long long seed, float* workspace_values,
                                                             int* workspace_indices, int* index,
                                                             cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_apply_penalties_fp16(__half* logits, int vocab_size,
                                                              const int* history, int history_size,
                                                              float repetition_penalty, float frequency_penalty,
                                                              float presence_penalty, cudaStream_t stream);
extern "C" cudaError_t aicraft_launch_apply_penalties_fp16_with_counts(__half* logits, int vocab_size,
                                                                          const int* history, int history_size,
                                                                          float repetition_penalty, float frequency_penalty,
                                                                          float presence_penalty, int* counts,
                                                                          cudaStream_t stream);
