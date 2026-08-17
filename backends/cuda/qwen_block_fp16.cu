#include "aicraft/qwen_block_fp16.h"
#include "aicraft/cuda_ops.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
namespace aicraft {
struct QwenBlockExecutorFp16::GraphState {
  cudaStream_t stream=nullptr;cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
  __half* hidden=nullptr;const int* table=nullptr;int layer=-1,position=-1;uint64_t captures=0,replays=0;bool disabled=false;
  GraphState(){const char*off=std::getenv("AICRAFT_DISABLE_CUDA_GRAPH");if(off&&std::string(off)=="1"){disabled=true;return;}if(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)!=cudaSuccess)disabled=true;}
  ~GraphState(){if(exec)cudaGraphExecDestroy(exec);if(graph)cudaGraphDestroy(graph);if(stream)cudaStreamDestroy(stream);}
  void reset(){if(exec)cudaGraphExecDestroy(exec);if(graph)cudaGraphDestroy(graph);exec=nullptr;graph=nullptr;hidden=nullptr;table=nullptr;layer=position=-1;}
};
namespace {
const __half* half_data(const CudaHalfTensor* t) { return reinterpret_cast<const __half*>(t->data()); }
__half* half_data(CudaHalfTensor& t) { return reinterpret_cast<__half*>(t.data()); }
bool valid(const CudaHalfTensor* t, size_t n) { return t && t->data() && t->size() == n; }
bool shared_scores_fit(int sequence) {
  int limit = 0;
  return cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlock, 0) == cudaSuccess &&
         static_cast<size_t>(sequence) * sizeof(float) <= static_cast<size_t>(limit);
}
}
QwenBatchDecodeMetadataFp16::QwenBatchDecodeMetadataFp16()
    : tables_(CudaTensor::allocate(size_t(8) * 4096)),
      positions_(CudaTensor::allocate(8)) {}

int QwenBatchDecodeMetadataFp16::prepare(
    const std::vector<PagedKvCacheFp16*>& caches,
    const std::vector<int>& host_positions) noexcept {
  try {
    batch_ = 0;
    max_pages_ = 0;
    pool_.reset();
    const int batch = int(caches.size());
    if (batch <= 0 || batch > 8 || int(host_positions.size()) != batch) return 1;
    int max_pages = 0;
    std::shared_ptr<PagedKvPoolFp16> pool;
    for (int i = 0; i < batch; ++i) {
      if (!caches[i] || host_positions[i] < 0) return 1;
      if (!pool) pool = caches[i]->pool();
      else if (pool.get() != caches[i]->pool().get()) return 1;
      max_pages = std::max(max_pages, caches[i]->max_pages());
    }
    if (!pool || max_pages <= 0 || max_pages > 4096) return 1;
    for (int i = 0; i < batch; ++i) {
      if (caches[i]->ensure(host_positions[i])) return 1;
    }
    if (cudaMemset(tables_.data(), 0xff, size_t(batch) * max_pages * sizeof(int)) != cudaSuccess) return 2;
    for (int i = 0; i < batch; ++i) {
      if (cudaMemcpy(reinterpret_cast<int*>(tables_.data()) + size_t(i) * max_pages,
                     caches[i]->page_table(), size_t(caches[i]->max_pages()) * sizeof(int),
                     cudaMemcpyDeviceToDevice) != cudaSuccess) return 2;
    }
    if (cudaMemcpy(positions_.data(), host_positions.data(), size_t(batch) * sizeof(int),
                   cudaMemcpyHostToDevice) != cudaSuccess) return 2;
    pool_ = std::move(pool);
    batch_ = batch;
    max_pages_ = max_pages;
    ++preparations_;
    return 0;
  } catch (...) {
    return 3;
  }
}

QwenBlockExecutorFp16::QwenBlockExecutorFp16(QwenBlockConfig c)
  : c_(c), head_dim_(c.hidden_size / c.num_attention_heads),
    norm_(CudaHalfTensor::allocate(c.hidden_size)), q_(CudaHalfTensor::allocate(c.hidden_size)),
    k_(CudaHalfTensor::allocate(c.num_key_value_heads * head_dim_)),
    v_(CudaHalfTensor::allocate(c.num_key_value_heads * head_dim_)),
    attn_(CudaHalfTensor::allocate(c.hidden_size)), proj_(CudaHalfTensor::allocate(c.hidden_size)),
    gate_(CudaHalfTensor::allocate(c.intermediate_size)), up_(CudaHalfTensor::allocate(c.intermediate_size)),
    mlp_(CudaHalfTensor::allocate(c.hidden_size)),
    batch_norm_(CudaHalfTensor::allocate(size_t(8)*c.hidden_size)),batch_q_(CudaHalfTensor::allocate(size_t(8)*c.hidden_size)),
    batch_k_(CudaHalfTensor::allocate(size_t(8)*c.num_key_value_heads*head_dim_)),batch_v_(CudaHalfTensor::allocate(size_t(8)*c.num_key_value_heads*head_dim_)),
    batch_attn_(CudaHalfTensor::allocate(size_t(8)*c.hidden_size)),batch_proj_(CudaHalfTensor::allocate(size_t(8)*c.hidden_size)),
    batch_gate_(CudaHalfTensor::allocate(size_t(8)*c.intermediate_size)),batch_up_(CudaHalfTensor::allocate(size_t(8)*c.intermediate_size)),batch_mlp_(CudaHalfTensor::allocate(size_t(8)*c.hidden_size)),
    graph_(std::make_shared<GraphState>()) {
  if (c.hidden_size <= 0 || c.intermediate_size <= 0 || c.num_attention_heads <= 0 ||
      c.num_key_value_heads <= 0 || c.hidden_size % c.num_attention_heads != 0 ||
      c.num_attention_heads % c.num_key_value_heads != 0)
    throw std::invalid_argument("invalid Qwen FP16 config");
}
int QwenBlockExecutorFp16::decode(__half* h, const QwenBlockWeightsFp16& w,
    __half* cache_k, __half* cache_v, int position) noexcept {
  const int H = c_.hidden_size, KV = c_.num_key_value_heads * head_dim_, M = c_.intermediate_size;
  if (!h || !cache_k || !cache_v || position < 0 || !valid(w.input_norm, H) ||
      !valid(w.q_proj, size_t(H) * H) || !valid(w.k_proj, size_t(KV) * H) ||
      !valid(w.v_proj, size_t(KV) * H) || !valid(w.o_proj, size_t(H) * H) ||
      !valid(w.post_attention_norm, H) || !valid(w.gate_proj, size_t(M) * H) ||
      !valid(w.up_proj, size_t(M) * H) || !valid(w.down_proj, size_t(H) * M)) return 1;
  cudaError_t s = aicraft_launch_rmsnorm_fp16(h, half_data(w.input_norm), half_data(norm_), H, c_.rms_norm_eps, nullptr);
  if (s == cudaSuccess) s = aicraft_launch_linear_fp16(half_data(norm_), half_data(w.q_proj), half_data(q_), 1, H, H, nullptr);
  if (s == cudaSuccess) s = aicraft_launch_linear_fp16(half_data(norm_), half_data(w.k_proj), half_data(k_), 1, H, KV, nullptr);
  if (s == cudaSuccess) s = aicraft_launch_linear_fp16(half_data(norm_), half_data(w.v_proj), half_data(v_), 1, H, KV, nullptr);
  if (s == cudaSuccess) s = aicraft_launch_rope_fp16(half_data(q_), half_data(k_), c_.num_attention_heads, c_.num_key_value_heads, 1, head_dim_, position, c_.rope_theta, nullptr);
  if (s == cudaSuccess) s = aicraft_launch_kv_append_fp16(half_data(k_), half_data(v_), cache_k, cache_v, 1, c_.num_key_value_heads, head_dim_, position, nullptr);
  if (s == cudaSuccess) s = aicraft_launch_gqa_attention_decode_fp16(half_data(q_), cache_k, cache_v, half_data(attn_), c_.num_attention_heads, c_.num_key_value_heads, position + 1, head_dim_, nullptr);
  if (s == cudaSuccess) s = aicraft_launch_linear_fp16(half_data(attn_), half_data(w.o_proj), half_data(proj_), 1, H, H, nullptr);
  if (s == cudaSuccess) s = aicraft_launch_residual_fp16(h, half_data(proj_), h, H, nullptr);
  if (s == cudaSuccess) s = aicraft_launch_rmsnorm_fp16(h, half_data(w.post_attention_norm), half_data(norm_), H, c_.rms_norm_eps, nullptr);
  if (s == cudaSuccess) s = aicraft_launch_linear_fp16(half_data(norm_), half_data(w.gate_proj), half_data(gate_), 1, H, M, nullptr);
  if (s == cudaSuccess) s = aicraft_launch_linear_fp16(half_data(norm_), half_data(w.up_proj), half_data(up_), 1, H, M, nullptr);
  if (s == cudaSuccess) s = aicraft_launch_swiglu_fp16(half_data(gate_), half_data(up_), half_data(gate_), M, nullptr);
  if (s == cudaSuccess) s = aicraft_launch_linear_fp16(half_data(gate_), half_data(w.down_proj), half_data(mlp_), 1, M, H, nullptr);
  if (s == cudaSuccess) s = aicraft_launch_residual_fp16(h, half_data(mlp_), h, H, nullptr);
  return s == cudaSuccess ? 0 : 2;
}
int QwenBlockExecutorFp16::prefill(__half* h, int tokens, const QwenBlockWeightsFp16& w,
    __half* cache_k, __half* cache_v, int offset) noexcept {
  if (!h || !cache_k || !cache_v || tokens <= 0 || offset < 0) return 1;
  if (tokens > 1 && shared_scores_fit(offset + tokens)) {
    try {
      const int H = c_.hidden_size, KV = c_.num_key_value_heads * head_dim_, M = c_.intermediate_size;
      auto norm = CudaHalfTensor::allocate(size_t(tokens) * H), q = CudaHalfTensor::allocate(size_t(tokens) * H);
      auto k = CudaHalfTensor::allocate(size_t(tokens) * KV), v = CudaHalfTensor::allocate(size_t(tokens) * KV);
      auto attn = CudaHalfTensor::allocate(size_t(tokens) * H), proj = CudaHalfTensor::allocate(size_t(tokens) * H);
      auto gate = CudaHalfTensor::allocate(size_t(tokens) * M), up = CudaHalfTensor::allocate(size_t(tokens) * M);
      auto mlp = CudaHalfTensor::allocate(size_t(tokens) * H);
      cudaError_t s = aicraft_launch_rmsnorm_rows_fp16(h, half_data(w.input_norm), half_data(norm), tokens, H, c_.rms_norm_eps, nullptr);
      if (s == cudaSuccess) s = aicraft_launch_linear_fp16(half_data(norm), half_data(w.q_proj), half_data(q), tokens, H, H, nullptr);
      if (s == cudaSuccess) s = aicraft_launch_linear_fp16(half_data(norm), half_data(w.k_proj), half_data(k), tokens, H, KV, nullptr);
      if (s == cudaSuccess) s = aicraft_launch_linear_fp16(half_data(norm), half_data(w.v_proj), half_data(v), tokens, H, KV, nullptr);
      if (s == cudaSuccess) s = aicraft_launch_rope_fp16(half_data(q), half_data(k), c_.num_attention_heads, c_.num_key_value_heads, tokens, head_dim_, offset, c_.rope_theta, nullptr);
      if (s == cudaSuccess) s = aicraft_launch_kv_append_fp16(half_data(k), half_data(v), cache_k, cache_v, tokens, c_.num_key_value_heads, head_dim_, offset, nullptr);
      if (s == cudaSuccess) s = aicraft_launch_gqa_attention_prefill_fp16(half_data(q), cache_k, cache_v, half_data(attn), tokens, c_.num_attention_heads, c_.num_key_value_heads, head_dim_, offset, nullptr);
      if (s == cudaSuccess) s = aicraft_launch_linear_fp16(half_data(attn), half_data(w.o_proj), half_data(proj), tokens, H, H, nullptr);
      if (s == cudaSuccess) s = aicraft_launch_residual_fp16(h, half_data(proj), h, tokens * H, nullptr);
      if (s == cudaSuccess) s = aicraft_launch_rmsnorm_rows_fp16(h, half_data(w.post_attention_norm), half_data(norm), tokens, H, c_.rms_norm_eps, nullptr);
      if (s == cudaSuccess) s = aicraft_launch_linear_fp16(half_data(norm), half_data(w.gate_proj), half_data(gate), tokens, H, M, nullptr);
      if (s == cudaSuccess) s = aicraft_launch_linear_fp16(half_data(norm), half_data(w.up_proj), half_data(up), tokens, H, M, nullptr);
      if (s == cudaSuccess) s = aicraft_launch_swiglu_fp16(half_data(gate), half_data(up), half_data(gate), tokens * M, nullptr);
      if (s == cudaSuccess) s = aicraft_launch_linear_fp16(half_data(gate), half_data(w.down_proj), half_data(mlp), tokens, M, H, nullptr);
      if (s == cudaSuccess) s = aicraft_launch_residual_fp16(h, half_data(mlp), h, tokens * H, nullptr);
      return s == cudaSuccess ? 0 : 2;
    } catch (...) { return 1; }
  }
  for (int i = 0; i < tokens; ++i) {
    int rc = decode(h + size_t(i) * c_.hidden_size, w, cache_k, cache_v, offset + i);
    if (rc != 0) return rc;
  }
  return 0;
}
int QwenBlockExecutorFp16::decode(__half*h,const QwenBlockWeightsFp16&w,PagedKvCacheFp16&cache,int layer,int position)noexcept{
 const int H=c_.hidden_size,KV=c_.num_key_value_heads*head_dim_,M=c_.intermediate_size;if(!h||position<0||cache.ensure(position))return 1;
 cudaError_t s=aicraft_launch_rmsnorm_fp16(h,half_data(w.input_norm),half_data(norm_),H,c_.rms_norm_eps,nullptr);
 if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm_),half_data(w.q_proj),half_data(q_),1,H,H,nullptr);
 if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm_),half_data(w.k_proj),half_data(k_),1,H,KV,nullptr);
 if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm_),half_data(w.v_proj),half_data(v_),1,H,KV,nullptr);
 if(s==cudaSuccess)s=aicraft_launch_rope_fp16(half_data(q_),half_data(k_),c_.num_attention_heads,c_.num_key_value_heads,1,head_dim_,position,c_.rope_theta,nullptr);
 auto pool=cache.pool();if(s==cudaSuccess)s=aicraft_launch_paged_kv_append_fp16(half_data(k_),half_data(v_),cache.keys(),cache.values(),cache.page_table(),pool->layers(),layer,cache.page_tokens(),1,c_.num_key_value_heads,head_dim_,position,nullptr);
 if(s==cudaSuccess)s=aicraft_launch_paged_gqa_attention_decode_fp16(half_data(q_),cache.keys(),cache.values(),cache.page_table(),half_data(attn_),pool->layers(),layer,cache.page_tokens(),c_.num_attention_heads,c_.num_key_value_heads,position+1,head_dim_,nullptr);
 if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(attn_),half_data(w.o_proj),half_data(proj_),1,H,H,nullptr);if(s==cudaSuccess)s=aicraft_launch_residual_fp16(h,half_data(proj_),h,H,nullptr);
 if(s==cudaSuccess)s=aicraft_launch_rmsnorm_fp16(h,half_data(w.post_attention_norm),half_data(norm_),H,c_.rms_norm_eps,nullptr);if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm_),half_data(w.gate_proj),half_data(gate_),1,H,M,nullptr);
 if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm_),half_data(w.up_proj),half_data(up_),1,H,M,nullptr);if(s==cudaSuccess)s=aicraft_launch_swiglu_fp16(half_data(gate_),half_data(up_),half_data(gate_),M,nullptr);
 if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(gate_),half_data(w.down_proj),half_data(mlp_),1,M,H,nullptr);if(s==cudaSuccess)s=aicraft_launch_residual_fp16(h,half_data(mlp_),h,H,nullptr);return s==cudaSuccess?0:2;
}
int QwenBlockExecutorFp16::decode_graph(__half*h,const QwenBlockWeightsFp16&w,PagedKvCacheFp16&cache,int layer,int position)noexcept{
 if(!graph_||graph_->disabled)return decode(h,w,cache,layer,position);if(!h||position<0||cache.ensure(position))return 1;
 auto pool=cache.pool();const int*table=cache.page_table();
 if(graph_->exec&&graph_->hidden==h&&graph_->table==table&&graph_->layer==layer&&graph_->position==position){cudaError_t s=cudaGraphLaunch(graph_->exec,graph_->stream);if(s==cudaSuccess)s=cudaStreamSynchronize(graph_->stream);if(s==cudaSuccess){++graph_->replays;return 0;}graph_->reset();cudaGetLastError();}
 graph_->reset();cudaError_t s=cudaStreamBeginCapture(graph_->stream,cudaStreamCaptureModeThreadLocal);
 if(s==cudaSuccess){const int H=c_.hidden_size,KV=c_.num_key_value_heads*head_dim_,M=c_.intermediate_size;
  s=aicraft_launch_rmsnorm_fp16(h,half_data(w.input_norm),half_data(norm_),H,c_.rms_norm_eps,graph_->stream);
  if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm_),half_data(w.q_proj),half_data(q_),1,H,H,graph_->stream);if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm_),half_data(w.k_proj),half_data(k_),1,H,KV,graph_->stream);
  if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm_),half_data(w.v_proj),half_data(v_),1,H,KV,graph_->stream);if(s==cudaSuccess)s=aicraft_launch_rope_fp16(half_data(q_),half_data(k_),c_.num_attention_heads,c_.num_key_value_heads,1,head_dim_,position,c_.rope_theta,graph_->stream);
  if(s==cudaSuccess)s=aicraft_launch_paged_kv_append_fp16(half_data(k_),half_data(v_),cache.keys(),cache.values(),table,pool->layers(),layer,cache.page_tokens(),1,c_.num_key_value_heads,head_dim_,position,graph_->stream);
  if(s==cudaSuccess)s=aicraft_launch_paged_gqa_attention_decode_fp16(half_data(q_),cache.keys(),cache.values(),table,half_data(attn_),pool->layers(),layer,cache.page_tokens(),c_.num_attention_heads,c_.num_key_value_heads,position+1,head_dim_,graph_->stream);
  if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(attn_),half_data(w.o_proj),half_data(proj_),1,H,H,graph_->stream);if(s==cudaSuccess)s=aicraft_launch_residual_fp16(h,half_data(proj_),h,H,graph_->stream);
  if(s==cudaSuccess)s=aicraft_launch_rmsnorm_fp16(h,half_data(w.post_attention_norm),half_data(norm_),H,c_.rms_norm_eps,graph_->stream);if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm_),half_data(w.gate_proj),half_data(gate_),1,H,M,graph_->stream);
  if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm_),half_data(w.up_proj),half_data(up_),1,H,M,graph_->stream);if(s==cudaSuccess)s=aicraft_launch_swiglu_fp16(half_data(gate_),half_data(up_),half_data(gate_),M,graph_->stream);
  if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(gate_),half_data(w.down_proj),half_data(mlp_),1,M,H,graph_->stream);if(s==cudaSuccess)s=aicraft_launch_residual_fp16(h,half_data(mlp_),h,H,graph_->stream);
 }
 cudaError_t end=cudaStreamEndCapture(graph_->stream,&graph_->graph);if(s==cudaSuccess)s=end;if(s==cudaSuccess&&graph_->graph)s=cudaGraphInstantiate(&graph_->exec,graph_->graph,nullptr,nullptr,0);
 if(s==cudaSuccess)s=cudaGraphLaunch(graph_->exec,graph_->stream);if(s==cudaSuccess)s=cudaStreamSynchronize(graph_->stream);
 if(s==cudaSuccess){graph_->hidden=h;graph_->table=table;graph_->layer=layer;graph_->position=position;++graph_->captures;return 0;}graph_->reset();cudaGetLastError();return decode(h,w,cache,layer,position);
}
uint64_t QwenBlockExecutorFp16::graph_captures()const noexcept{return graph_?graph_->captures:0;}
uint64_t QwenBlockExecutorFp16::graph_replays()const noexcept{return graph_?graph_->replays:0;}
int QwenBlockExecutorFp16::decode_batch(__half*h,int batch,const QwenBlockWeightsFp16&w,const std::vector<PagedKvCacheFp16*>&caches,int layer,const std::vector<int>&positions)noexcept{
 try{QwenBatchDecodeMetadataFp16 metadata;if(batch!=int(caches.size())||metadata.prepare(caches,positions))return 1;return decode_batch(h,w,layer,metadata);}catch(...){return 3;}
}
int QwenBlockExecutorFp16::decode_batch(__half*h,const QwenBlockWeightsFp16&w,int layer,const QwenBatchDecodeMetadataFp16&metadata)noexcept{
 try{const int H=c_.hidden_size,KV=c_.num_key_value_heads*head_dim_,M=c_.intermediate_size;const int batch=metadata.batch(),max_pages=metadata.max_pages();auto pool=metadata.pool();if(!h||batch<=0||batch>8||!pool||layer<0||layer>=pool->layers()||!metadata.page_tables()||!metadata.positions())return 1;
  auto&norm=batch_norm_;auto&q=batch_q_;auto&k=batch_k_;auto&v=batch_v_;auto&attn=batch_attn_;auto&proj=batch_proj_;auto&gate=batch_gate_;auto&up=batch_up_;auto&mlp=batch_mlp_;const int*tables=metadata.page_tables();const int*device_positions=metadata.positions();
  cudaError_t s=aicraft_launch_rmsnorm_rows_fp16(h,half_data(w.input_norm),half_data(norm),batch,H,c_.rms_norm_eps,nullptr);if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm),half_data(w.q_proj),half_data(q),batch,H,H,nullptr);if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm),half_data(w.k_proj),half_data(k),batch,H,KV,nullptr);if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm),half_data(w.v_proj),half_data(v),batch,H,KV,nullptr);
  if(s==cudaSuccess)s=aicraft_launch_rope_batch_fp16(half_data(q),half_data(k),device_positions,batch,c_.num_attention_heads,c_.num_key_value_heads,head_dim_,c_.rope_theta,nullptr);if(s==cudaSuccess)s=aicraft_launch_paged_kv_append_batch_fp16(half_data(k),half_data(v),pool->keys(),pool->values(),tables,device_positions,batch,max_pages,pool->layers(),layer,pool->page_tokens(),c_.num_key_value_heads,head_dim_,nullptr);
  if(s==cudaSuccess)s=aicraft_launch_paged_gqa_attention_decode_batch_fp16(half_data(q),pool->keys(),pool->values(),tables,device_positions,half_data(attn),batch,max_pages,pool->layers(),layer,pool->page_tokens(),c_.num_attention_heads,c_.num_key_value_heads,head_dim_,nullptr);if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(attn),half_data(w.o_proj),half_data(proj),batch,H,H,nullptr);if(s==cudaSuccess)s=aicraft_launch_residual_fp16(h,half_data(proj),h,batch*H,nullptr);
  if(s==cudaSuccess)s=aicraft_launch_rmsnorm_rows_fp16(h,half_data(w.post_attention_norm),half_data(norm),batch,H,c_.rms_norm_eps,nullptr);if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm),half_data(w.gate_proj),half_data(gate),batch,H,M,nullptr);if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(norm),half_data(w.up_proj),half_data(up),batch,H,M,nullptr);if(s==cudaSuccess)s=aicraft_launch_swiglu_fp16(half_data(gate),half_data(up),half_data(gate),batch*M,nullptr);if(s==cudaSuccess)s=aicraft_launch_linear_fp16(half_data(gate),half_data(w.down_proj),half_data(mlp),batch,M,H,nullptr);if(s==cudaSuccess)s=aicraft_launch_residual_fp16(h,half_data(mlp),h,batch*H,nullptr);return s==cudaSuccess?0:2;
 }catch(...){return 3;}}
int QwenBlockExecutorFp16::prefill(__half*h,int tokens,const QwenBlockWeightsFp16&w,PagedKvCacheFp16&cache,int layer,int offset)noexcept{
 if(!h||tokens<=0||offset<0)return 1;for(int i=0;i<tokens;++i){int rc=decode(h+size_t(i)*c_.hidden_size,w,cache,layer,offset+i);if(rc)return rc;}return 0;
}
}
