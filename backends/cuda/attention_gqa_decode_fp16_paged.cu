#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {
template <int BlockSize>
__device__ float block_sum(float value, float* scratch) {
  scratch[threadIdx.x] = value;
  __syncthreads();
  for (int stride = BlockSize / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    __syncthreads();
  }
  return scratch[0];
}

template <int BlockSize>
__global__ void paged_gqa_decode_tiled(
    const __half* queries, const __half* keys, const __half* values,
    const int* tables, const int* positions, __half* outputs, int batch,
    int max_pages, int layers, int layer, int page_tokens, int heads,
    int kv_heads, int fixed_seq, int dim) {
  const int item = blockIdx.x / heads;
  const int head = blockIdx.x % heads;
  if (item >= batch) return;
  const int seq = positions ? positions[item] + 1 : fixed_seq;
  const __half* query = queries + size_t(item) * heads * dim + head * dim;
  __half* output = outputs + size_t(item) * heads * dim + head * dim;
  if (seq <= 0 || seq > max_pages * page_tokens) {
    if (threadIdx.x < dim) output[threadIdx.x] = __float2half(0.0f);
    return;
  }

  const int* table = tables + size_t(item) * max_pages;
  const int kv_head = head * kv_heads / heads;
  const float scale = rsqrtf(float(dim));
  const int d = threadIdx.x;
  float accumulator = 0.0f;
  __shared__ float reduction[BlockSize];
  __shared__ float running_max, normalizer, previous_weight, token_weight;
  if (threadIdx.x == 0) {
    running_max = -3.402823466e+38F;
    normalizer = 0.0f;
  }
  __syncthreads();

  const int logical_pages = (seq + page_tokens - 1) / page_tokens;
  for (int logical_page = 0; logical_page < logical_pages; ++logical_page) {
    const int physical_page = table[logical_page];
    const int tokens_this_page = min(page_tokens, seq - logical_page * page_tokens);
    const size_t page_base =
        (size_t(physical_page) * layers + layer) * page_tokens * kv_heads * dim;
    for (int token = 0; token < tokens_this_page; ++token) {
      const __half* key = keys + page_base + size_t(token) * kv_heads * dim + kv_head * dim;
      const __half* value = values + page_base + size_t(token) * kv_heads * dim + kv_head * dim;
      const float partial = d < dim ? __half2float(query[d]) * __half2float(key[d]) : 0.0f;
      const float score = block_sum<BlockSize>(partial, reduction) * scale;
      if (threadIdx.x == 0) {
        const float next_max = fmaxf(running_max, score);
        previous_weight = expf(running_max - next_max);
        token_weight = expf(score - next_max);
        normalizer = normalizer * previous_weight + token_weight;
        running_max = next_max;
      }
      __syncthreads();
      if (d < dim) accumulator = accumulator * previous_weight + token_weight * __half2float(value[d]);
      __syncthreads();
    }
  }
  if (d < dim) output[d] = __float2half(accumulator / normalizer);
}

cudaError_t launch_tiled(
    const __half* q, const __half* keys, const __half* values, const int* tables,
    const int* positions, __half* out, int batch, int max_pages, int layers,
    int layer, int page_tokens, int heads, int kv_heads, int fixed_seq, int dim,
    cudaStream_t stream) {
  const int blocks = batch * heads;
  if (dim <= 128) {
    paged_gqa_decode_tiled<128><<<blocks, 128, 0, stream>>>(q, keys, values, tables, positions, out, batch, max_pages, layers, layer, page_tokens, heads, kv_heads, fixed_seq, dim);
  } else {
    paged_gqa_decode_tiled<256><<<blocks, 256, 0, stream>>>(q, keys, values, tables, positions, out, batch, max_pages, layers, layer, page_tokens, heads, kv_heads, fixed_seq, dim);
  }
  return cudaGetLastError();
}

bool invalid_common(const __half* q, const __half* keys, const __half* values,
                    const int* tables, const __half* out, int layers, int layer,
                    int page_tokens, int heads, int kv_heads, int dim) {
  return !q || !keys || !values || !tables || !out || layers <= 0 || layer < 0 ||
         layer >= layers || page_tokens <= 0 || heads <= 0 || kv_heads <= 0 ||
         heads % kv_heads != 0 || dim <= 0 || dim > 256;
}
}  // namespace

extern "C" cudaError_t aicraft_launch_paged_gqa_attention_decode_fp16(
    const __half* q, const __half* keys, const __half* values, const int* table,
    __half* out, int layers, int layer, int page_tokens, int heads, int kv_heads,
    int seq, int dim, cudaStream_t stream) {
  if (invalid_common(q, keys, values, table, out, layers, layer, page_tokens, heads, kv_heads, dim) || seq <= 0) return cudaErrorInvalidValue;
  const int pages = (seq + page_tokens - 1) / page_tokens;
  return launch_tiled(q, keys, values, table, nullptr, out, 1, pages, layers, layer, page_tokens, heads, kv_heads, seq, dim, stream);
}

extern "C" cudaError_t aicraft_launch_paged_gqa_attention_decode_batch_fp16(
    const __half* q, const __half* keys, const __half* values, const int* tables,
    const int* positions, __half* out, int batch, int max_pages, int layers,
    int layer, int page_tokens, int heads, int kv_heads, int dim,
    cudaStream_t stream) {
  if (invalid_common(q, keys, values, tables, out, layers, layer, page_tokens, heads, kv_heads, dim) || !positions || batch <= 0 || max_pages <= 0) return cudaErrorInvalidValue;
  return launch_tiled(q, keys, values, tables, positions, out, batch, max_pages, layers, layer, page_tokens, heads, kv_heads, 0, dim, stream);
}
