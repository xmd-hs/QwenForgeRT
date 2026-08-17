#include "aicraft/cuda_half_tensor.h"
#include "aicraft/cuda_ops.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

template <class T>
struct DeviceBuffer {
  T* data = nullptr;
  explicit DeviceBuffer(size_t count) { if (cudaMalloc(&data, count * sizeof(T)) != cudaSuccess) throw std::runtime_error("cudaMalloc failed"); }
  ~DeviceBuffer() { if (data) cudaFree(data); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

static float half_value(float value) { return __half2float(__float2half(value)); }

static std::vector<float> reference(
    const std::vector<float>& q, const std::vector<float>& keys,
    const std::vector<float>& values, const std::vector<int>& table, int item,
    int max_pages, int layers, int layer, int page_tokens, int heads,
    int kv_heads, int seq, int dim) {
  std::vector<float> output(size_t(heads) * dim);
  const float scale = 1.0f / std::sqrt(float(dim));
  for (int head = 0; head < heads; ++head) {
    const int kv_head = head * kv_heads / heads;
    std::vector<float> scores(seq);
    float maximum = -3.402823466e+38F, sum = 0.0f;
    for (int token = 0; token < seq; ++token) {
      const int page = table[size_t(item) * max_pages + token / page_tokens];
      const size_t base = ((size_t(page) * layers + layer) * page_tokens + token % page_tokens) * kv_heads * dim + kv_head * dim;
      float dot = 0.0f;
      for (int d = 0; d < dim; ++d) dot += half_value(q[(size_t(item) * heads + head) * dim + d]) * half_value(keys[base + d]);
      scores[token] = dot * scale;
      maximum = std::max(maximum, scores[token]);
    }
    for (float score : scores) sum += std::exp(score - maximum);
    for (int d = 0; d < dim; ++d) {
      float value = 0.0f;
      for (int token = 0; token < seq; ++token) {
        const int page = table[size_t(item) * max_pages + token / page_tokens];
        const size_t base = ((size_t(page) * layers + layer) * page_tokens + token % page_tokens) * kv_heads * dim + kv_head * dim;
        value += std::exp(scores[token] - maximum) / sum * half_value(values[base + d]);
      }
      output[size_t(head) * dim + d] = value;
    }
  }
  return output;
}

static float maximum_error(const std::vector<uint16_t>& actual,
                           const std::vector<float>& expected, size_t offset) {
  float error = 0.0f;
  for (size_t i = 0; i < expected.size(); ++i) {
    error = std::max(error, std::abs(__half2float(__ushort_as_half(actual[offset + i])) - expected[i]));
  }
  return error;
}

int main() {
  try {
    constexpr int batch = 2, max_pages = 3, physical_pages = 6, layers = 2;
    constexpr int layer = 1, page_tokens = 4, heads = 4, kv_heads = 2, dim = 8;
    const std::vector<int> positions{8, 4};
    const std::vector<int> tables{4, 1, 3, 5, 2, 0};
    std::vector<float> queries(size_t(batch) * heads * dim);
    std::vector<float> keys(size_t(physical_pages) * layers * page_tokens * kv_heads * dim);
    std::vector<float> values(keys.size());
    for (size_t i = 0; i < queries.size(); ++i) queries[i] = std::sin(float(i + 1) * 0.13f);
    for (size_t i = 0; i < keys.size(); ++i) {
      keys[i] = std::cos(float(i + 3) * 0.017f);
      values[i] = std::sin(float(i + 7) * 0.011f);
    }

    auto device_q = aicraft::CudaHalfTensor::upload_f32(queries);
    auto device_k = aicraft::CudaHalfTensor::upload_f32(keys);
    auto device_v = aicraft::CudaHalfTensor::upload_f32(values);
    auto single_out = aicraft::CudaHalfTensor::allocate(size_t(heads) * dim);
    auto batch_out = aicraft::CudaHalfTensor::allocate(size_t(batch) * heads * dim);
    DeviceBuffer<int> device_tables(tables.size()), device_positions(positions.size());
    if (cudaMemcpy(device_tables.data, tables.data(), tables.size() * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(device_positions.data, positions.data(), positions.size() * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) return 1;

    if (aicraft_launch_paged_gqa_attention_decode_fp16(
            reinterpret_cast<const __half*>(device_q.data()),
            reinterpret_cast<const __half*>(device_k.data()),
            reinterpret_cast<const __half*>(device_v.data()), device_tables.data,
            reinterpret_cast<__half*>(single_out.data()), layers, layer, page_tokens,
            heads, kv_heads, positions[0] + 1, dim, nullptr) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) return 2;
    const auto expected0 = reference(queries, keys, values, tables, 0, max_pages,
                                     layers, layer, page_tokens, heads, kv_heads,
                                     positions[0] + 1, dim);
    const float single_error = maximum_error(single_out.download(), expected0, 0);

    if (aicraft_launch_paged_gqa_attention_decode_batch_fp16(
            reinterpret_cast<const __half*>(device_q.data()),
            reinterpret_cast<const __half*>(device_k.data()),
            reinterpret_cast<const __half*>(device_v.data()), device_tables.data,
            device_positions.data, reinterpret_cast<__half*>(batch_out.data()), batch,
            max_pages, layers, layer, page_tokens, heads, kv_heads, dim, nullptr) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) return 3;
    const auto expected1 = reference(queries, keys, values, tables, 1, max_pages,
                                     layers, layer, page_tokens, heads, kv_heads,
                                     positions[1] + 1, dim);
    const auto batch_raw = batch_out.download();
    const float batch_error = std::max(maximum_error(batch_raw, expected0, 0),
                                       maximum_error(batch_raw, expected1, size_t(heads) * dim));

    const cudaError_t invalid = aicraft_launch_paged_gqa_attention_decode_fp16(
        reinterpret_cast<const __half*>(device_q.data()),
        reinterpret_cast<const __half*>(device_k.data()),
        reinterpret_cast<const __half*>(device_v.data()), device_tables.data,
        reinterpret_cast<__half*>(single_out.data()), layers, layer, page_tokens,
        heads, kv_heads, positions[0] + 1, 257, nullptr);
    if (invalid != cudaErrorInvalidValue || single_error > 0.002f || batch_error > 0.002f) return 4;
    std::cout << "paged_gqa_tiled_fp16=OK seq=9,5 pages=3 max_abs_error="
              << std::max(single_error, batch_error) << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 5;
  }
}
