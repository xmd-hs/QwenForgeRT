#include "aicraft/qwen_block.h"

#include <cuda_runtime.h>

#include <cmath>
#include <iostream>
#include <vector>

int main() {
  constexpr int hidden = 8, intermediate = 12, heads = 2, kv_heads = 1, max_tokens = 4;
  const auto upload = [](size_t size, float value) { return aicraft::CudaTensor::upload(std::vector<float>(size, value)); };
  auto norm1 = upload(hidden, 1.0f); auto q = upload(hidden * hidden, 0.01f);
  auto k = upload(kv_heads * (hidden / heads) * hidden, 0.01f);
  auto v = upload(kv_heads * (hidden / heads) * hidden, 0.02f); auto o = upload(hidden * hidden, 0.01f);
  auto norm2 = upload(hidden, 1.0f); auto gate = upload(intermediate * hidden, 0.01f);
  auto up = upload(intermediate * hidden, 0.02f); auto down = upload(hidden * intermediate, 0.01f);
  auto hidden_state = upload(hidden, 0.1f);
  auto cache_k = aicraft::CudaTensor::allocate(max_tokens * kv_heads * (hidden / heads));
  auto cache_v = aicraft::CudaTensor::allocate(max_tokens * kv_heads * (hidden / heads));
  aicraft::QwenBlockExecutor block({hidden, intermediate, heads, kv_heads, 1e-6f, 10000.0f});
  const aicraft::QwenBlockWeights weights{&norm1, &q, &k, &v, &o, &norm2, &gate, &up, &down};
  if (block.decode(hidden_state.data(), weights, cache_k.data(), cache_v.data(), 0) != 0 || cudaDeviceSynchronize() != cudaSuccess) return 1;
  const auto result = hidden_state.download();
  for (float value : result) if (!std::isfinite(value)) return 2;
  std::cout << "qwen_block_decode=OK hidden=" << result.size() << '\n';
  return 0;
}
