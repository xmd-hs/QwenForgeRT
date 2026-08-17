#include "aicraft/model_config.h"
#include "aicraft/qwen_block.h"
#include "aicraft/qwen_block_fp16.h"
#include "aicraft/qwen_device_weights.h"
#include "aicraft/qwen_device_weights_fp16.h"
#include "aicraft/qwen_kv_cache.h"
#include "aicraft/qwen_kv_cache_fp16.h"
#include "aicraft/safetensors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <vector>
int main(int argc, char** argv) {
  if (argc != 2) { std::cerr << "usage: aicraft_qwen_fp16_error_test <model-dir>\n"; return 1; }
  try {
    std::filesystem::path model(argv[1]);
    auto c = aicraft::load_qwen_config((model / "config.json").string());
    auto index = aicraft::SafeTensorIndex::open((model / "model.safetensors").string());
    auto embedding = index.read_f32("model.embed_tokens.weight");
    std::vector<float> input(embedding.begin(), embedding.begin() + c.hidden_size);
    auto fp32 = aicraft::CudaTensor::upload(input);
    auto fp16 = aicraft::CudaHalfTensor::upload_f32(input);
    auto w32 = aicraft::QwenLayerDeviceWeights::load(index, 0);
    auto w16 = aicraft::QwenLayerDeviceWeightsFp16::load(index, 0);
    aicraft::QwenKvCache cache32(1, 1, c.num_key_value_heads, c.head_dim());
    aicraft::QwenKvCacheFp16 cache16(1, 1, c.num_key_value_heads, c.head_dim());
    aicraft::QwenBlockConfig bc{c.hidden_size, c.intermediate_size, c.num_attention_heads,
      c.num_key_value_heads, c.rms_norm_eps, c.rope_theta};
    aicraft::QwenBlockExecutor block32(bc); aicraft::QwenBlockExecutorFp16 block16(bc);
    if (block32.decode(fp32.data(), w32.view(), cache32.key(0), cache32.value(0), 0) != 0 ||
        block16.decode(reinterpret_cast<__half*>(fp16.data()), w16.view(), cache16.key(0), cache16.value(0), 0) != 0 ||
        cudaDeviceSynchronize() != cudaSuccess) return 2;
    auto actual32 = fp32.download(); auto raw16 = fp16.download();
    double max_error = 0.0, mean_error = 0.0;
    for (size_t n = 0; n < actual32.size(); ++n) {
      float value16 = __half2float(*reinterpret_cast<const __half*>(&raw16[n]));
      double error = std::abs(static_cast<double>(actual32[n]) - value16);
      max_error = std::max(max_error, error); mean_error += error;
    }
    mean_error /= actual32.size();
    std::cout << "qwen_fp16_error=OK layer=0 max_abs_error=" << max_error
              << " mean_abs_error=" << mean_error << " hidden=" << actual32.size() << '\n';
  } catch (const std::exception& e) { std::cerr << "fp16 error test failed: " << e.what() << '\n'; return 3; }
  return 0;
}
