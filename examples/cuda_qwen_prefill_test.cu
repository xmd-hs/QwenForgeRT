#include "aicraft/qwen_block.h"
#include "aicraft/model_config.h"
#include "aicraft/qwen_device_weights.h"
#include "aicraft/qwen_kv_cache.h"
#include "aicraft/safetensors.h"
#include "aicraft/cuda_tensor.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <vector>

// Integration is exercised by qwen_next_token with a real model. This target
// keeps a stable executable name for CI once model fixtures are provisioned.
int main(int argc, char** argv) {
  if (argc != 2) { std::cerr << "usage: aicraft_cuda_qwen_prefill_test <model-directory>\n"; return 1; }
  try {
    const std::filesystem::path model(argv[1]);
    const auto config = aicraft::load_qwen_config((model / "config.json").string());
    const auto index = aicraft::SafeTensorIndex::open((model / "model.safetensors").string());
    const auto table = index.read_f32("model.embed_tokens.weight");
    const int tokens = 2;
    const int hidden = config.hidden_size;
    const int ids[tokens] = {151643, 9707};
    std::vector<float> host(static_cast<size_t>(tokens) * hidden);
    for (int token = 0; token < tokens; ++token)
      std::copy_n(table.data() + static_cast<size_t>(ids[token]) * hidden, hidden, host.data() + static_cast<size_t>(token) * hidden);
    auto activations = aicraft::CudaTensor::upload(host);
    aicraft::QwenKvCache cache(config.num_hidden_layers, tokens, config.num_key_value_heads, config.head_dim());
    aicraft::QwenKvCache decode_cache(config.num_hidden_layers, tokens, config.num_key_value_heads, config.head_dim());
    const auto weights = aicraft::QwenLayerDeviceWeights::load(index, 0);
    aicraft::QwenBlockExecutor block({config.hidden_size, config.intermediate_size, config.num_attention_heads,
                                      config.num_key_value_heads, config.rms_norm_eps, config.rope_theta});
    if (block.prefill(activations.data(), tokens, weights.view(), cache.key(0), cache.value(0)) != 0 ||
        cudaDeviceSynchronize() != cudaSuccess) return 2;
    const auto output = activations.download();
    for (float value : output) if (!std::isfinite(value)) return 3;
    aicraft::QwenBlockExecutor decode_block({config.hidden_size, config.intermediate_size, config.num_attention_heads,
                                             config.num_key_value_heads, config.rms_norm_eps, config.rope_theta});
    std::vector<float> decoded(host.size());
    for (int token = 0; token < tokens; ++token) {
      auto one = aicraft::CudaTensor::upload(host.data() + static_cast<size_t>(token) * hidden, hidden);
      if (decode_block.decode(one.data(), weights.view(), decode_cache.key(0), decode_cache.value(0), token) != 0 ||
          cudaDeviceSynchronize() != cudaSuccess) return 4;
      const auto one_host = one.download();
      std::copy(one_host.begin(), one_host.end(), decoded.begin() + static_cast<size_t>(token) * hidden);
    }
    float max_error = 0.0f;
    for (size_t index = 0; index < output.size(); ++index) max_error = std::max(max_error, std::fabs(output[index] - decoded[index]));
    std::cout << "qwen_prefill=OK tokens=" << tokens << " layer=0 hidden=" << hidden
              << " max_abs_error=" << max_error << '\n';
    if (max_error > 1e-5f) return 5;
  } catch (const std::exception& error) { std::cerr << "qwen prefill failed: " << error.what() << '\n'; return 4; }
  return 0;
}
