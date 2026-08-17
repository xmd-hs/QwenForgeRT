#include "aicraft/model_config.h"
#include "aicraft/qwen_block.h"
#include "aicraft/qwen_device_weights.h"
#include "aicraft/qwen_kv_cache.h"
#include "aicraft/safetensors.h"

#include <cuda_runtime.h>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  try {
    const std::filesystem::path model(argv[1]);
    const auto config = aicraft::load_qwen_config((model / "config.json").string());
    const auto index = aicraft::SafeTensorIndex::open((model / "model.safetensors").string());
    const auto embedding_table = index.read_f32("model.embed_tokens.weight");
    constexpr int token_id = 151643;  // Qwen BOS token.
    std::vector<float> hidden(config.hidden_size);
    std::copy_n(embedding_table.data() + static_cast<size_t>(token_id) * config.hidden_size,
                config.hidden_size, hidden.data());
    auto hidden_device = aicraft::CudaTensor::upload(hidden);
    const auto weights = aicraft::QwenLayerDeviceWeights::load(index, 0);
    const int head_dim = config.head_dim();
    aicraft::QwenKvCache cache(config.num_hidden_layers, 1, config.num_key_value_heads, head_dim);
    aicraft::QwenBlockExecutor block({config.hidden_size, config.intermediate_size,
                                      config.num_attention_heads, config.num_key_value_heads,
                                      config.rms_norm_eps, config.rope_theta});
    if (block.decode(hidden_device.data(), weights.view(), cache.key(0), cache.value(0), 0) != 0 ||
        cudaDeviceSynchronize() != cudaSuccess) return 2;
    const auto result = hidden_device.download();
    for (float value : result) if (!std::isfinite(value)) return 3;
    std::cout << "qwen_layer_decode=OK layer=0 token=" << token_id
              << " hidden=" << result.size() << '\n';
  } catch (const std::exception& error) {
    std::cerr << "layer decode failed: " << error.what() << '\n';
    return 4;
  }
  return 0;
}
