#include "aicraft/cuda_ops.h"
#include "aicraft/model_config.h"
#include "aicraft/qwen_block.h"
#include "aicraft/qwen_device_weights.h"
#include "aicraft/qwen_kv_cache.h"
#include "aicraft/safetensors.h"
#include "aicraft/qwen_tokenizer.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <filesystem>
#include <iostream>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2 || argc > 7) {
    std::cerr << "usage: aicraft_qwen_next_token <model-directory> [max-new-tokens] [prompt] [temperature] [top-k] [seed]\n";
    return 1;
  }
  try {
    const std::filesystem::path model(argv[1]);
    const auto config = aicraft::load_qwen_config((model / "config.json").string());
    const auto index = aicraft::SafeTensorIndex::open((model / "model.safetensors").string());
    constexpr int fallback_token = 151643;  // <|endoftext|>, used only for an empty prompt.
    const int max_new_tokens = argc >= 3 ? std::max(1, std::stoi(argv[2])) : 8;
    const float temperature = argc >= 5 ? std::stof(argv[4]) : 0.0f;
    const int top_k = argc >= 6 ? std::max(0, std::stoi(argv[5])) : 0;
    const uint64_t seed = argc >= 7 ? std::stoull(argv[6]) : 0;
    if (temperature < 0.0f) throw std::invalid_argument("temperature must be non-negative");
    std::vector<float> embedding_host = index.read_f32("model.embed_tokens.weight");
    std::vector<float> hidden_host(config.hidden_size);
    auto embedding = aicraft::CudaTensor::upload(embedding_host);
    auto hidden = aicraft::CudaTensor::allocate(config.hidden_size);
    const int head_dim = config.head_dim();
    std::vector<aicraft::QwenLayerDeviceWeights> weights;
    std::vector<aicraft::QwenBlockExecutor> blocks;
    weights.reserve(config.num_hidden_layers); blocks.reserve(config.num_hidden_layers);
    for (int layer = 0; layer < config.num_hidden_layers; ++layer) {
      weights.push_back(aicraft::QwenLayerDeviceWeights::load(index, layer));
      blocks.emplace_back(aicraft::QwenBlockConfig{config.hidden_size, config.intermediate_size,
          config.num_attention_heads, config.num_key_value_heads, config.rms_norm_eps, config.rope_theta});
    }
    auto normalized = aicraft::CudaTensor::allocate(config.hidden_size);
    auto final_norm = aicraft::CudaTensor::upload(index.read_f32("model.norm.weight"));
    const auto tokenizer = aicraft::QwenTokenizer::load(
        (model / "vocab.json").string(), (model / "merges.txt").string());
    std::vector<int32_t> prompt_tokens;
    if (argc >= 4) {
      const auto encoded = tokenizer.encode(argv[3]);
      prompt_tokens.insert(prompt_tokens.end(), encoded.begin(), encoded.end());
    }
    if (prompt_tokens.empty()) prompt_tokens.push_back(fallback_token);
    if (static_cast<int64_t>(prompt_tokens.size()) + max_new_tokens > config.max_position_embeddings)
      throw std::invalid_argument("prompt plus max-new-tokens exceeds model context length");
    aicraft::QwenKvCache cache(config.num_hidden_layers,
        static_cast<int>(prompt_tokens.size()) + max_new_tokens,
        config.num_key_value_heads, head_dim);
    auto logits = aicraft::CudaTensor::allocate(config.vocab_size);
    auto argmax_result = aicraft::CudaTensor::allocate(1);
    const int sample_k = top_k > 0 ? std::min(top_k, config.vocab_size) : 0;
    auto topk_values = aicraft::CudaTensor::allocate(sample_k > 0 ? sample_k : 1);
    auto topk_indices = aicraft::CudaTensor::allocate(sample_k > 0 ? sample_k : 1);
    int token = fallback_token;
    std::vector<int32_t> generated;
    std::mt19937_64 rng(seed);
    auto choose_ranked = [&](const std::vector<float>& values, const std::vector<int32_t>& candidates) {
      const float maximum = *std::max_element(values.begin(), values.end());
      std::vector<double> weights; weights.reserve(candidates.size());
      double total = 0.0;
      for (float value : values) { const double w = std::exp((value - maximum) / temperature); weights.push_back(w); total += w; }
      std::uniform_real_distribution<double> distribution(0.0, total);
      double threshold = distribution(rng);
      for (size_t i = 0; i < weights.size(); ++i) { threshold -= weights[i]; if (threshold <= 0.0 || i + 1 == weights.size()) return candidates[i]; }
      return candidates.back();
    };
    auto choose_token = [&](const std::vector<float>& values) {
      if (temperature <= 0.0f) return static_cast<int32_t>(std::distance(values.begin(), std::max_element(values.begin(), values.end())));
      std::vector<int32_t> candidates(values.size());
      std::iota(candidates.begin(), candidates.end(), 0);
      if (top_k > 0 && top_k < static_cast<int>(candidates.size())) {
        std::partial_sort(candidates.begin(), candidates.begin() + top_k, candidates.end(),
            [&values](int32_t a, int32_t b) { return values[a] > values[b]; });
        candidates.resize(static_cast<size_t>(top_k));
      }
      std::vector<float> ranked; ranked.reserve(candidates.size());
      for (int32_t id : candidates) ranked.push_back(values[id]);
      return choose_ranked(ranked, candidates);
    };
    auto select_current = [&]() {
      if (temperature <= 0.0f) {
        int32_t result = 0;
        if (aicraft_launch_argmax(logits.data(), config.vocab_size,
                                  reinterpret_cast<int*>(argmax_result.data()), nullptr) != cudaSuccess ||
            cudaMemcpy(&result, argmax_result.data(), sizeof(result), cudaMemcpyDeviceToHost) != cudaSuccess)
          throw std::runtime_error("argmax launch failed");
        return result;
      }
      if (sample_k > 0) {
        if (aicraft_launch_topk(logits.data(), config.vocab_size, sample_k, topk_values.data(),
                                reinterpret_cast<int*>(topk_indices.data()), nullptr) != cudaSuccess)
          throw std::runtime_error("top-k launch failed");
        const auto ranked = topk_values.download();
        const auto raw_indices = topk_indices.download();
        std::vector<int32_t> indices(raw_indices.size());
        for (size_t i = 0; i < indices.size(); ++i) indices[i] = reinterpret_cast<const int*>(raw_indices.data())[i];
        return choose_ranked(ranked, indices);
      }
      return choose_token(logits.download());
    };
    auto run_token = [&](int32_t current, int position) {
      if (current < 0 || static_cast<size_t>(current) * config.hidden_size + config.hidden_size > embedding_host.size())
        throw std::runtime_error("input token outside embedding vocabulary");
      std::copy_n(embedding_host.data() + static_cast<size_t>(current) * config.hidden_size,
                  config.hidden_size, hidden_host.data());
      if (cudaMemcpy(hidden.data(), hidden_host.data(), hidden_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("hidden upload failed");
      for (int layer = 0; layer < config.num_hidden_layers; ++layer) {
        if (blocks[layer].decode(hidden.data(), weights[layer].view(), cache.key(layer), cache.value(layer), position) != 0)
          throw std::runtime_error("block decode launch failed at layer " + std::to_string(layer));
      }
      if (aicraft_launch_rmsnorm(hidden.data(), final_norm.data(), normalized.data(), config.hidden_size,
                                 config.rms_norm_eps, nullptr) != cudaSuccess ||
          aicraft_launch_linear(normalized.data(), embedding.data(), logits.data(), 1,
                                config.hidden_size, config.vocab_size, nullptr) != cudaSuccess ||
          cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("logits launch failed");
      return select_current();
    };
    if (prompt_tokens.size() > 1) {
      const int prompt_count = static_cast<int>(prompt_tokens.size());
      std::vector<float> prompt_host(static_cast<size_t>(prompt_count) * config.hidden_size);
      for (int position = 0; position < prompt_count; ++position)
        std::copy_n(embedding_host.data() + static_cast<size_t>(prompt_tokens[position]) * config.hidden_size,
                    config.hidden_size, prompt_host.data() + static_cast<size_t>(position) * config.hidden_size);
      auto prompt_hidden = aicraft::CudaTensor::upload(prompt_host);
      for (int layer = 0; layer < config.num_hidden_layers; ++layer)
        if (blocks[layer].prefill(prompt_hidden.data(), prompt_count, weights[layer].view(), cache.key(layer), cache.value(layer), 0) != 0)
          throw std::runtime_error("prompt prefill failed at layer " + std::to_string(layer));
      if (cudaMemcpy(hidden.data(), prompt_hidden.data() + static_cast<size_t>(prompt_count - 1) * config.hidden_size,
                     config.hidden_size * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess ||
          aicraft_launch_rmsnorm(hidden.data(), final_norm.data(), normalized.data(), config.hidden_size, config.rms_norm_eps, nullptr) != cudaSuccess ||
          aicraft_launch_linear(normalized.data(), embedding.data(), logits.data(), 1, config.hidden_size, config.vocab_size, nullptr) != cudaSuccess ||
          cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("prompt logits launch failed");
      token = select_current();
    } else token = run_token(prompt_tokens[0], 0);
    std::cout << "qwen_generation=OK prompt_tokens=" << prompt_tokens.size() << " temperature=" << temperature
              << " top_k=" << top_k << " tokens=";
    for (int position = 0; position < max_new_tokens; ++position) {
      generated.push_back(token);
      std::cout << token << (position + 1 == max_new_tokens ? '\n' : ' ');
      if (token == 151645) break; // Qwen EOS.
      token = run_token(token, static_cast<int>(prompt_tokens.size()) + position);
    }
    std::cout << "layers=" << config.num_hidden_layers << " max_new_tokens=" << max_new_tokens
              << " text=" << tokenizer.decode(generated) << '\n';
  } catch (const std::exception& error) {
    std::cerr << "next token failed: " << error.what() << '\n';
    return 2;
  }
  return 0;
}
