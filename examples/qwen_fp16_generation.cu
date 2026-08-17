#include "aicraft/cuda_ops.h"
#include "aicraft/cuda_tensor.h"
#include "aicraft/model_config.h"
#include "aicraft/qwen_block_fp16.h"
#include "aicraft/qwen_device_weights_fp16.h"
#include "aicraft/qwen_kv_cache_fp16.h"
#include "aicraft/qwen_tokenizer.h"
#include "aicraft/safetensors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2 || argc > 15) { std::cerr << "usage: aicraft_qwen_fp16_generation <model-dir> [max-new] [prompt] [temperature] [top-k] [top-p] [repetition-penalty] [frequency-penalty] [presence-penalty] [seed] [stop ...]\n"; return 1; }
  try {
    std::filesystem::path model(argv[1]); auto c = aicraft::load_qwen_config((model / "config.json").string());
    auto index = aicraft::SafeTensorIndex::open((model / "model.safetensors").string());
    const int max_new = argc >= 3 ? std::max(1, std::stoi(argv[2])) : 8;
    const float temperature = argc >= 5 ? std::stof(argv[4]) : 0.0f;
    const int top_k = argc >= 6 ? std::max(0, std::stoi(argv[5])) : 0;
    const float top_p = argc >= 7 ? std::stof(argv[6]) : 1.0f;
    const float repetition_penalty = argc >= 8 ? std::stof(argv[7]) : 1.0f;
    const float frequency_penalty = argc >= 9 ? std::stof(argv[8]) : 0.0f;
    const float presence_penalty = argc >= 10 ? std::stof(argv[9]) : 0.0f;
    const uint64_t seed = argc >= 11 ? std::stoull(argv[10]) : 0;
    if (!std::isfinite(temperature) || temperature < 0 || !std::isfinite(top_p) || top_p <= 0 || top_p > 1 ||
        !std::isfinite(repetition_penalty) || repetition_penalty <= 0 || !std::isfinite(frequency_penalty) || !std::isfinite(presence_penalty))
      throw std::invalid_argument("invalid sampling parameters");
    auto embedding = index.read_f32("model.embed_tokens.weight");
    auto tokenizer = aicraft::QwenTokenizer::load((model / "vocab.json").string(), (model / "merges.txt").string());
    std::vector<int32_t> prompt = argc >= 4 ? tokenizer.encode(argv[3]) : std::vector<int32_t>{151643};
    std::vector<std::vector<int32_t>> stop_tokens;
    for(int i=11;i<argc;++i){auto encoded=tokenizer.encode(argv[i]);if(!encoded.empty())stop_tokens.emplace_back(encoded.begin(),encoded.end());}
    if (prompt.empty()) prompt.push_back(151643);
    if (int64_t(prompt.size()) + max_new > c.max_position_embeddings) throw std::invalid_argument("request exceeds context length");
    aicraft::QwenBlockConfig bc{c.hidden_size,c.intermediate_size,c.num_attention_heads,c.num_key_value_heads,c.rms_norm_eps,c.rope_theta};
    std::vector<aicraft::QwenLayerDeviceWeightsFp16> weights; std::vector<aicraft::QwenBlockExecutorFp16> blocks;
    for (int layer=0; layer<c.num_hidden_layers; ++layer) { weights.push_back(aicraft::QwenLayerDeviceWeightsFp16::load(index,layer)); blocks.emplace_back(bc); }
    aicraft::QwenKvCacheFp16 cache(c.num_hidden_layers, int(prompt.size()) + max_new, c.num_key_value_heads, c.head_dim());
    auto norm = aicraft::CudaHalfTensor::upload_f32(index.read_f32("model.norm.weight"));
    auto lm_head = aicraft::CudaHalfTensor::upload_f32(embedding);
    auto hidden = aicraft::CudaHalfTensor::allocate(c.hidden_size);
    auto normalized = aicraft::CudaHalfTensor::allocate(c.hidden_size);
    auto logits = aicraft::CudaHalfTensor::allocate(c.vocab_size);
    auto argmax_result = aicraft::CudaTensor::allocate(1);
    const int sample_k = top_k > 0 ? std::min(top_k, c.vocab_size) : 0;
    auto sampling_values = aicraft::CudaTensor::allocate(c.vocab_size);
    auto sampling_indices = aicraft::CudaTensor::allocate(c.vocab_size);
    auto penalty_counts = aicraft::CudaTensor::allocate(c.vocab_size);
    auto history_device = aicraft::CudaTensor::allocate(prompt.size() + max_new);
    auto forward = [&](int32_t id, int pos) {
      if (id < 0 || id >= c.vocab_size) throw std::invalid_argument("token outside vocabulary");
      std::vector<float> input(c.hidden_size); std::copy_n(embedding.data()+size_t(id)*c.hidden_size,c.hidden_size,input.data());
      hidden = aicraft::CudaHalfTensor::upload_f32(input);
      for (int l=0;l<c.num_hidden_layers;++l) if (blocks[l].decode(reinterpret_cast<__half*>(hidden.data()),weights[l].view(),cache.key(l),cache.value(l),pos)) throw std::runtime_error("FP16 block failed at layer "+std::to_string(l));
      if (aicraft_launch_rmsnorm_fp16(reinterpret_cast<const __half*>(hidden.data()),reinterpret_cast<const __half*>(norm.data()),reinterpret_cast<__half*>(normalized.data()),c.hidden_size,c.rms_norm_eps,nullptr)!=cudaSuccess ||
          aicraft_launch_linear_fp16(reinterpret_cast<const __half*>(normalized.data()),reinterpret_cast<const __half*>(lm_head.data()),reinterpret_cast<__half*>(logits.data()),1,c.hidden_size,c.vocab_size,nullptr)!=cudaSuccess || cudaDeviceSynchronize()!=cudaSuccess) throw std::runtime_error("FP16 logits failed");
    };
    uint64_t sample_step = 0;
    std::vector<int32_t> history = prompt;
    auto choose = [&]() {
      if (cudaMemcpy(history_device.data(), history.data(), history.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
          aicraft_launch_apply_penalties_fp16_with_counts(reinterpret_cast<__half*>(logits.data()), c.vocab_size,
            reinterpret_cast<const int*>(history_device.data()), int(history.size()), repetition_penalty,
            frequency_penalty, presence_penalty, reinterpret_cast<int*>(penalty_counts.data()), nullptr) != cudaSuccess) throw std::runtime_error("FP16 logits penalty failed");
      if (temperature <= 0) {
        int32_t id = 0;
        if (aicraft_launch_argmax_fp16(reinterpret_cast<const __half*>(logits.data()), c.vocab_size,
              reinterpret_cast<int*>(argmax_result.data()), nullptr) != cudaSuccess ||
            cudaMemcpy(&id, argmax_result.data(), sizeof(id), cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("FP16 argmax failed");
        return id;
      }
      int32_t id = 0;
      if (aicraft_launch_sample_logits_fp16(reinterpret_cast<const __half*>(logits.data()), c.vocab_size,
            temperature, sample_k, top_p, seed + sample_step++, sampling_values.data(),
            reinterpret_cast<int*>(sampling_indices.data()), reinterpret_cast<int*>(argmax_result.data()), nullptr) != cudaSuccess ||
          cudaMemcpy(&id, argmax_result.data(), sizeof(id), cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("FP16 parallel sample failed");
      return id;
    };
    if (prompt.size() > 1) {
      std::vector<float> prompt_input(size_t(prompt.size()) * c.hidden_size);
      for (size_t p = 0; p < prompt.size(); ++p)
        std::copy_n(embedding.data() + size_t(prompt[p]) * c.hidden_size, c.hidden_size,
                    prompt_input.data() + p * c.hidden_size);
      auto prompt_hidden = aicraft::CudaHalfTensor::upload_f32(prompt_input);
      for (int l = 0; l < c.num_hidden_layers; ++l)
        if (blocks[l].prefill(reinterpret_cast<__half*>(prompt_hidden.data()), int(prompt.size()), weights[l].view(),
              cache.key(l), cache.value(l), 0) != 0) throw std::runtime_error("FP16 prefill failed at layer " + std::to_string(l));
      if (cudaMemcpy(hidden.data(), prompt_hidden.data() + (prompt.size() - 1) * c.hidden_size,
            size_t(c.hidden_size) * sizeof(uint16_t), cudaMemcpyDeviceToDevice) != cudaSuccess) throw std::runtime_error("last prompt hidden copy failed");
      if (aicraft_launch_rmsnorm_fp16(reinterpret_cast<const __half*>(hidden.data()),reinterpret_cast<const __half*>(norm.data()),reinterpret_cast<__half*>(normalized.data()),c.hidden_size,c.rms_norm_eps,nullptr)!=cudaSuccess ||
          aicraft_launch_linear_fp16(reinterpret_cast<const __half*>(normalized.data()),reinterpret_cast<const __half*>(lm_head.data()),reinterpret_cast<__half*>(logits.data()),1,c.hidden_size,c.vocab_size,nullptr)!=cudaSuccess || cudaDeviceSynchronize()!=cudaSuccess) throw std::runtime_error("FP16 prompt logits failed");
    } else forward(prompt[0], 0);
    std::vector<int32_t> generated; int32_t token=choose();
    auto stopped=[&](){for(const auto& sequence:stop_tokens)if(sequence.size()<=generated.size()&&std::equal(sequence.rbegin(),sequence.rend(),generated.rbegin()))return true;return false;};
    std::string finish_reason="length";
    for(int step=0;step<max_new;++step){generated.push_back(token);history.push_back(token); if(token==151645||stopped()){finish_reason="stop";break;} forward(token,int(prompt.size())+step); token=choose();}
    std::cout<<"qwen_fp16_generation=OK layers="<<c.num_hidden_layers<<" prompt_tokens="<<prompt.size()<<" temperature="<<temperature<<" top_k="<<top_k<<" top_p="<<top_p<<" finish_reason="<<finish_reason<<" tokens=";
    for(size_t i=0;i<generated.size();++i)std::cout<<generated[i]<<(i+1==generated.size()?'\n':' ');
    std::cout<<"text="<<tokenizer.decode(generated)<<'\n';
  } catch(const std::exception& e) { std::cerr<<"FP16 generation failed: "<<e.what()<<'\n'; return 2; }
  return 0;
}
