#include "aicraft/cuda_ops.h"
#include "aicraft/cuda_tensor.h"
#include "aicraft/model_config.h"
#include "aicraft/phase_scheduler.h"
#include "aicraft/qwen_block_fp16.h"
#include "aicraft/qwen_device_weights_fp16.h"
#include "aicraft/qwen_kv_cache_fp16.h"
#include "aicraft/paged_kv_cache_fp16.h"
#include "aicraft/qwen_tensor_parallel_block_fp16.h"
#include "aicraft/qwen_tensor_parallel_weights_fp16.h"
#include "aicraft/tensor_parallel.h"
#include "aicraft/qwen_tokenizer.h"
#include "aicraft/safetensors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cmath>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <list>
#include <vector>

namespace {
std::vector<std::string> split(const std::string& value, char delimiter) {
  std::vector<std::string> parts; std::stringstream stream(value); std::string part;
  while (std::getline(stream, part, delimiter)) parts.push_back(part);
  if (!value.empty() && value.back() == delimiter) parts.emplace_back();
  return parts;
}
int hex_digit(char value) {
  if (value >= '0' && value <= '9') return value - '0';
  if (value >= 'a' && value <= 'f') return value - 'a' + 10;
  if (value >= 'A' && value <= 'F') return value - 'A' + 10;
  throw std::invalid_argument("invalid hex input");
}
std::string hex_decode(const std::string& value) {
  if (value.size() % 2) throw std::invalid_argument("hex input has odd length");
  std::string result; result.reserve(value.size() / 2);
  for (size_t i = 0; i < value.size(); i += 2) result.push_back(char((hex_digit(value[i]) << 4) | hex_digit(value[i + 1])));
  return result;
}
std::string hex_encode(const std::string& value) {
  static constexpr char digits[] = "0123456789abcdef"; std::string result; result.reserve(value.size() * 2);
  for (unsigned char byte : value) { result.push_back(digits[byte >> 4]); result.push_back(digits[byte & 15]); }
  return result;
}
struct Result { int prompt_tokens; int prefix_tokens; std::vector<int32_t> tokens; std::string finish_reason; std::string text; };

std::vector<int> validate_tensor_parallel_devices(std::vector<int> devices) {
  if (devices.size() < 2) throw std::invalid_argument("tensor-parallel engine requires at least two devices");
  int available = 0;
  if (cudaGetDeviceCount(&available) != cudaSuccess) throw std::runtime_error("unable to query CUDA device count for tensor parallel");
  for (size_t index = 0; index < devices.size(); ++index) {
    if (devices[index] < 0 || devices[index] >= available ||
        std::find(devices.begin(), devices.begin() + index, devices[index]) != devices.begin() + index)
      throw std::invalid_argument("tensor-parallel device IDs must be unique available CUDA devices");
  }
  return devices;
}

class PrefixCache {
 public:
  PrefixCache(std::shared_ptr<aicraft::PagedKvPoolFp16> pool,size_t capacity):pool_(std::move(pool)),capacity_(capacity){}
  ~PrefixCache(){clear();}
  int apply(const std::vector<int32_t>& prompt,aicraft::PagedKvCacheFp16& cache){
    std::lock_guard<std::mutex> lock(mutex_);Entry* best=nullptr;
    for(auto& item:entries_)if(item.tokens.size()<prompt.size()&&(!best||item.tokens.size()>best->tokens.size())&&std::equal(item.tokens.begin(),item.tokens.end(),prompt.begin()))best=&item;
    if(!best){++misses_;return 0;}if(cache.attach_prefix(best->pages))return 0;best->stamp=++clock_;++hits_;reused_+=best->tokens.size();return int(best->tokens.size());
  }
  void store(const std::vector<int32_t>& prompt,const aicraft::PagedKvCacheFp16& cache){
    int page_tokens=pool_->page_tokens();std::lock_guard<std::mutex> lock(mutex_);
    for(int tokens=page_tokens;tokens<=int(prompt.size());tokens+=page_tokens){std::vector<int32_t> key(prompt.begin(),prompt.begin()+tokens);bool exists=false;
      for(auto& entry:entries_)if(entry.tokens==key){entry.stamp=++clock_;exists=true;break;}if(exists)continue;
      auto pages=cache.page_ids(tokens/page_tokens);if(int(pages.size())!=tokens/page_tokens)continue;for(int page:pages)pool_->retain(page);
      entries_.push_back({std::move(key),std::move(pages),++clock_});while(entries_.size()>capacity_)evict_one();}
  }
 private:
  struct Entry{std::vector<int32_t>tokens;std::vector<int>pages;uint64_t stamp;};
  void evict_one(){auto oldest=std::min_element(entries_.begin(),entries_.end(),[](const Entry&a,const Entry&b){return a.stamp<b.stamp;});for(int page:oldest->pages)pool_->release(page);entries_.erase(oldest);}
  void clear(){std::lock_guard<std::mutex> lock(mutex_);for(auto&entry:entries_)for(int page:entry.pages)pool_->release(page);entries_.clear();}
  std::shared_ptr<aicraft::PagedKvPoolFp16> pool_;size_t capacity_;std::mutex mutex_;std::vector<Entry>entries_;uint64_t clock_=0,hits_=0,misses_=0,reused_=0;
};

class DecodeBatcher {
 public:
  DecodeBatcher(aicraft::QwenBlockConfig config,const std::vector<aicraft::QwenLayerDeviceWeightsFp16>*weights,aicraft::InferencePhaseScheduler*phase_scheduler,int max_batch=8)
      :config_(config),weights_(weights),phase_scheduler_(phase_scheduler),max_batch_(max_batch),worker_(&DecodeBatcher::run,this){
    blocks_.reserve(weights_->size());for(size_t i=0;i<weights_->size();++i)blocks_.emplace_back(config_);
  }
  ~DecodeBatcher(){{std::lock_guard<std::mutex>lock(mutex_);stopping_=true;}ready_.notify_all();if(worker_.joinable())worker_.join();}
  int decode(__half*hidden,aicraft::PagedKvCacheFp16*cache,int position){auto item=std::make_shared<Item>();item->hidden=hidden;item->cache=cache;item->position=position;
    {std::lock_guard<std::mutex>lock(mutex_);queue_.push_back(item);}ready_.notify_one();std::unique_lock<std::mutex>lock(item->mutex);item->done.wait(lock,[&]{return item->finished;});return item->status;}
  void stats(uint64_t&batches,uint64_t&sequences,int&maximum)const{std::lock_guard<std::mutex>lock(mutex_);batches=batches_;sequences=sequences_;maximum=max_observed_;}
 private:
  struct Item{__half*hidden=nullptr;aicraft::PagedKvCacheFp16*cache=nullptr;int position=0,status=0;bool finished=false;std::mutex mutex;std::condition_variable done;};
  void finish(const std::vector<std::shared_ptr<Item>>&items,int status){for(auto&item:items){{std::lock_guard<std::mutex>lock(item->mutex);item->status=status;item->finished=true;}item->done.notify_one();}}
  void run(){for(;;){std::vector<std::shared_ptr<Item>>items;{std::unique_lock<std::mutex>lock(mutex_);ready_.wait(lock,[&]{return stopping_||!queue_.empty();});if(stopping_&&queue_.empty())return;
      auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(2);while(queue_.size()<size_t(max_batch_)&&!stopping_)if(ready_.wait_until(lock,deadline)==std::cv_status::timeout)break;
      while(!queue_.empty()&&items.size()<size_t(max_batch_)){items.push_back(queue_.front());queue_.pop_front();}++batches_;sequences_+=items.size();max_observed_=std::max(max_observed_,int(items.size()));}
    int scheduled=phase_scheduler_->run(aicraft::InferencePhase::Decode,[&](){try{auto joined=aicraft::CudaHalfTensor::allocate(items.size()*size_t(config_.hidden_size));std::vector<aicraft::PagedKvCacheFp16*>caches;std::vector<int>positions;caches.reserve(items.size());positions.reserve(items.size());
      for(size_t i=0;i<items.size();++i){if(cudaMemcpy(joined.data()+i*size_t(config_.hidden_size),items[i]->hidden,size_t(config_.hidden_size)*sizeof(uint16_t),cudaMemcpyDeviceToDevice)!=cudaSuccess)throw std::runtime_error("batch hidden pack failed");caches.push_back(items[i]->cache);positions.push_back(items[i]->position);}
      aicraft::QwenBatchDecodeMetadataFp16 metadata;if(metadata.prepare(caches,positions))throw std::runtime_error("batch metadata preparation failed");
      for(size_t layer=0;layer<weights_->size();++layer)if(blocks_[layer].decode_batch(reinterpret_cast<__half*>(joined.data()),(*weights_)[layer].view(),int(layer),metadata))throw std::runtime_error("batch layer failed");
      for(size_t i=0;i<items.size();++i)if(cudaMemcpy(items[i]->hidden,joined.data()+i*size_t(config_.hidden_size),size_t(config_.hidden_size)*sizeof(uint16_t),cudaMemcpyDeviceToDevice)!=cudaSuccess)throw std::runtime_error("batch hidden unpack failed");
      return 0;}catch(...){return 1;}});finish(items,scheduled==0?0:2);}}
  aicraft::QwenBlockConfig config_;const std::vector<aicraft::QwenLayerDeviceWeightsFp16>*weights_;aicraft::InferencePhaseScheduler*phase_scheduler_;int max_batch_;std::vector<aicraft::QwenBlockExecutorFp16>blocks_;mutable std::mutex mutex_;std::condition_variable ready_;std::deque<std::shared_ptr<Item>>queue_;bool stopping_=false;std::thread worker_;uint64_t batches_=0,sequences_=0;int max_observed_=0;
};

class Engine {
 public:
  explicit Engine(const std::filesystem::path& model)
      : config_(aicraft::load_qwen_config((model / "config.json").string())),
        index_(aicraft::SafeTensorIndex::open((model / "model.safetensors").string())),
        embedding_(index_.read_f32("model.embed_tokens.weight")),
        tokenizer_(aicraft::QwenTokenizer::load((model / "vocab.json").string(), (model / "merges.txt").string())),
        norm_(aicraft::CudaHalfTensor::upload_f32(index_.read_f32("model.norm.weight"))),
        lm_head_(aicraft::CudaHalfTensor::upload_f32(embedding_)) {
    aicraft::QwenBlockConfig block_config{config_.hidden_size, config_.intermediate_size, config_.num_attention_heads,
      config_.num_key_value_heads, config_.rms_norm_eps, config_.rope_theta};
    block_config_ = block_config; weights_.reserve(config_.num_hidden_layers);
    for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
      weights_.push_back(aicraft::QwenLayerDeviceWeightsFp16::load(index_, layer));
    }
    kv_pool_ = std::make_shared<aicraft::PagedKvPoolFp16>(config_.num_hidden_layers, 512, 16,
      config_.num_key_value_heads, config_.head_dim());
    prefix_cache_ = std::make_unique<PrefixCache>(kv_pool_,64);
    phase_scheduler_ = std::make_unique<aicraft::InferencePhaseScheduler>(64,8,8);
    decode_batcher_ = std::make_unique<DecodeBatcher>(block_config_,&weights_,phase_scheduler_.get(),8);
  }

  Result generate(const std::string& prompt_text, int max_new, float temperature, int top_k, float top_p,
                  float repetition_penalty, float frequency_penalty, float presence_penalty, uint64_t seed,
                  const std::vector<std::string>& stops, const std::atomic<bool>* cancelled = nullptr) {
    if (max_new < 1 || !std::isfinite(temperature) || temperature < 0 || top_k < 0 || !std::isfinite(top_p) || top_p <= 0 || top_p > 1 ||
        !std::isfinite(repetition_penalty) || repetition_penalty <= 0 || !std::isfinite(frequency_penalty) || !std::isfinite(presence_penalty))
      throw std::invalid_argument("invalid generation parameters");
    std::vector<int32_t> prompt = tokenizer_.encode(prompt_text); if (prompt.empty()) prompt.push_back(151643);
    if (int64_t(prompt.size()) + max_new > config_.max_position_embeddings) throw std::invalid_argument("request exceeds context length");
    std::vector<std::vector<int32_t>> stop_tokens;
    for (const auto& stop : stops) { auto encoded = tokenizer_.encode(stop); if (!encoded.empty()) stop_tokens.emplace_back(encoded.begin(), encoded.end()); }
    aicraft::PagedKvCacheFp16 cache(kv_pool_, int(prompt.size()) + max_new);
    const int prefix_tokens=prefix_cache_->apply(prompt,cache);
    std::vector<aicraft::QwenBlockExecutorFp16> blocks; blocks.reserve(config_.num_hidden_layers);
    for (int layer = 0; layer < config_.num_hidden_layers; ++layer) blocks.emplace_back(block_config_);
    auto hidden = aicraft::CudaHalfTensor::allocate(config_.hidden_size);
    auto normalized = aicraft::CudaHalfTensor::allocate(config_.hidden_size);
    auto logits = aicraft::CudaHalfTensor::allocate(config_.vocab_size);
    auto sample_result = aicraft::CudaTensor::allocate(1);
    const int sample_k = top_k > 0 ? std::min(top_k, config_.vocab_size) : 0;
    auto sampling_values = aicraft::CudaTensor::allocate(config_.vocab_size);
    auto sampling_indices = aicraft::CudaTensor::allocate(config_.vocab_size);
    auto penalty_counts = aicraft::CudaTensor::allocate(config_.vocab_size);
    auto history_device = aicraft::CudaTensor::allocate(prompt.size() + max_new);
    auto logits_from_hidden = [&]() {
      if (aicraft_launch_rmsnorm_fp16(reinterpret_cast<const __half*>(hidden.data()), reinterpret_cast<const __half*>(norm_.data()),
            reinterpret_cast<__half*>(normalized.data()), config_.hidden_size, config_.rms_norm_eps, nullptr) != cudaSuccess ||
          aicraft_launch_linear_fp16(reinterpret_cast<const __half*>(normalized.data()), reinterpret_cast<const __half*>(lm_head_.data()),
            reinterpret_cast<__half*>(logits.data()), 1, config_.hidden_size, config_.vocab_size, nullptr) != cudaSuccess ||
          cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("FP16 logits failed");
    };
    auto forward = [&](int32_t id, int position) {
      if (id < 0 || id >= config_.vocab_size) throw std::invalid_argument("token outside vocabulary");
      std::vector<float> input(config_.hidden_size); std::copy_n(embedding_.data() + size_t(id) * config_.hidden_size, config_.hidden_size, input.data());
      hidden = aicraft::CudaHalfTensor::upload_f32(input);
      if(decode_batcher_->decode(reinterpret_cast<__half*>(hidden.data()),&cache,position))throw std::runtime_error("FP16 batched decode failed");
      logits_from_hidden();
    };
    uint64_t sample_step = 0;
    std::vector<int32_t> history = prompt;
    auto choose = [&]() {
      int32_t id = 0;
      if (cudaMemcpy(history_device.data(), history.data(), history.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
          aicraft_launch_apply_penalties_fp16_with_counts(reinterpret_cast<__half*>(logits.data()), config_.vocab_size,
            reinterpret_cast<const int*>(history_device.data()), int(history.size()), repetition_penalty,
            frequency_penalty, presence_penalty, reinterpret_cast<int*>(penalty_counts.data()), nullptr) != cudaSuccess) throw std::runtime_error("FP16 logits penalty failed");
      if (temperature <= 0) {
        if (aicraft_launch_argmax_fp16(reinterpret_cast<const __half*>(logits.data()), config_.vocab_size,
              reinterpret_cast<int*>(sample_result.data()), nullptr) != cudaSuccess) throw std::runtime_error("FP16 argmax failed");
      } else if (aicraft_launch_sample_logits_fp16(reinterpret_cast<const __half*>(logits.data()), config_.vocab_size,
            temperature, sample_k, top_p, seed + sample_step++, sampling_values.data(),
            reinterpret_cast<int*>(sampling_indices.data()), reinterpret_cast<int*>(sample_result.data()), nullptr) != cudaSuccess)
        throw std::runtime_error("FP16 parallel sample failed");
      if (cudaMemcpy(&id, sample_result.data(), sizeof(id), cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("FP16 sample copy failed");
      return id;
    };
    {
      const int suffix_tokens=int(prompt.size())-prefix_tokens;
      std::vector<float> input(size_t(suffix_tokens)*config_.hidden_size);
      for(int suffix=0;suffix<suffix_tokens;++suffix){size_t position=size_t(prefix_tokens+suffix);
        std::copy_n(embedding_.data() + size_t(prompt[position]) * config_.hidden_size, config_.hidden_size,
                    input.data() + size_t(suffix)*config_.hidden_size);}
      auto prompt_hidden = aicraft::CudaHalfTensor::upload_f32(input);
      for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
        int status=phase_scheduler_->run(aicraft::InferencePhase::Prefill,[&,layer]{return blocks[layer].prefill(reinterpret_cast<__half*>(prompt_hidden.data()),suffix_tokens,weights_[layer].view(),cache,layer,prefix_tokens);},cancelled);
        if(status==3)throw std::runtime_error("request cancelled");if(status==2)throw std::runtime_error("prefill queue backpressure");if(status)throw std::runtime_error("FP16 paged prefill failed at layer "+std::to_string(layer));
      }
      if (cudaMemcpy(hidden.data(), prompt_hidden.data() + size_t(suffix_tokens-1)*config_.hidden_size,
            size_t(config_.hidden_size) * sizeof(uint16_t), cudaMemcpyDeviceToDevice) != cudaSuccess) throw std::runtime_error("last prompt hidden copy failed");
      logits_from_hidden();
    }
    prefix_cache_->store(prompt,cache);
    std::vector<int32_t> generated; int32_t token = choose(); std::string reason = "length";
    auto stopped = [&]() { for (const auto& sequence : stop_tokens) if (sequence.size() <= generated.size() &&
      std::equal(sequence.rbegin(), sequence.rend(), generated.rbegin())) return true; return false; };
    for (int step = 0; step < max_new; ++step) {
      if (cancelled && cancelled->load()) throw std::runtime_error("request cancelled");
      generated.push_back(token); history.push_back(token); if (token == 151645 || stopped()) { reason = "stop"; break; }
      forward(token, int(prompt.size()) + step); token = choose();
    }
    return {int(prompt.size()),prefix_tokens,generated,reason,tokenizer_.decode(generated)};
  }
  void batch_stats(uint64_t&batches,uint64_t&sequences,int&maximum)const{decode_batcher_->stats(batches,sequences,maximum);}
  aicraft::PhaseSchedulerStats phase_stats()const{return phase_scheduler_->stats();}
 private:
  aicraft::QwenModelConfig config_; aicraft::SafeTensorIndex index_; std::vector<float> embedding_; aicraft::QwenTokenizer tokenizer_;
  aicraft::QwenBlockConfig block_config_{};
  aicraft::CudaHalfTensor norm_, lm_head_; std::vector<aicraft::QwenLayerDeviceWeightsFp16> weights_;
  std::shared_ptr<aicraft::PagedKvPoolFp16> kv_pool_;
  std::unique_ptr<PrefixCache> prefix_cache_;
  std::unique_ptr<aicraft::InferencePhaseScheduler> phase_scheduler_;
  std::unique_ptr<DecodeBatcher> decode_batcher_;
};

// Tensor-parallel requests use replicated hidden states and rank-local weights
// and KV caches. The single-card Engine retains the paged-cache/batching path.
class TensorParallelEngine {
 public:
  TensorParallelEngine(const std::filesystem::path& model, std::vector<int> devices)
      : devices_(validate_tensor_parallel_devices(std::move(devices))),
        config_(aicraft::load_qwen_config((model / "config.json").string())),
        index_(aicraft::SafeTensorIndex::open((model / "model.safetensors").string())),
        embedding_(index_.read_f32("model.embed_tokens.weight")),
        tokenizer_(aicraft::QwenTokenizer::load((model / "vocab.json").string(), (model / "merges.txt").string())) {
    aicraft::QwenBlockConfig config{config_.hidden_size, config_.intermediate_size,
      config_.num_attention_heads, config_.num_key_value_heads, config_.rms_norm_eps, config_.rope_theta};
    block_config_ = config;
    std::vector<int32_t> rank_devices(devices_.begin(), devices_.end());
    plan_ = aicraft::TensorParallelPlan::create({static_cast<int32_t>(devices_.size()), rank_devices,
      config_.num_attention_heads, config_.num_key_value_heads, config_.intermediate_size});
    weights_.reserve(devices_.size());
    for (size_t rank = 0; rank < devices_.size(); ++rank) {
      check(cudaSetDevice(devices_[rank]), "select tensor-parallel weight device");
      weights_.emplace_back(); weights_.back().reserve(config_.num_hidden_layers);
      for (int layer = 0; layer < config_.num_hidden_layers; ++layer)
        weights_.back().push_back(aicraft::QwenTensorParallelLayerWeightsFp16::load(index_, layer, block_config_, plan_.shard(static_cast<int32_t>(rank))));
    }
    blocks_.reserve(config_.num_hidden_layers);
    for (int layer = 0; layer < config_.num_hidden_layers; ++layer)
      blocks_.push_back(std::make_unique<aicraft::QwenTensorParallelBlockExecutorFp16>(block_config_, plan_));
    check(cudaSetDevice(devices_.front()), "select tensor-parallel sampling device");
    norm_ = aicraft::CudaHalfTensor::upload_f32(index_.read_f32("model.norm.weight"));
    lm_head_ = aicraft::CudaHalfTensor::upload_f32(embedding_);
  }

  Result generate(const std::string& prompt_text, int max_new, float temperature, int top_k, float top_p,
                  float repetition_penalty, float frequency_penalty, float presence_penalty, uint64_t seed,
                  const std::vector<std::string>& stops, const std::atomic<bool>* cancelled = nullptr) {
    std::lock_guard<std::mutex> request_lock(request_mutex_);
    if (max_new < 1 || !std::isfinite(temperature) || temperature < 0 || top_k < 0 || !std::isfinite(top_p) || top_p <= 0 || top_p > 1 ||
        !std::isfinite(repetition_penalty) || repetition_penalty <= 0 || !std::isfinite(frequency_penalty) || !std::isfinite(presence_penalty))
      throw std::invalid_argument("invalid generation parameters");
    auto prompt = tokenizer_.encode(prompt_text); if (prompt.empty()) prompt.push_back(151643);
    if (int64_t(prompt.size()) + max_new > config_.max_position_embeddings) throw std::invalid_argument("request exceeds context length");
    std::vector<std::vector<int32_t>> stop_tokens;
    for (const auto& stop : stops) { auto ids = tokenizer_.encode(stop); if (!ids.empty()) stop_tokens.emplace_back(std::move(ids)); }

    std::vector<std::unique_ptr<aicraft::QwenKvCacheFp16>> caches;
    std::vector<aicraft::QwenKvCacheFp16*> cache_views;
    caches.reserve(devices_.size()); cache_views.reserve(devices_.size());
    for (size_t rank = 0; rank < devices_.size(); ++rank) {
      check(cudaSetDevice(devices_[rank]), "select tensor-parallel KV device");
      const auto& shard = plan_.shard(static_cast<int32_t>(rank));
      caches.push_back(std::make_unique<aicraft::QwenKvCacheFp16>(config_.num_hidden_layers, int(prompt.size()) + max_new,
        shard.key_value_head_count, config_.head_dim()));
      cache_views.push_back(caches.back().get());
    }
    auto upload_hidden = [&](const std::vector<float>& values) {
      std::vector<aicraft::CudaHalfTensor> states; states.reserve(devices_.size());
      for (int device : devices_) { check(cudaSetDevice(device), "select tensor-parallel hidden device"); states.push_back(aicraft::CudaHalfTensor::upload_f32(values)); }
      return states;
    };
    auto run_layers = [&](std::vector<aicraft::CudaHalfTensor>& states, int tokens, int offset) {
      std::vector<uint16_t*> hidden(states.size());
      for (size_t rank = 0; rank < states.size(); ++rank) hidden[rank] = states[rank].data();
      for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
        if (cancelled && cancelled->load()) throw std::runtime_error("request cancelled");
        blocks_[layer]->prefill(hidden, tokens, weights_for_layer(layer), cache_views, layer, offset);
      }
    };
    std::vector<float> prompt_input(size_t(prompt.size()) * config_.hidden_size);
    for (size_t position = 0; position < prompt.size(); ++position)
      std::copy_n(embedding_.data() + size_t(prompt[position]) * config_.hidden_size, config_.hidden_size,
                  prompt_input.data() + position * config_.hidden_size);
    auto states = upload_hidden(prompt_input);
    run_layers(states, int(prompt.size()), 0);

    check(cudaSetDevice(devices_.front()), "select tensor-parallel sampling device");
    auto logits = aicraft::CudaHalfTensor::allocate(config_.vocab_size);
    auto normalized = aicraft::CudaHalfTensor::allocate(config_.hidden_size);
    auto history_device = aicraft::CudaTensor::allocate(prompt.size() + max_new);
    auto sample_result = aicraft::CudaTensor::allocate(1);
    auto sampling_values = aicraft::CudaTensor::allocate(config_.vocab_size);
    auto sampling_indices = aicraft::CudaTensor::allocate(config_.vocab_size);
    auto penalty_counts = aicraft::CudaTensor::allocate(config_.vocab_size);
    auto logits_from_rank_zero = [&](const uint16_t* hidden) {
      check(cudaSetDevice(devices_.front()), "select tensor-parallel sampling device");
      if (aicraft_launch_rmsnorm_fp16(reinterpret_cast<const __half*>(hidden), reinterpret_cast<const __half*>(norm_.data()), reinterpret_cast<__half*>(normalized.data()), config_.hidden_size, config_.rms_norm_eps, nullptr) != cudaSuccess ||
          aicraft_launch_linear_fp16(reinterpret_cast<const __half*>(normalized.data()), reinterpret_cast<const __half*>(lm_head_.data()), reinterpret_cast<__half*>(logits.data()), 1, config_.hidden_size, config_.vocab_size, nullptr) != cudaSuccess ||
          cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("tensor-parallel logits failed");
    };
    logits_from_rank_zero(states.front().data() + size_t(prompt.size() - 1) * config_.hidden_size);
    std::vector<int32_t> history = prompt; uint64_t sample_step = 0;
    auto choose = [&]() {
      check(cudaSetDevice(devices_.front()), "select tensor-parallel sampler device"); int32_t token = 0;
      if (cudaMemcpy(history_device.data(), history.data(), history.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
          aicraft_launch_apply_penalties_fp16_with_counts(reinterpret_cast<__half*>(logits.data()), config_.vocab_size, reinterpret_cast<const int*>(history_device.data()), int(history.size()), repetition_penalty, frequency_penalty, presence_penalty, reinterpret_cast<int*>(penalty_counts.data()), nullptr) != cudaSuccess) throw std::runtime_error("tensor-parallel logits penalty failed");
      if (temperature <= 0) {
        if (aicraft_launch_argmax_fp16(reinterpret_cast<const __half*>(logits.data()), config_.vocab_size, reinterpret_cast<int*>(sample_result.data()), nullptr) != cudaSuccess) throw std::runtime_error("tensor-parallel argmax failed");
      } else if (aicraft_launch_sample_logits_fp16(reinterpret_cast<const __half*>(logits.data()), config_.vocab_size, temperature, top_k > 0 ? std::min(top_k, config_.vocab_size) : 0, top_p, seed + sample_step++, sampling_values.data(), reinterpret_cast<int*>(sampling_indices.data()), reinterpret_cast<int*>(sample_result.data()), nullptr) != cudaSuccess) throw std::runtime_error("tensor-parallel sample failed");
      if (cudaMemcpy(&token, sample_result.data(), sizeof(token), cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("tensor-parallel sample copy failed"); return token;
    };
    std::vector<int32_t> generated; int32_t token = choose(); std::string reason = "length";
    auto stopped = [&] { for (const auto& sequence : stop_tokens) if (sequence.size() <= generated.size() && std::equal(sequence.rbegin(), sequence.rend(), generated.rbegin())) return true; return false; };
    for (int step = 0; step < max_new; ++step) {
      if (cancelled && cancelled->load()) throw std::runtime_error("request cancelled");
      generated.push_back(token); history.push_back(token); if (token == 151645 || stopped()) { reason = "stop"; break; }
      std::vector<float> input(config_.hidden_size); std::copy_n(embedding_.data() + size_t(token) * config_.hidden_size, config_.hidden_size, input.data());
      states = upload_hidden(input); run_layers(states, 1, int(prompt.size()) + step); logits_from_rank_zero(states.front().data()); token = choose();
    }
    return {int(prompt.size()), 0, generated, reason, tokenizer_.decode(generated)};
  }

  void batch_stats(uint64_t& batches, uint64_t& sequences, int& maximum) const { batches = sequences = 0; maximum = 1; }
  aicraft::PhaseSchedulerStats phase_stats() const { return {}; }

 private:
  void check(cudaError_t status, const char* action) const { if (status != cudaSuccess) throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status)); }
  std::vector<const aicraft::QwenTensorParallelLayerWeightsFp16*> weights_for_layer(int layer) const {
    std::vector<const aicraft::QwenTensorParallelLayerWeightsFp16*> result;
    result.reserve(weights_.size());
    for (const auto& rank_weights : weights_) result.push_back(&rank_weights.at(layer));
    return result;
  }
  std::vector<int> devices_; aicraft::QwenModelConfig config_; aicraft::SafeTensorIndex index_; std::vector<float> embedding_; aicraft::QwenTokenizer tokenizer_;
  aicraft::QwenBlockConfig block_config_{}; aicraft::TensorParallelPlan plan_;
  std::vector<std::vector<aicraft::QwenTensorParallelLayerWeightsFp16>> weights_;
  std::vector<std::unique_ptr<aicraft::QwenTensorParallelBlockExecutorFp16>> blocks_;
  aicraft::CudaHalfTensor norm_, lm_head_; std::mutex request_mutex_;
};

class WorkerEngine {
 public:
  WorkerEngine(const std::filesystem::path& model, const std::vector<int>& devices) {
    if (devices.size() > 1) tensor_parallel_ = std::make_unique<TensorParallelEngine>(model, devices);
    else single_device_ = std::make_unique<Engine>(model);
  }
  Result generate(const std::string& prompt, int max_new, float temperature, int top_k, float top_p,
                  float repetition_penalty, float frequency_penalty, float presence_penalty, uint64_t seed,
                  const std::vector<std::string>& stops, const std::atomic<bool>* cancelled) {
    if (tensor_parallel_) return tensor_parallel_->generate(prompt, max_new, temperature, top_k, top_p, repetition_penalty, frequency_penalty, presence_penalty, seed, stops, cancelled);
    return single_device_->generate(prompt, max_new, temperature, top_k, top_p, repetition_penalty, frequency_penalty, presence_penalty, seed, stops, cancelled);
  }
  void batch_stats(uint64_t& batches, uint64_t& sequences, int& maximum) const {
    if (tensor_parallel_) tensor_parallel_->batch_stats(batches, sequences, maximum); else single_device_->batch_stats(batches, sequences, maximum);
  }
  aicraft::PhaseSchedulerStats phase_stats() const { return tensor_parallel_ ? tensor_parallel_->phase_stats() : single_device_->phase_stats(); }
 private:
  std::unique_ptr<Engine> single_device_;
  std::unique_ptr<TensorParallelEngine> tensor_parallel_;
};
}

int main(int argc, char** argv) {
  if ((argc != 3 && argc != 4) || std::string(argv[2]) != "--worker") { std::cerr << "usage: aicraft_qwen_fp16_worker <model-dir> --worker [--tp-devices=0,1]\n"; return 1; }
  std::vector<int> tensor_parallel_devices;
  if (argc == 4) {
    const std::string option = argv[3];
    static const std::string prefix = "--tp-devices=";
    if (option.rfind(prefix, 0) != 0) { std::cerr << "unknown worker option: " << option << '\n'; return 1; }
    for (const auto& value : split(option.substr(prefix.size()), ',')) {
      if (value.empty()) { std::cerr << "empty tensor-parallel device ID\n"; return 1; }
      try { tensor_parallel_devices.push_back(std::stoi(value)); }
      catch (...) { std::cerr << "invalid tensor-parallel device ID\n"; return 1; }
    }
    std::sort(tensor_parallel_devices.begin(), tensor_parallel_devices.end());
    if (tensor_parallel_devices.empty() || tensor_parallel_devices.front() < 0 ||
        std::adjacent_find(tensor_parallel_devices.begin(), tensor_parallel_devices.end()) != tensor_parallel_devices.end()) {
      std::cerr << "tensor-parallel device IDs must be unique non-negative values\n"; return 1;
    }
  }
  try {
    WorkerEngine engine(argv[1], tensor_parallel_devices); std::cout << "READY\n" << std::flush; std::string line;
    std::mutex output_mutex, state_mutex; std::condition_variable capacity; int active = 0; constexpr int max_active = 8;
    std::unordered_map<std::string, std::shared_ptr<std::atomic<bool>>> cancellations; std::vector<std::thread> threads;
    while (std::getline(std::cin, line)) {
      auto fields = split(line, '\t');
      if (fields.size() == 2 && fields[0] == "CANCEL") {
        std::lock_guard<std::mutex> lock(state_mutex); auto found = cancellations.find(fields[1]);
        if (found != cancellations.end()) found->second->store(true);
        continue;
      }
      if(fields.size()==2&&fields[0]=="STATS"){uint64_t batches=0,sequences=0;int maximum=0;engine.batch_stats(batches,sequences,maximum);std::lock_guard<std::mutex>lock(output_mutex);std::cout<<"STATS\t"<<fields[1]<<'\t'<<batches<<'\t'<<sequences<<'\t'<<maximum<<'\n'<<std::flush;continue;}
      if(fields.size()==2&&fields[0]=="PHASE_STATS"){auto stats=engine.phase_stats();std::lock_guard<std::mutex>lock(output_mutex);std::cout<<"PHASE_STATS\t"<<fields[1]<<'\t'<<stats.prefill_jobs<<'\t'<<stats.decode_jobs<<'\t'<<stats.forced_prefill_jobs<<'\t'<<stats.decode_priority_jobs<<'\t'<<stats.phase_switches<<'\t'<<stats.prefill_queued<<'\t'<<stats.decode_queued<<'\t'<<stats.max_prefill_queued<<'\t'<<stats.max_decode_queued<<'\n'<<std::flush;continue;}
      std::unique_lock<std::mutex> slot_lock(state_mutex); capacity.wait(slot_lock, [&] { return active < max_active; }); ++active;
      const std::string request_id = fields.size() > 1 ? fields[1] : "";
      auto cancelled = std::make_shared<std::atomic<bool>>(false); cancellations[request_id] = cancelled; slot_lock.unlock();
      threads.emplace_back([&, fields = std::move(fields), request_id, cancelled] {
      try {
        if (fields.size() != 12 || fields[0] != "GENERATE") throw std::invalid_argument("invalid worker request");
        std::vector<std::string> stops; if (!fields[11].empty()) for (const auto& value : split(fields[11], ',')) stops.push_back(hex_decode(value));
        auto result = engine.generate(hex_decode(fields[10]), std::stoi(fields[2]), std::stof(fields[3]), std::stoi(fields[4]),
          std::stof(fields[5]), std::stof(fields[6]), std::stof(fields[7]), std::stof(fields[8]), std::stoull(fields[9]), stops, cancelled.get());
        std::lock_guard<std::mutex> output_lock(output_mutex); std::cout << "OK\t" << request_id << '\t' << result.prompt_tokens << '\t' << result.tokens.size() << '\t' << result.finish_reason << '\t'<<result.prefix_tokens<<'\t';
        for (size_t i = 0; i < result.tokens.size(); ++i) std::cout << result.tokens[i] << (i + 1 == result.tokens.size() ? "" : ",");
        std::cout << '\t' << hex_encode(result.text) << '\n' << std::flush;
      } catch (const std::exception& error) { std::lock_guard<std::mutex> output_lock(output_mutex); std::cout << (cancelled->load() ? "CANCELLED\t" : "ERR\t") << request_id << '\t' << hex_encode(error.what()) << '\n' << std::flush; }
      { std::lock_guard<std::mutex> lock(state_mutex); cancellations.erase(request_id); --active; } capacity.notify_one();
      });
    }
    for (auto& thread : threads) thread.join();
  } catch (const std::exception& error) { std::cerr << "FP16 worker failed: " << error.what() << '\n'; return 2; }
  return 0;
}
