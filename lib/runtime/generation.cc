#include "aicraft/generation.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace aicraft {

Generator::Generator(const ByteTokenizer& tokenizer, NextLogits next_logits)
    : tokenizer_(tokenizer), next_logits_(std::move(next_logits)) {
  if (!next_logits_) throw std::invalid_argument("next_logits callback is required");
}

std::vector<int32_t> Generator::generate_ids(std::vector<int32_t> ids,
                                              const GenerationConfig& config) const {
  if (config.max_new_tokens < 0) throw std::invalid_argument("max_new_tokens must be non-negative");
  if (config.temperature < 0.0f) throw std::invalid_argument("temperature must be non-negative");
  if (config.top_k < 0) throw std::invalid_argument("top_k must be non-negative");
  if (!(config.top_p > 0.0f && config.top_p <= 1.0f)) throw std::invalid_argument("top_p must be in (0, 1]");
  if (!(config.repetition_penalty > 0.0f)) throw std::invalid_argument("repetition_penalty must be positive");
  if (!std::isfinite(config.frequency_penalty) || !std::isfinite(config.presence_penalty)) throw std::invalid_argument("penalties must be finite");
  std::mt19937_64 rng(config.seed);
  for (int32_t step = 0; step < config.max_new_tokens; ++step) {
    std::vector<float> logits = next_logits_(ids);
    if (logits.empty()) throw std::runtime_error("model returned empty logits");
    std::vector<int32_t> counts(logits.size(), 0);
    for (int32_t id : ids) if (id >= 0 && id < static_cast<int32_t>(counts.size())) ++counts[id];
    for (size_t i = 0; i < logits.size(); ++i) if (counts[i] > 0) {
      if (config.repetition_penalty != 1.0f) logits[i] = logits[i] > 0.0f ? logits[i] / config.repetition_penalty : logits[i] * config.repetition_penalty;
      logits[i] -= config.presence_penalty + config.frequency_penalty * counts[i];
    }
    int32_t token = 0;
    if (config.temperature <= 0.0f) {
      const auto best = std::max_element(logits.begin(), logits.end());
      token = static_cast<int32_t>(std::distance(logits.begin(), best));
    } else {
      std::vector<int32_t> candidates(logits.size());
      std::iota(candidates.begin(), candidates.end(), 0);
      if ((config.top_k > 0 && config.top_k < static_cast<int32_t>(candidates.size())) || config.top_p < 1.0f) {
        const size_t limit = config.top_k > 0 ? std::min<size_t>(config.top_k, candidates.size()) : candidates.size();
        std::partial_sort(candidates.begin(), candidates.begin() + limit, candidates.end(),
                          [&logits](int32_t a, int32_t b) { return logits[a] > logits[b]; });
        candidates.resize(limit);
      }
      const auto best = std::max_element(candidates.begin(), candidates.end(),
          [&logits](int32_t a, int32_t b) { return logits[a] < logits[b]; });
      const float max_logit = logits[*best];
      std::vector<double> weights;
      weights.reserve(candidates.size());
      double total = 0.0;
      for (int32_t candidate : candidates) {
        const double weight = std::exp((static_cast<double>(logits[candidate]) - max_logit) / config.temperature);
        weights.push_back(weight);
        total += weight;
      }
      if (config.top_p < 1.0f) {
        double cumulative = 0.0; size_t kept = weights.size();
        for (size_t i = 0; i < weights.size(); ++i) { cumulative += weights[i]; if (cumulative >= total * config.top_p) { kept = i + 1; break; } }
        candidates.resize(kept); weights.resize(kept); total = cumulative;
      }
      if (!(total > 0.0) || !std::isfinite(total)) throw std::runtime_error("invalid sampling distribution");
      std::uniform_real_distribution<double> pick(0.0, total);
      double threshold = pick(rng);
      for (size_t i = 0; i < weights.size(); ++i) {
        threshold -= weights[i];
        if (threshold <= 0.0 || i + 1 == weights.size()) { token = candidates[i]; break; }
      }
    }
    ids.push_back(token);
    if (token == config.eos_id) break;
  }
  return ids;
}

std::string Generator::generate(std::string_view prompt, const GenerationConfig& config) const {
  return tokenizer_.decode(generate_ids(tokenizer_.encode(prompt), config));
}

}  // namespace aicraft
