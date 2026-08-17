#include "aicraft/phase_scheduler.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace aicraft {

struct InferencePhaseScheduler::Item {
  std::function<int()> job;
  const std::atomic<bool>* cancelled = nullptr;
  int status = 1;
  bool finished = false;
  std::mutex mutex;
  std::condition_variable done;
};

InferencePhaseScheduler::InferencePhaseScheduler(size_t decode_capacity,
                                                 size_t prefill_capacity,
                                                 size_t max_decode_burst)
    : decode_capacity_(decode_capacity),
      prefill_capacity_(prefill_capacity),
      max_decode_burst_(max_decode_burst),
      worker_(&InferencePhaseScheduler::worker_loop, this) {
  if (!decode_capacity_ || !prefill_capacity_ || !max_decode_burst_) {
    { std::lock_guard<std::mutex> lock(mutex_); stopping_ = true; }
    ready_.notify_all();
    worker_.join();
    throw std::invalid_argument("phase scheduler limits must be positive");
  }
}

InferencePhaseScheduler::~InferencePhaseScheduler() {
  { std::lock_guard<std::mutex> lock(mutex_); stopping_ = true; }
  ready_.notify_all();
  if (worker_.joinable()) worker_.join();
}

int InferencePhaseScheduler::run(InferencePhase phase, std::function<int()> job,
                                 const std::atomic<bool>* cancelled) noexcept {
  if (!job) return 1;
  try {
    auto item = std::make_shared<Item>();
    item->job = std::move(job);
    item->cancelled = cancelled;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_) return 1;
      auto& queue = phase == InferencePhase::Decode ? decode_queue_ : prefill_queue_;
      const size_t capacity = phase == InferencePhase::Decode ? decode_capacity_ : prefill_capacity_;
      if (queue.size() >= capacity) return 2;
      queue.push_back(item);
      stats_.max_decode_queued = std::max(stats_.max_decode_queued, decode_queue_.size());
      stats_.max_prefill_queued = std::max(stats_.max_prefill_queued, prefill_queue_.size());
    }
    ready_.notify_one();
    std::unique_lock<std::mutex> lock(item->mutex);
    item->done.wait(lock, [&] { return item->finished; });
    return item->status;
  } catch (...) {
    return 4;
  }
}

PhaseSchedulerStats InferencePhaseScheduler::stats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto result = stats_;
  result.decode_queued = decode_queue_.size();
  result.prefill_queued = prefill_queue_.size();
  return result;
}

void InferencePhaseScheduler::worker_loop() {
  for (;;) {
    std::shared_ptr<Item> item;
    InferencePhase phase = InferencePhase::Prefill;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      ready_.wait(lock, [&] { return stopping_ || !decode_queue_.empty() || !prefill_queue_.empty(); });
      if (stopping_ && decode_queue_.empty() && prefill_queue_.empty()) return;
      const bool force_prefill = !prefill_queue_.empty() &&
                                 (decode_queue_.empty() || decode_streak_ >= max_decode_burst_);
      if (force_prefill) {
        item = prefill_queue_.front();
        prefill_queue_.pop_front();
        phase = InferencePhase::Prefill;
        if (!decode_queue_.empty()) ++stats_.forced_prefill_jobs;
        decode_streak_ = 0;
      } else {
        if (!prefill_queue_.empty()) ++stats_.decode_priority_jobs;
        item = decode_queue_.front();
        decode_queue_.pop_front();
        phase = InferencePhase::Decode;
        ++decode_streak_;
      }
      if (has_last_phase_ && phase != last_phase_) ++stats_.phase_switches;
      last_phase_ = phase;
      has_last_phase_ = true;
    }
    int status = 0;
    if (item->cancelled && item->cancelled->load()) status = 3;
    else {
      try { status = item->job() == 0 ? 0 : 4; }
      catch (...) { status = 4; }
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (phase == InferencePhase::Decode) ++stats_.decode_jobs;
      else ++stats_.prefill_jobs;
    }
    { std::lock_guard<std::mutex> lock(item->mutex); item->status = status; item->finished = true; }
    item->done.notify_one();
  }
}

}  // namespace aicraft
