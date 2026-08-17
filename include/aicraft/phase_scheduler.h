#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

namespace aicraft {

enum class InferencePhase { Prefill, Decode };

struct PhaseSchedulerStats {
  uint64_t prefill_jobs = 0;
  uint64_t decode_jobs = 0;
  uint64_t forced_prefill_jobs = 0;
  uint64_t decode_priority_jobs = 0;
  uint64_t phase_switches = 0;
  size_t prefill_queued = 0;
  size_t decode_queued = 0;
  size_t max_prefill_queued = 0;
  size_t max_decode_queued = 0;
};

class InferencePhaseScheduler {
 public:
  explicit InferencePhaseScheduler(size_t decode_capacity = 64,
                                   size_t prefill_capacity = 8,
                                   size_t max_decode_burst = 8);
  ~InferencePhaseScheduler();
  InferencePhaseScheduler(const InferencePhaseScheduler&) = delete;
  InferencePhaseScheduler& operator=(const InferencePhaseScheduler&) = delete;

  // Returns 0 on success, 1 for invalid/stopped, 2 for queue backpressure,
  // 3 for cancellation, and 4 when the job fails or throws.
  int run(InferencePhase phase, std::function<int()> job,
          const std::atomic<bool>* cancelled = nullptr) noexcept;
  PhaseSchedulerStats stats() const;

 private:
  struct Item;
  void worker_loop();

  const size_t decode_capacity_, prefill_capacity_, max_decode_burst_;
  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::shared_ptr<Item>> decode_queue_, prefill_queue_;
  bool stopping_ = false;
  size_t decode_streak_ = 0;
  bool has_last_phase_ = false;
  InferencePhase last_phase_ = InferencePhase::Prefill;
  PhaseSchedulerStats stats_;
  std::thread worker_;
};

}  // namespace aicraft
