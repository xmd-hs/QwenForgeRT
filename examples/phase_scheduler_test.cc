#include "aicraft/phase_scheduler.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

int main() {
  aicraft::InferencePhaseScheduler scheduler(8, 4, 2);
  std::mutex mutex;
  std::condition_variable gate;
  bool first_started = false, release_first = false;
  std::vector<char> order;
  std::thread first([&] {
    if (scheduler.run(aicraft::InferencePhase::Prefill, [&] {
          std::unique_lock<std::mutex> lock(mutex);
          order.push_back('P'); first_started = true; gate.notify_all();
          gate.wait(lock, [&] { return release_first; }); return 0;
        })) std::terminate();
  });
  {
    std::unique_lock<std::mutex> lock(mutex);
    gate.wait(lock, [&] { return first_started; });
  }
  std::thread queued_prefill([&] {
    if (scheduler.run(aicraft::InferencePhase::Prefill, [&] {
          std::lock_guard<std::mutex> lock(mutex); order.push_back('P'); return 0;
        })) std::terminate();
  });
  std::vector<std::thread> decodes;
  for (int i = 0; i < 3; ++i) decodes.emplace_back([&] {
    if (scheduler.run(aicraft::InferencePhase::Decode, [&] {
          std::lock_guard<std::mutex> lock(mutex); order.push_back('D'); return 0;
        })) std::terminate();
  });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (std::chrono::steady_clock::now() < deadline) {
    auto stats = scheduler.stats();
    if (stats.prefill_queued == 1 && stats.decode_queued == 3) break;
    std::this_thread::yield();
  }
  { std::lock_guard<std::mutex> lock(mutex); release_first = true; }
  gate.notify_all(); first.join(); queued_prefill.join(); for (auto& thread : decodes) thread.join();

  const std::vector<char> expected{'P', 'D', 'D', 'P', 'D'};
  if (order != expected) return 1;
  std::atomic<bool> cancelled{true}; bool executed = false;
  if (scheduler.run(aicraft::InferencePhase::Prefill, [&] { executed = true; return 0; }, &cancelled) != 3 || executed) return 2;
  auto stats = scheduler.stats();
  if (stats.prefill_jobs != 3 || stats.decode_jobs != 3 || stats.forced_prefill_jobs != 1 ||
      stats.decode_priority_jobs != 2 || stats.phase_switches < 3 ||
      stats.max_prefill_queued < 1 || stats.max_decode_queued < 3) return 3;

  aicraft::InferencePhaseScheduler limited(1, 1, 1);
  bool limited_started = false, release_limited = false;
  std::thread running([&] { limited.run(aicraft::InferencePhase::Prefill, [&] {
    std::unique_lock<std::mutex> lock(mutex); limited_started = true; gate.notify_all();
    gate.wait(lock, [&] { return release_limited; }); return 0;
  }); });
  { std::unique_lock<std::mutex> lock(mutex); gate.wait(lock, [&] { return limited_started; }); }
  std::thread queued([&] { if (limited.run(aicraft::InferencePhase::Prefill, [] { return 0; })) std::terminate(); });
  const auto queue_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (limited.stats().prefill_queued != 1 && std::chrono::steady_clock::now() < queue_deadline) std::this_thread::yield();
  const int backpressure = limited.run(aicraft::InferencePhase::Prefill, [] { return 0; });
  { std::lock_guard<std::mutex> lock(mutex); release_limited = true; }
  gate.notify_all(); running.join(); queued.join();
  if (backpressure != 2) return 4;
  std::cout << "phase_scheduler=OK order=PDDPD prefill_jobs=" << stats.prefill_jobs
            << " decode_jobs=" << stats.decode_jobs << " forced_prefill=" << stats.forced_prefill_jobs
            << " decode_priority=" << stats.decode_priority_jobs << " phase_switches=" << stats.phase_switches
            << " backpressure=OK\n";
  return 0;
}
