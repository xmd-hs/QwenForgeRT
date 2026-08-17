#include "aicraft/tensor_parallel_collective.h"

#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace aicraft {
struct TensorParallelCoordinator::State {
  struct Slot {
    std::vector<float> sum;
    std::vector<float> result;
    std::unordered_set<int32_t> ranks;
    int32_t readers = 0;
    bool complete = false;
    bool failed = false;
    std::string message;
  };
  explicit State(int32_t size) : world_size(size) {}
  int32_t world_size;
  bool failed = false;
  std::string failure;
  std::mutex mutex;
  std::condition_variable changed;
  std::unordered_map<uint64_t, Slot> slots;
};

TensorParallelCoordinator::TensorParallelCoordinator(int32_t world_size)
    : state_(std::make_unique<State>(world_size)) {
  if (world_size <= 0) throw std::invalid_argument("tensor parallel world size must be positive");
}
TensorParallelCoordinator::~TensorParallelCoordinator() = default;
int32_t TensorParallelCoordinator::world_size() const noexcept { return state_->world_size; }

std::vector<float> TensorParallelCoordinator::all_reduce_sum(
    int32_t rank, uint64_t step, const std::vector<float>& values,
    std::chrono::milliseconds timeout) {
  if (rank < 0 || rank >= state_->world_size) throw std::invalid_argument("tensor parallel rank is out of range");
  if (timeout.count() <= 0) throw std::invalid_argument("collective timeout must be positive");
  std::unique_lock<std::mutex> lock(state_->mutex);
  if (state_->failed) throw std::runtime_error(state_->failure);
  auto& slot = state_->slots[step];
  if (!slot.ranks.empty() && slot.sum.size() != values.size()) {
    slot.failed = true; slot.message = "tensor parallel all-reduce size mismatch"; state_->changed.notify_all();
  } else if (!slot.failed && !slot.complete) {
    if (!slot.ranks.insert(rank).second) {
      slot.failed = true; slot.message = "tensor parallel rank entered a collective step twice";
    } else {
      if (slot.sum.empty()) slot.sum.assign(values.size(), 0.0f);
      for (size_t i = 0; i < values.size(); ++i) slot.sum[i] += values[i];
      if (static_cast<int32_t>(slot.ranks.size()) == state_->world_size) {
        slot.result = slot.sum; slot.complete = true;
      }
    }
    state_->changed.notify_all();
  }
  const auto ready = [&] { return state_->failed || slot.complete || slot.failed; };
  if (!state_->changed.wait_for(lock, timeout, ready)) {
    slot.failed = true; slot.message = "tensor parallel all-reduce timed out"; state_->changed.notify_all();
  }
  if (state_->failed) throw std::runtime_error(state_->failure);
  if (slot.failed) {
    // Keep failed slots until coordinator teardown: other ranks may still be
    // waking up with a reference to this slot.
    throw std::runtime_error(slot.message);
  }
  const auto result = slot.result;
  if (++slot.readers == state_->world_size) state_->slots.erase(step);
  return result;
}

void TensorParallelCoordinator::fail(std::string message) {
  if (message.empty()) message = "tensor parallel coordinator failed";
  std::lock_guard<std::mutex> lock(state_->mutex);
  state_->failed = true; state_->failure = std::move(message); state_->changed.notify_all();
}
}  // namespace aicraft
