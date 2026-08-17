#include "aicraft/tensor_parallel_collective.h"

#include <chrono>
#include <exception>
#include <iostream>
#include <thread>
#include <vector>

int main() {
  using namespace std::chrono_literals;
  aicraft::TensorParallelCoordinator coordinator(2);
  std::vector<float> first, second;
  std::thread left([&] { first = coordinator.all_reduce_sum(0, 11, {1.0f, 2.0f}, 1s); });
  std::thread right([&] { second = coordinator.all_reduce_sum(1, 11, {3.0f, 4.0f}, 1s); });
  left.join(); right.join();
  if (first != std::vector<float>({4.0f, 6.0f}) || second != first) return 1;

  bool timeout = false;
  try { (void)coordinator.all_reduce_sum(0, 12, {1.0f}, 20ms); }
  catch (const std::runtime_error&) { timeout = true; }
  if (!timeout) return 2;

  aicraft::TensorParallelCoordinator failed(2);
  failed.fail("injected rank failure");
  bool propagated = false;
  try { (void)failed.all_reduce_sum(0, 1, {1.0f}, 1s); }
  catch (const std::runtime_error& error) { propagated = std::string(error.what()) == "injected rank failure"; }
  if (!propagated) return 3;
  std::cout << "tensor_parallel_collective=OK all_reduce=4,6 timeout=OK failure=OK\n";
  return 0;
}
