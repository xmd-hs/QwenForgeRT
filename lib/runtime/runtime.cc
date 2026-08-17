#include "aicraft/backend/backend.h"
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace aicraft {
namespace {
class ReferenceBackend final : public Backend {
 public:
  std::string_view name() const noexcept override { return "reference"; }
  bool supports(std::string_view op, int32_t) const noexcept override {
    return op == "Add" || op == "GELU" || op == "RMSNorm";
  }
  int launch(std::string_view, const TensorView*, int32_t, TensorView*) noexcept override { return 0; }
};
}

// Minimal registry demonstrating the production plugin boundary.
class BackendRegistry {
 public:
  static BackendRegistry& instance() { static BackendRegistry r; return r; }
  Backend* get(std::string_view name) {
    std::lock_guard<std::mutex> lock(mu_);
    if (name == "reference") return &reference_;
    return nullptr;
  }
 private:
  std::mutex mu_;
  ReferenceBackend reference_;
};
}  // namespace aicraft
