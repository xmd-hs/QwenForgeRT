#pragma once

#include <cstdint>
#include <string_view>

namespace aicraft {

// Stable plugin boundary for CUDA, CPU and vendor NPU backends.
struct TensorView {
  void* data;
  const int64_t* shape;
  const int64_t* strides;
  int32_t ndim;
  int32_t dtype;   // backend-neutral enum; see runtime ABI docs
  int32_t device;
};

class Backend {
 public:
  virtual ~Backend() = default;
  virtual std::string_view name() const noexcept = 0;
  virtual bool supports(std::string_view op, int32_t dtype) const noexcept = 0;
  virtual int launch(std::string_view op, const TensorView* inputs,
                     int32_t input_count, TensorView* output) noexcept = 0;
};

}  // namespace aicraft
