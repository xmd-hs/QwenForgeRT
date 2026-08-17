#pragma once

#include <cstddef>
#include <vector>

namespace aicraft {

// Owning device allocation for model weights and activation buffers.
class CudaTensor {
 public:
  CudaTensor() = default;
  ~CudaTensor();
  CudaTensor(const CudaTensor&) = delete;
  CudaTensor& operator=(const CudaTensor&) = delete;
  CudaTensor(CudaTensor&& other) noexcept;
  CudaTensor& operator=(CudaTensor&& other) noexcept;

  static CudaTensor upload(const float* host, size_t elements);
  static CudaTensor upload(const std::vector<float>& host);
  static CudaTensor allocate(size_t elements);
  std::vector<float> download() const;

  float* data() noexcept { return data_; }
  const float* data() const noexcept { return data_; }
  size_t size() const noexcept { return elements_; }
  explicit operator bool() const noexcept { return data_ != nullptr; }

 private:
  explicit CudaTensor(float* data, size_t elements, int device_id) noexcept : data_(data), elements_(elements), device_id_(device_id) {}
  void reset() noexcept;

  float* data_ = nullptr;
  size_t elements_ = 0;
  int device_id_ = -1;
};

}  // namespace aicraft
