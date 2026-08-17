#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace aicraft {

class CudaHalfTensor {
 public:
  CudaHalfTensor() = default;
  ~CudaHalfTensor();
  CudaHalfTensor(const CudaHalfTensor&) = delete;
  CudaHalfTensor& operator=(const CudaHalfTensor&) = delete;
  CudaHalfTensor(CudaHalfTensor&& other) noexcept;
  CudaHalfTensor& operator=(CudaHalfTensor&& other) noexcept;

  static CudaHalfTensor upload(const std::vector<uint16_t>& host);
  static CudaHalfTensor upload_f32(const std::vector<float>& host);
  static CudaHalfTensor allocate(size_t elements);
  std::vector<uint16_t> download() const;
  uint16_t* data() noexcept { return data_; }
  const uint16_t* data() const noexcept { return data_; }
  size_t size() const noexcept { return elements_; }

 private:
  CudaHalfTensor(uint16_t* data, size_t elements, int device_id) noexcept : data_(data), elements_(elements), device_id_(device_id) {}
  void reset() noexcept;
  uint16_t* data_ = nullptr;
  size_t elements_ = 0;
  int device_id_ = -1;
};

}  // namespace aicraft
