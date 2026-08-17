#include "aicraft/cuda_half_tensor.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <stdexcept>
#include <string>

namespace aicraft {
namespace {
void check(cudaError_t status, const char* action) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
}
}

CudaHalfTensor::~CudaHalfTensor() { reset(); }
CudaHalfTensor::CudaHalfTensor(CudaHalfTensor&& other) noexcept : data_(other.data_), elements_(other.elements_), device_id_(other.device_id_) {
  other.data_ = nullptr; other.elements_ = 0; other.device_id_ = -1;
}
CudaHalfTensor& CudaHalfTensor::operator=(CudaHalfTensor&& other) noexcept {
  if (this != &other) { reset(); data_ = other.data_; elements_ = other.elements_; device_id_ = other.device_id_; other.data_ = nullptr; other.elements_ = 0; other.device_id_ = -1; }
  return *this;
}
CudaHalfTensor CudaHalfTensor::upload(const std::vector<uint16_t>& host) {
  if (host.empty()) throw std::invalid_argument("half upload requires non-empty data");
  auto result = allocate(host.size());
  check(cudaMemcpy(result.data_, host.data(), host.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload half tensor");
  return result;
}
CudaHalfTensor CudaHalfTensor::upload_f32(const std::vector<float>& host) {
  if (host.empty()) throw std::invalid_argument("half upload requires non-empty data");
  std::vector<uint16_t> converted(host.size());
  for (size_t i = 0; i < host.size(); ++i) converted[i] = __half_as_ushort(__float2half(host[i]));
  return upload(converted);
}
CudaHalfTensor CudaHalfTensor::allocate(size_t elements) {
  if (elements == 0) throw std::invalid_argument("half allocation requires non-zero elements");
  int device_id = -1; check(cudaGetDevice(&device_id), "get CUDA device for half tensor");
  uint16_t* data = nullptr; check(cudaMalloc(&data, elements * sizeof(uint16_t)), "cudaMalloc half tensor");
  return CudaHalfTensor(data, elements, device_id);
}
std::vector<uint16_t> CudaHalfTensor::download() const {
  std::vector<uint16_t> host(elements_);
  if (elements_) check(cudaMemcpy(host.data(), data_, elements_ * sizeof(uint16_t), cudaMemcpyDeviceToHost), "download half tensor");
  return host;
}
void CudaHalfTensor::reset() noexcept {
  if (data_) {
    int current_device = -1;
    if (cudaGetDevice(&current_device) == cudaSuccess && device_id_ >= 0 && current_device != device_id_) cudaSetDevice(device_id_);
    cudaFree(data_);
    if (current_device >= 0 && current_device != device_id_) cudaSetDevice(current_device);
  }
  data_ = nullptr; elements_ = 0; device_id_ = -1;
}
}  // namespace aicraft
