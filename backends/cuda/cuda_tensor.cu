#include "aicraft/cuda_tensor.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <utility>

namespace aicraft {
namespace {
void check(cudaError_t status, const char* action) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
}
}  // namespace

CudaTensor::~CudaTensor() { reset(); }

CudaTensor::CudaTensor(CudaTensor&& other) noexcept : data_(other.data_), elements_(other.elements_), device_id_(other.device_id_) {
  other.data_ = nullptr;
  other.elements_ = 0;
  other.device_id_ = -1;
}

CudaTensor& CudaTensor::operator=(CudaTensor&& other) noexcept {
  if (this != &other) {
    reset();
    data_ = other.data_;
    elements_ = other.elements_;
    device_id_ = other.device_id_;
    other.data_ = nullptr;
    other.elements_ = 0;
    other.device_id_ = -1;
  }
  return *this;
}

CudaTensor CudaTensor::upload(const float* host, size_t elements) {
  if (!host || elements == 0) throw std::invalid_argument("CUDA upload requires non-empty host data");
  int device_id = -1;
  check(cudaGetDevice(&device_id), "get CUDA device for upload");
  float* device = nullptr;
  check(cudaMalloc(&device, elements * sizeof(float)), "cudaMalloc weight");
  try {
    check(cudaMemcpy(device, host, elements * sizeof(float), cudaMemcpyHostToDevice), "upload weight");
  } catch (...) {
    cudaFree(device);
    throw;
  }
  return CudaTensor(device, elements, device_id);
}

CudaTensor CudaTensor::upload(const std::vector<float>& host) { return upload(host.data(), host.size()); }

CudaTensor CudaTensor::allocate(size_t elements) {
  if (elements == 0) throw std::invalid_argument("CUDA allocation requires non-zero elements");
  int device_id = -1;
  check(cudaGetDevice(&device_id), "get CUDA device for allocation");
  float* device = nullptr;
  check(cudaMalloc(&device, elements * sizeof(float)), "cudaMalloc tensor");
  return CudaTensor(device, elements, device_id);
}

std::vector<float> CudaTensor::download() const {
  std::vector<float> host(elements_);
  if (elements_ != 0) check(cudaMemcpy(host.data(), data_, elements_ * sizeof(float), cudaMemcpyDeviceToHost), "download tensor");
  return host;
}

void CudaTensor::reset() noexcept {
  if (data_) {
    int current_device = -1;
    if (cudaGetDevice(&current_device) == cudaSuccess && device_id_ >= 0 && current_device != device_id_) cudaSetDevice(device_id_);
    cudaFree(data_);
    if (current_device >= 0 && current_device != device_id_) cudaSetDevice(current_device);
  }
  data_ = nullptr;
  elements_ = 0;
  device_id_ = -1;
}

}  // namespace aicraft
