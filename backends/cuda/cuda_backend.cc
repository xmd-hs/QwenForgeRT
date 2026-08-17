#include "aicraft/backend/backend.h"
#include "aicraft/cuda_ops.h"
#include "aicraft/cuda_backend.h"
#include <cstdint>
#include <string>
namespace aicraft {
namespace {
bool valid(const TensorView& tensor, int32_t dimensions) noexcept {
  return tensor.data && tensor.shape && tensor.ndim == dimensions && tensor.dtype == 0;
}
int extent(const TensorView& tensor, int32_t dimension) noexcept {
  const int64_t value = tensor.shape[dimension];
  return value > 0 && value <= INT32_MAX ? static_cast<int>(value) : 0;
}
}  // namespace
class CudaBackend final : public Backend {
 public:
  std::string_view name() const noexcept override { return "cuda"; }
  bool supports(std::string_view op, int32_t) const noexcept override {
    return op == "RMSNorm" || op == "GEMM" || op == "Softmax" || op == "Attention" || op == "DecodeAttention" || op == "KVAppend" || op == "KVRead";
  }
  int launch(std::string_view op, const TensorView* inputs, int32_t n, TensorView* output) noexcept override {
    if (!inputs || !output) return 1;
    cudaError_t status = cudaErrorInvalidValue;
    if (op == "RMSNorm" && n == 2 && valid(inputs[0], 1) && valid(inputs[1], 1) && valid(*output, 1) && extent(inputs[0], 0) == extent(inputs[1], 0) && extent(inputs[0], 0) == extent(*output, 0))
      status = aicraft_launch_rmsnorm(static_cast<float*>(inputs[0].data), static_cast<float*>(inputs[1].data), static_cast<float*>(output->data), extent(inputs[0], 0), 1e-6f, nullptr);
    else if (op == "GEMM" && n == 2 && valid(inputs[0], 2) && valid(inputs[1], 2) && valid(*output, 2) && extent(inputs[0], 1) == extent(inputs[1], 0) && extent(inputs[0], 0) == extent(*output, 0) && extent(inputs[1], 1) == extent(*output, 1))
      status = aicraft_launch_gemm(static_cast<float*>(inputs[0].data), static_cast<float*>(inputs[1].data), static_cast<float*>(output->data), extent(inputs[0], 0), extent(inputs[1], 1), extent(inputs[0], 1), nullptr);
    else if (op == "Softmax" && n == 1 && valid(inputs[0], 2) && valid(*output, 2) && extent(inputs[0], 0) == extent(*output, 0) && extent(inputs[0], 1) == extent(*output, 1))
      status = aicraft_launch_softmax(static_cast<float*>(inputs[0].data), static_cast<float*>(output->data), extent(inputs[0], 0), extent(inputs[0], 1), nullptr);
    else if (op == "Attention" && n == 3 && valid(inputs[0], 3) && valid(inputs[1], 3) && valid(inputs[2], 3) && valid(*output, 3) && extent(inputs[0], 0) == extent(inputs[1], 0) && extent(inputs[0], 0) == extent(inputs[2], 0) && extent(inputs[0], 0) == extent(*output, 0) && extent(inputs[0], 1) == extent(inputs[1], 1) && extent(inputs[0], 1) == extent(inputs[2], 1) && extent(inputs[0], 1) == extent(*output, 1) && extent(inputs[0], 2) == extent(inputs[1], 2) && extent(inputs[0], 2) == extent(inputs[2], 2) && extent(inputs[0], 2) == extent(*output, 2))
      status = aicraft_launch_attention(static_cast<float*>(inputs[0].data), static_cast<float*>(inputs[1].data), static_cast<float*>(inputs[2].data), static_cast<float*>(output->data), extent(inputs[0], 0), extent(inputs[0], 1), extent(inputs[0], 2), nullptr);
    else if (op == "DecodeAttention" && n == 3 && valid(inputs[0], 2) && valid(inputs[1], 3) && valid(inputs[2], 3) && valid(*output, 2) && extent(inputs[0], 0) == extent(inputs[1], 1) && extent(inputs[0], 0) == extent(inputs[2], 1) && extent(inputs[0], 0) == extent(*output, 0) && extent(inputs[0], 1) == extent(inputs[1], 2) && extent(inputs[0], 1) == extent(inputs[2], 2) && extent(inputs[0], 1) == extent(*output, 1))
      status = aicraft_launch_attention_decode(static_cast<float*>(inputs[0].data), static_cast<float*>(inputs[1].data), static_cast<float*>(inputs[2].data), static_cast<float*>(output->data), extent(inputs[0], 0), extent(inputs[1], 0), extent(inputs[0], 1), nullptr);
    return status == cudaSuccess ? 0 : 2;
  }
};
std::unique_ptr<Backend> create_cuda_backend() { return std::make_unique<CudaBackend>(); }
}  // namespace aicraft
