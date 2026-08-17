#include "aicraft/cuda_tensor.h"
#include "aicraft/safetensors.h"

#include <filesystem>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: aicraft_qwen_gpu_weight_probe <model-directory>\n";
    return 1;
  }
  try {
    const std::filesystem::path directory(argv[1]);
    const auto index = aicraft::SafeTensorIndex::open((directory / "model.safetensors").string());
    const auto& info = index.at("model.embed_tokens.weight");
    const auto host = index.read_f32("model.embed_tokens.weight");
    const auto device = aicraft::CudaTensor::upload(host);
    std::cout << "qwen_gpu_weight_probe=OK dtype=" << info.dtype
              << " rows=" << info.shape[0] << " cols=" << info.shape[1]
              << " elements=" << device.size() << '\n';
  } catch (const std::exception& error) {
    std::cerr << "weight probe failed: " << error.what() << '\n';
    return 2;
  }
  return 0;
}
