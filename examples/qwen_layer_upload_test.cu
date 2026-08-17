#include "aicraft/qwen_device_weights.h"

#include <filesystem>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  try {
    const std::filesystem::path model(argv[1]);
    const auto index = aicraft::SafeTensorIndex::open((model / "model.safetensors").string());
    const auto layer = aicraft::QwenLayerDeviceWeights::load(index, 0);
    const auto view = layer.view();
    if (!view.q_proj || !view.down_proj || layer.elements() == 0) return 2;
    std::cout << "qwen_layer_upload=OK layer=0 elements=" << layer.elements() << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 3;
  }
  return 0;
}
