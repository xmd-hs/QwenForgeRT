#include "aicraft/model_config.h"
#include "aicraft/qwen_weights.h"

#include <filesystem>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: aicraft_qwen_model_inspect <model-directory>\n";
    return 1;
  }
  const std::filesystem::path directory(argv[1]);
  try {
    const auto config = aicraft::load_qwen_config((directory / "config.json").string());
    const auto index = aicraft::SafeTensorIndex::open((directory / "model.safetensors").string());
    const auto names = aicraft::qwen_tensor_names(config);
    const auto missing = aicraft::missing_qwen_tensors(index, names);
    std::cout << "qwen_model_inspect tensors=" << index.tensors().size()
              << " required=" << names.layer.size() + 3
              << " missing=" << missing.size()
              << " hidden=" << config.hidden_size
              << " layers=" << config.num_hidden_layers << '\n';
    if (!missing.empty()) {
      std::cerr << "first missing tensor: " << missing.front() << '\n';
      return 2;
    }
  } catch (const std::exception& error) {
    std::cerr << "inspect failed: " << error.what() << '\n';
    return 3;
  }
  return 0;
}
