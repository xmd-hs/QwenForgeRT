#include "aicraft/safetensors.h"

#include <cstdio>
#include <fstream>
#include <iostream>

int main() {
  const char* path = "aicraft_safetensors_index_test.bin";
  const std::string header = R"({"model.embed_tokens.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]}})";
  std::ofstream output(path, std::ios::binary);
  uint64_t header_size = header.size();
  output.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
  output.write(header.data(), static_cast<std::streamsize>(header.size()));
  const char payload[64]{};
  output.write(payload, sizeof(payload));
  output.close();

  const aicraft::SafeTensorIndex index = aicraft::SafeTensorIndex::open(path);
  const auto& tensor = index.at("model.embed_tokens.weight");
  const auto values = index.read_f32("model.embed_tokens.weight");
  std::remove(path);
  if (tensor.dtype != "F16" || tensor.shape.size() != 2 || tensor.shape[0] != 4 || tensor.end != 64 || values.size() != 32) return 1;
  std::cout << "safetensors_index=OK tensors=" << index.tensors().size() << '\n';
  return 0;
}
