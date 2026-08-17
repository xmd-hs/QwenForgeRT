#include "aicraft/cuda_tensor.h"

#include <cmath>
#include <iostream>
#include <vector>

int main() {
  const std::vector<float> source{1.0f, -2.5f, 3.25f, 0.0f};
  aicraft::CudaTensor tensor = aicraft::CudaTensor::upload(source);
  aicraft::CudaTensor moved = std::move(tensor);
  const std::vector<float> actual = moved.download();
  if (actual.size() != source.size()) return 1;
  for (size_t i = 0; i < source.size(); ++i)
    if (std::fabs(source[i] - actual[i]) > 1e-6f) return 2;
  std::cout << "cuda_tensor=OK elements=" << actual.size() << '\n';
  return 0;
}
