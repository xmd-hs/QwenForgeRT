#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "aicraft/qwen_weights.h"

namespace aicraft {

struct HostTensor {
  std::vector<int64_t> shape;
  std::vector<float> values;
};

class QwenWeightStore {
 public:
  static QwenWeightStore load(const SafeTensorIndex& index,
                              const QwenTensorNames& names);

  bool contains(const std::string& name) const noexcept;
  const HostTensor& at(const std::string& name) const;
  size_t size() const noexcept { return tensors_.size(); }

 private:
  std::unordered_map<std::string, HostTensor> tensors_;
};

}  // namespace aicraft
