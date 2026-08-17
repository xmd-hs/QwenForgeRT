#include "aicraft/weight_store.h"

#include <stdexcept>

namespace aicraft {

QwenWeightStore QwenWeightStore::load(const SafeTensorIndex& index,
                                      const QwenTensorNames& names) {
  const std::vector<std::string> missing = missing_qwen_tensors(index, names);
  if (!missing.empty()) {
    throw std::runtime_error("missing Qwen tensors: " + missing.front() +
                             (missing.size() > 1 ? " (and more)" : ""));
  }
  QwenWeightStore store;
  std::vector<std::string> required{names.embedding, names.final_norm};
  if (index.contains(names.lm_head)) required.push_back(names.lm_head);
  required.insert(required.end(), names.layer.begin(), names.layer.end());
  for (const std::string& name : required) {
    const SafeTensorInfo& info = index.at(name);
    store.tensors_.emplace(name, HostTensor{info.shape, index.read_f32(name)});
  }
  return store;
}

bool QwenWeightStore::contains(const std::string& name) const noexcept {
  return tensors_.find(name) != tensors_.end();
}

const HostTensor& QwenWeightStore::at(const std::string& name) const {
  const auto found = tensors_.find(name);
  if (found == tensors_.end()) throw std::out_of_range("missing loaded tensor: " + name);
  return found->second;
}

}  // namespace aicraft
