#include "aicraft/tokenizer.h"

namespace aicraft {

ByteTokenizer::ByteTokenizer(int32_t bos_id, int32_t eos_id) noexcept
    : bos_id_(bos_id), eos_id_(eos_id) {}

std::vector<int32_t> ByteTokenizer::encode(std::string_view text, bool add_bos) const {
  std::vector<int32_t> ids;
  ids.reserve(text.size() + (add_bos ? 1 : 0));
  if (add_bos) ids.push_back(bos_id_);
  for (unsigned char byte : text) ids.push_back(static_cast<int32_t>(byte));
  return ids;
}

std::string ByteTokenizer::decode(const std::vector<int32_t>& ids) const {
  std::string text;
  for (int32_t id : ids) {
    if (id >= 0 && id < 256) text.push_back(static_cast<char>(id));
  }
  return text;
}

}  // namespace aicraft
