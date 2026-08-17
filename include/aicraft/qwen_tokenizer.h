#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace aicraft {

class QwenTokenizer {
 public:
  static QwenTokenizer load_vocab(const std::string& path);
  static QwenTokenizer load(const std::string& vocab_path, const std::string& merges_path);
  std::vector<int32_t> encode_bytes(const std::string& text, bool add_bos = false,
                                    int32_t bos_id = 151643) const;
  std::vector<int32_t> encode(const std::string& text, bool add_bos = false,
                              int32_t bos_id = 151643) const;
  std::string decode_token(int32_t token_id) const;
  std::string decode(const std::vector<int32_t>& token_ids) const;
  size_t vocab_size() const noexcept { return tokens_.size(); }
  size_t merge_count() const noexcept { return merge_ranks_.size(); }

 private:
  std::vector<std::string> tokens_;
  std::unordered_map<std::string, int32_t> token_ids_;
  std::unordered_map<std::string, int32_t> merge_ranks_;
  std::vector<std::pair<std::string, int32_t>> added_tokens_;
};

}  // namespace aicraft
