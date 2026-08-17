#include "aicraft/qwen_tokenizer.h"

#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <climits>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <algorithm>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

namespace aicraft {
namespace {
void append_utf8(std::string& output, uint32_t codepoint) {
  if (codepoint <= 0x7f) output.push_back(static_cast<char>(codepoint));
  else if (codepoint <= 0x7ff) { output.push_back(static_cast<char>(0xc0 | (codepoint >> 6))); output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f))); }
  else if (codepoint <= 0xffff) { output.push_back(static_cast<char>(0xe0 | (codepoint >> 12))); output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f))); output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f))); }
  else { output.push_back(static_cast<char>(0xf0 | (codepoint >> 18))); output.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3f))); output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f))); output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f))); }
}

std::string parse_json_string(const std::string& text, size_t& cursor) {
  if (cursor >= text.size() || text[cursor++] != '"') throw std::runtime_error("invalid vocab JSON string");
  std::string result;
  while (cursor < text.size()) {
    const char ch = text[cursor++];
    if (ch == '"') return result;
    if (ch != '\\') { result.push_back(ch); continue; }
    if (cursor >= text.size()) throw std::runtime_error("truncated JSON escape");
    const char escape = text[cursor++];
    if (escape == '"' || escape == '\\' || escape == '/') result.push_back(escape);
    else if (escape == 'b') result.push_back('\b');
    else if (escape == 'f') result.push_back('\f');
    else if (escape == 'n') result.push_back('\n');
    else if (escape == 'r') result.push_back('\r');
    else if (escape == 't') result.push_back('\t');
    else if (escape == 'u') {
      if (cursor + 4 > text.size()) throw std::runtime_error("truncated unicode escape");
      uint32_t codepoint = 0;
      for (int i = 0; i < 4; ++i) {
        const char hex = text[cursor++];
        codepoint = codepoint * 16 + (hex >= '0' && hex <= '9' ? hex - '0' : hex >= 'a' && hex <= 'f' ? hex - 'a' + 10 : hex - 'A' + 10);
      }
      append_utf8(result, codepoint);
    } else throw std::runtime_error("unsupported JSON escape");
  }
  throw std::runtime_error("unterminated vocab JSON string");
}

std::array<int, 512> byte_decoder() {
  std::array<int, 512> map{};
  map.fill(-1);
  std::array<bool, 256> present{};
  std::vector<int> bytes;
  for (int value = 33; value <= 126; ++value) bytes.push_back(value);
  for (int value = 161; value <= 172; ++value) bytes.push_back(value);
  for (int value = 174; value <= 255; ++value) bytes.push_back(value);
  for (int value : bytes) present[value] = true;
  int extra = 0;
  for (int byte = 0; byte < 256; ++byte) {
    const int codepoint = present[byte] ? byte : 256 + extra++;
    map[codepoint] = byte;
  }
  return map;
}

std::array<uint32_t, 256> byte_encoder() {
  std::array<uint32_t, 256> map{};
  std::array<bool, 256> present{};
  std::vector<int> bytes;
  for (int value = 33; value <= 126; ++value) bytes.push_back(value);
  for (int value = 161; value <= 172; ++value) bytes.push_back(value);
  for (int value = 174; value <= 255; ++value) bytes.push_back(value);
  for (int value : bytes) present[value] = true;
  int extra = 0;
  for (int byte = 0; byte < 256; ++byte) map[byte] = present[byte] ? byte : 256 + extra++;
  return map;
}

uint32_t next_codepoint(const std::string& text, size_t& pos, size_t& begin) {
  begin = pos;
  const unsigned char first = static_cast<unsigned char>(text[pos++]);
  if (first < 0x80) return first;
  const int count = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
  uint32_t value = first & ((1u << (7 - count - 1)) - 1);
  for (int i = 0; i < count && pos < text.size(); ++i)
    value = (value << 6) | (static_cast<unsigned char>(text[pos++]) & 0x3f);
  return value;
}
std::string normalize_nfc(const std::string& text) {
#ifdef _WIN32
  if(text.empty())return text;int wide_size=MultiByteToWideChar(CP_UTF8,0,text.data(),int(text.size()),nullptr,0);if(wide_size<=0)return text;std::wstring wide(wide_size,L'\0');wide.resize(MultiByteToWideChar(CP_UTF8,0,text.data(),int(text.size()),wide.data(),wide_size));int normalized_size=NormalizeString(NormalizationC,wide.data(),int(wide.size()),nullptr,0);if(normalized_size<=0)return text;std::wstring normalized(normalized_size,L'\0');int normalized_written=NormalizeString(NormalizationC,wide.data(),int(wide.size()),normalized.data(),normalized_size);if(normalized_written<=0)return text;normalized.resize(normalized_written);int bytes=WideCharToMultiByte(CP_UTF8,0,normalized.data(),int(normalized.size()),nullptr,0,nullptr,nullptr);std::string output(bytes,'\0');int written=WideCharToMultiByte(CP_UTF8,0,normalized.data(),int(normalized.size()),output.data(),bytes,nullptr,nullptr);output.resize(std::max(0,written));return output;
#else
  return text;
#endif
}
enum class CharKind{letter,number,space,newline,other};
CharKind classify(uint32_t cp){if(cp=='\r'||cp=='\n')return CharKind::newline;if(cp==' '||cp=='\t'||cp=='\v'||cp=='\f')return CharKind::space;
#ifdef _WIN32
  wchar_t chars[2];int count=1;if(cp<=0xffff)chars[0]=wchar_t(cp);else{cp-=0x10000;chars[0]=wchar_t(0xd800+(cp>>10));chars[1]=wchar_t(0xdc00+(cp&1023));count=2;}WORD type[2]{};if(GetStringTypeW(CT_CTYPE1,chars,count,type)){if(type[0]&C1_DIGIT)return CharKind::number;if(type[0]&C1_ALPHA)return CharKind::letter;if(type[0]&C1_SPACE)return CharKind::space;}
#else
  if((cp>='0'&&cp<='9'))return CharKind::number;if((cp>='A'&&cp<='Z')||(cp>='a'&&cp<='z')||cp>=0x80)return CharKind::letter;
#endif
  return CharKind::other;}
std::string replace_invalid_utf8(const std::string&input){std::string output;for(size_t i=0;i<input.size();){unsigned char first=input[i];size_t count=first<0x80?1:first>=0xc2&&first<=0xdf?2:first>=0xe0&&first<=0xef?3:first>=0xf0&&first<=0xf4?4:0;bool valid=count&&i+count<=input.size();for(size_t j=1;valid&&j<count;++j)valid=(static_cast<unsigned char>(input[i+j])&0xc0)==0x80;if(valid&&count==3){unsigned char second=input[i+1];if((first==0xe0&&second<0xa0)||(first==0xed&&second>=0xa0))valid=false;}if(valid&&count==4){unsigned char second=input[i+1];if((first==0xf0&&second<0x90)||(first==0xf4&&second>=0x90))valid=false;}if(valid){output.append(input,i,count);i+=count;}else{output.append("\xef\xbf\xbd");++i;}}return output;}
}  // namespace

QwenTokenizer QwenTokenizer::load_vocab(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open Qwen vocab: " + path);
  std::ostringstream stream; stream << input.rdbuf();
  const std::string json = stream.str();
  QwenTokenizer tokenizer;
  size_t cursor = 0;
  while (cursor < json.size() && std::isspace(static_cast<unsigned char>(json[cursor]))) ++cursor;
  if (cursor >= json.size() || json[cursor++] != '{') throw std::runtime_error("invalid vocab JSON object");
  while (cursor < json.size()) {
    while (cursor < json.size() && std::isspace(static_cast<unsigned char>(json[cursor]))) ++cursor;
    if (cursor < json.size() && json[cursor] == '}') { ++cursor; break; }
    if (cursor >= json.size() || json[cursor] != '"') throw std::runtime_error("invalid vocab JSON key");
    const std::string token = parse_json_string(json, cursor);
    while (cursor < json.size() && std::isspace(static_cast<unsigned char>(json[cursor]))) ++cursor;
    if (cursor >= json.size() || json[cursor++] != ':') throw std::runtime_error("missing vocab id");
    while (cursor < json.size() && std::isspace(static_cast<unsigned char>(json[cursor]))) ++cursor;
    int id = 0;
    while (cursor < json.size() && std::isdigit(static_cast<unsigned char>(json[cursor]))) id = id * 10 + (json[cursor++] - '0');
    if (id < 0) throw std::runtime_error("invalid vocab id");
    if (static_cast<size_t>(id) >= tokenizer.tokens_.size()) tokenizer.tokens_.resize(static_cast<size_t>(id) + 1);
    tokenizer.tokens_[id] = token;
    tokenizer.token_ids_[token] = id;
    while (cursor < json.size() && std::isspace(static_cast<unsigned char>(json[cursor]))) ++cursor;
    if (cursor < json.size() && json[cursor] == ',') ++cursor;
  }
  if (tokenizer.tokens_.empty()) throw std::runtime_error("empty Qwen vocabulary");
  return tokenizer;
}

QwenTokenizer QwenTokenizer::load(const std::string& vocab_path, const std::string& merges_path) {
  QwenTokenizer tokenizer = load_vocab(vocab_path);
  const std::array<std::pair<const char*, int32_t>, 22> special_tokens{{
      {"<|endoftext|>",151643},{"<|im_start|>",151644},{"<|im_end|>",151645},{"<|object_ref_start|>",151646},{"<|object_ref_end|>",151647},{"<|box_start|>",151648},{"<|box_end|>",151649},{"<|quad_start|>",151650},{"<|quad_end|>",151651},{"<|vision_start|>",151652},{"<|vision_end|>",151653},{"<|vision_pad|>",151654},{"<|image_pad|>",151655},{"<|video_pad|>",151656},{"<tool_call>",151657},{"</tool_call>",151658},{"<|fim_prefix|>",151659},{"<|fim_middle|>",151660},{"<|fim_suffix|>",151661},{"<|fim_pad|>",151662},{"<|repo_name|>",151663},{"<|file_sep|>",151664}}};
  for (const auto& item : special_tokens) {
    if (static_cast<size_t>(item.second) >= tokenizer.tokens_.size()) tokenizer.tokens_.resize(static_cast<size_t>(item.second) + 1);
    tokenizer.tokens_[item.second] = item.first;
    tokenizer.token_ids_[item.first] = item.second;
    tokenizer.added_tokens_.push_back({item.first,item.second});
  }
  std::sort(tokenizer.added_tokens_.begin(),tokenizer.added_tokens_.end(),[](const auto&a,const auto&b){return a.first.size()>b.first.size();});
  std::ifstream input(merges_path);
  if (!input) throw std::runtime_error("cannot open Qwen merges: " + merges_path);
  std::string line;
  int32_t rank = 0;
  while (std::getline(input, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream words(line);
    std::string left, right;
    if (!(words >> left >> right)) continue;
    tokenizer.merge_ranks_[left + " " + right] = rank++;
  }
  return tokenizer;
}

std::vector<int32_t> QwenTokenizer::encode_bytes(const std::string& text, bool add_bos, int32_t bos_id) const {
  static const auto map = byte_encoder();
  std::vector<int32_t> ids;
  ids.reserve(text.size() + (add_bos ? 1 : 0));
  if (add_bos) ids.push_back(bos_id);
  for (unsigned char byte : text) {
    std::string piece;
    append_utf8(piece, map[byte]);
    const auto found = token_ids_.find(piece);
    if (found == token_ids_.end()) throw std::runtime_error("byte token absent from Qwen vocabulary");
    ids.push_back(found->second);
  }
  return ids;
}

std::vector<int32_t> QwenTokenizer::encode(const std::string& text, bool add_bos, int32_t bos_id) const {
  if (merge_ranks_.empty()) return encode_bytes(text, add_bos, bos_id);
  static const auto map = byte_encoder();
  std::vector<int32_t> ids;
  if (add_bos) ids.push_back(bos_id);
  auto encode_piece = [&](const std::string& piece_text) {
    if (piece_text.empty()) return;
    std::string word;
    for (unsigned char byte : piece_text) {
      std::string piece;
      append_utf8(piece, map[byte]);
      word += piece;
    }
    std::vector<std::string> symbols;
    for (size_t p = 0; p < word.size();) {
      size_t begin = p;
      unsigned char c = static_cast<unsigned char>(word[p++]);
      size_t n = c < 0x80 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
      p = std::min(word.size(), begin + n);
      symbols.emplace_back(word.substr(begin, p - begin));
    }
    while (symbols.size() > 1) {
      int best_rank = INT32_MAX; size_t best = symbols.size();
      for (size_t i = 0; i + 1 < symbols.size(); ++i) {
        auto it = merge_ranks_.find(symbols[i] + " " + symbols[i + 1]);
        if (it != merge_ranks_.end() && it->second < best_rank) { best_rank = it->second; best = i; }
      }
      if (best == symbols.size()) break;
      symbols[best] += symbols[best + 1];
      symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best + 1));
    }
    for (const auto& symbol : symbols) {
      auto it = token_ids_.find(symbol);
      if (it == token_ids_.end()) throw std::runtime_error("BPE token absent from Qwen vocabulary");
      ids.push_back(it->second);
    }
  };
  const std::string normalized=normalize_nfc(text);size_t offset = 0;
  while (offset < normalized.size()) {
    bool matched_special = false;
    for (const auto& special : added_tokens_) {
      if (normalized.compare(offset, special.first.size(), special.first) == 0) {
        ids.push_back(special.second); offset += special.first.size(); matched_special = true; break;
      }
    }
    if (matched_special) continue;
    const size_t begin=offset;size_t cp_begin=offset;uint32_t cp=next_codepoint(normalized,offset,cp_begin);CharKind kind=classify(cp);
    if(kind==CharKind::letter){while(offset<normalized.size()){size_t save=offset,b=offset;auto next=next_codepoint(normalized,offset,b);if(classify(next)!=CharKind::letter){offset=save;break;}}}
    else if(kind==CharKind::number){}
    else if(kind==CharKind::space){size_t run_end=offset;while(run_end<normalized.size()&&(normalized[run_end]==' '||normalized[run_end]=='\t'||normalized[run_end]=='\v'||normalized[run_end]=='\f'))++run_end;size_t run_bytes=run_end-begin;
      if(run_end<normalized.size()&&normalized[run_end]!='\r'&&normalized[run_end]!='\n'){if(run_bytes>1){offset=run_end-1;}else{offset=run_end;size_t b=offset;auto next=next_codepoint(normalized,offset,b);auto next_kind=classify(next);if(next_kind==CharKind::letter){while(offset<normalized.size()){size_t save=offset,x=offset;next=next_codepoint(normalized,offset,x);if(classify(next)!=CharKind::letter){offset=save;break;}}}else if(next_kind==CharKind::other&&normalized[begin]==' '){while(offset<normalized.size()){size_t save=offset,x=offset;next=next_codepoint(normalized,offset,x);if(classify(next)!=CharKind::other){offset=save;break;}}}else offset=run_end;}}else offset=run_end;}
    else if(kind==CharKind::newline){while(offset<normalized.size()){size_t save=offset,b=offset;auto next=next_codepoint(normalized,offset,b);if(classify(next)!=CharKind::newline){offset=save;break;}}}
    else{while(offset<normalized.size()){size_t save=offset,b=offset;auto next=next_codepoint(normalized,offset,b);if(classify(next)!=CharKind::other){offset=save;break;}}while(offset<normalized.size()&&(normalized[offset]=='\r'||normalized[offset]=='\n'))++offset;}
    size_t added_boundary=offset;for(const auto&special:added_tokens_){size_t found=normalized.find(special.first,begin+1);if(found!=std::string::npos&&found<added_boundary)added_boundary=found;}if(added_boundary<offset)offset=added_boundary;
    encode_piece(normalized.substr(begin, offset - begin));
  }
  return ids;
}

std::string QwenTokenizer::decode_token(int32_t token_id) const {
  if (token_id < 0 || static_cast<size_t>(token_id) >= tokens_.size()) throw std::out_of_range("token id outside vocabulary");
  const std::string& token = tokens_[token_id];
  static const auto map = byte_decoder();
  std::string output;
  for (size_t position = 0; position < token.size();) {
    size_t begin = position;
    const uint32_t codepoint = next_codepoint(token, position, begin);
    if (codepoint < map.size() && map[codepoint] >= 0) output.push_back(static_cast<char>(map[codepoint]));
    else output.append(token, begin, position - begin);
  }
  return output;
}

std::string QwenTokenizer::decode(const std::vector<int32_t>& token_ids) const {
  std::string output;
  for (int32_t token : token_ids) output += decode_token(token);
  return replace_invalid_utf8(output);
}

}  // namespace aicraft
