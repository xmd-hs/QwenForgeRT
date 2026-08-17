#include "aicraft/safetensors.h"

#include <filesystem>
#include <fstream>
#include <cstring>
#include <regex>
#include <stdexcept>

namespace aicraft {
namespace {
uint64_t read_u64_le(std::ifstream& input) {
  unsigned char bytes[8]{};
  input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
  if (!input) throw std::runtime_error("truncated safetensors header length");
  uint64_t value = 0;
  for (int i = 0; i < 8; ++i) value |= static_cast<uint64_t>(bytes[i]) << (8 * i);
  return value;
}

std::vector<int64_t> parse_shape(const std::string& shape) {
  std::vector<int64_t> result;
  const std::regex number("[0-9]+");
  for (std::sregex_iterator it(shape.begin(), shape.end(), number), end; it != end; ++it)
    result.push_back(std::stoll(it->str()));
  if (result.empty()) throw std::runtime_error("tensor shape is empty");
  return result;
}
}  // namespace

SafeTensorIndex SafeTensorIndex::open(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open safetensors file: " + path);
  const uint64_t file_size = std::filesystem::file_size(path);
  const uint64_t header_size = read_u64_le(input);
  if (header_size == 0 || header_size > file_size - 8) throw std::runtime_error("invalid safetensors header size");
  std::string header(static_cast<size_t>(header_size), '\0');
  input.read(header.data(), static_cast<std::streamsize>(header.size()));
  if (!input) throw std::runtime_error("truncated safetensors JSON header");

  SafeTensorIndex index;
  index.path_ = path;
  index.data_offset_ = 8 + header_size;
  index.file_size_ = file_size;
  const std::regex tensor(R"safetensors("([^"]+)"\s*:\s*\{\s*"dtype"\s*:\s*"([^"]+)"\s*,\s*"shape"\s*:\s*(\[[^\]]*\])\s*,\s*"data_offsets"\s*:\s*\[\s*([0-9]+)\s*,\s*([0-9]+)\s*\])safetensors");
  for (std::sregex_iterator it(header.begin(), header.end(), tensor), end; it != end; ++it) {
    SafeTensorInfo info;
    const std::smatch& match = *it;
    info.dtype = match[2].str();
    info.shape = parse_shape(match[3].str());
    info.begin = std::stoull(match[4].str());
    info.end = std::stoull(match[5].str());
    if (info.end < info.begin || index.data_offset_ + info.end > index.file_size_)
      throw std::runtime_error("tensor payload exceeds safetensors file: " + match[1].str());
    index.tensors_.emplace(match[1].str(), std::move(info));
  }
  if (index.tensors_.empty()) throw std::runtime_error("no tensors found in safetensors header");
  return index;
}

bool SafeTensorIndex::contains(const std::string& name) const noexcept {
  return tensors_.find(name) != tensors_.end();
}

const SafeTensorInfo& SafeTensorIndex::at(const std::string& name) const {
  const auto found = tensors_.find(name);
  if (found == tensors_.end()) throw std::out_of_range("missing tensor: " + name);
  return found->second;
}

std::vector<uint8_t> SafeTensorIndex::read_bytes(const std::string& name) const {
  const SafeTensorInfo& info = at(name);
  const uint64_t size = info.end - info.begin;
  std::ifstream input(path_, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open safetensors payload: " + path_);
  input.seekg(static_cast<std::streamoff>(data_offset_ + info.begin));
  std::vector<uint8_t> bytes(static_cast<size_t>(size));
  input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
  if (!input) throw std::runtime_error("truncated safetensors tensor: " + name);
  return bytes;
}

std::vector<float> SafeTensorIndex::read_f32(const std::string& name) const {
  const SafeTensorInfo& info = at(name);
  const std::vector<uint8_t> bytes = read_bytes(name);
  const size_t count = [&] {
    size_t result = 1;
    for (int64_t dimension : info.shape) result *= static_cast<size_t>(dimension);
    return result;
  }();
  std::vector<float> values(count);
  if (info.dtype == "F32") {
    if (bytes.size() != count * sizeof(float)) throw std::runtime_error("F32 tensor byte size mismatch: " + name);
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
  }
  if (info.dtype != "F16" && info.dtype != "BF16")
    throw std::runtime_error("unsupported conversion dtype: " + info.dtype);
  if (bytes.size() != count * sizeof(uint16_t)) throw std::runtime_error("16-bit tensor byte size mismatch: " + name);
  for (size_t i = 0; i < count; ++i) {
    uint16_t bits = 0;
    std::memcpy(&bits, bytes.data() + i * 2, sizeof(bits));
    uint32_t float_bits;
    if (info.dtype == "BF16") {
      float_bits = static_cast<uint32_t>(bits) << 16;
    } else {
      const uint32_t sign = (bits & 0x8000u) << 16;
      const uint32_t exponent = (bits >> 10) & 0x1fu;
      const uint32_t fraction = bits & 0x3ffu;
      if (exponent == 0) {
        float_bits = sign; // Subnormals are negligible for model weights.
      } else if (exponent == 31) {
        float_bits = sign | 0x7f800000u | (fraction << 13);
      } else {
        float_bits = sign | ((exponent + 112u) << 23) | (fraction << 13);
      }
    }
    std::memcpy(&values[i], &float_bits, sizeof(float_bits));
  }
  return values;
}

}  // namespace aicraft
