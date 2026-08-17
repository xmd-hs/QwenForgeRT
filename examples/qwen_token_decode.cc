#include "aicraft/qwen_tokenizer.h"

#include <filesystem>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) return 1;
  try {
    const auto tokenizer = aicraft::QwenTokenizer::load_vocab((std::filesystem::path(argv[1]) / "vocab.json").string());
    const auto encoded = tokenizer.encode_bytes("Hi", true);
    std::cout << "qwen_token_decode=OK vocab=" << tokenizer.vocab_size() << " text="
              << tokenizer.decode_token(std::stoi(argv[2])) << " byte_tokens=" << encoded.size() << '\n';
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 2; }
  return 0;
}
