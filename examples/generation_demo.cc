#include "aicraft/generation.h"

#include <iostream>

int main() {
  const aicraft::ByteTokenizer tokenizer;
  const std::string suffix = " CUDA";
  aicraft::Generator generator(tokenizer, [suffix, &tokenizer, step = std::size_t{0}](const std::vector<int32_t>&) mutable {
    std::vector<float> logits(258, -1000.0f);
    const int32_t token = step < suffix.size()
        ? static_cast<unsigned char>(suffix[step++]) : tokenizer.eos_id();
    logits[token] = 1.0f;
    return logits;
  });
  std::cout << generator.generate("FlashInferRT", {16, tokenizer.eos_id()}) << '\n';
  return 0;
}
