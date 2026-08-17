#include "aicraft/qwen_tokenizer.h"

#include <algorithm>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: aicraft_qwen_tokenizer_test <vocab.json> <merges.txt>\n";
    return 1;
  }
  try {
    const auto tokenizer = aicraft::QwenTokenizer::load(argv[1], argv[2]);
    const auto ids = tokenizer.encode("Hello, world!");
    if (ids.empty() || tokenizer.decode(ids) != "Hello, world!") {std::cerr<<"basic mismatch ids=";for(auto id:ids)std::cerr<<id<<',';std::cerr<<" decoded="<<tokenizer.decode(ids)<<'\n';return 2;}
    const auto chat = tokenizer.encode("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n");
    if (chat.size() < 5 || chat.front() != 151644 || std::count(chat.begin(), chat.end(), 151644) != 2 ||
        std::count(chat.begin(), chat.end(), 151645) != 1) return 4;
    struct Case { std::string text; std::vector<int32_t> ids; };
    const std::vector<Case> cases{
      {"Hello, world!",{9707,11,1879,0}},
      {"\xE4\xBD\xA0\xE5\xA5\xBD\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C\xEF\xBC\x81",{108386,3837,99489,6313}},
      {"emoji: \xF0\x9F\x98\x80\xF0\x9F\x9A\x80",{37523,25,90316,145836}},
      {"  leading\tspaces\nnext",{220,6388,1903,27338,198,3600}},
      {"caf\xC3\xA9 na\xC3\xAFve",{924,58858,94880,586}},
      {"a\xCC\x81",{1953}},
      {"<|im_start|>user\n\xE4\xBD\xA0\xE5\xA5\xBD<|im_end|>\n<|im_start|>assistant\n",{151644,872,198,108386,151645,198,151644,77091,198}},
      {"<|vision_start|><|image_pad|><|vision_end|>",{151652,151655,151653}},
      {"<tool_call>{\"name\":\"x\"}</tool_call>",{151657,4913,606,3252,87,9207,151658}},
      {"line\r\nline",{1056,319,1056}},
      {"\xE4\xB8\xAD\xE6\x96\x87 English 123!!!",{104811,6364,220,16,17,18,12069}}
    };
    for(size_t case_index=0;case_index<cases.size();++case_index){const auto&item=cases[case_index];auto actual=tokenizer.encode(item.text);if(actual!=item.ids){std::cerr<<"token mismatch case="<<case_index<<" actual=";for(auto id:actual)std::cerr<<id<<',';std::cerr<<" expected=";for(auto id:item.ids)std::cerr<<id<<',';std::cerr<<'\n';return 5;}}
    if(tokenizer.encode(std::string("\xff",1))!=std::vector<int32_t>{5691})return 7;
    if(tokenizer.decode({187}) != "\xef\xbf\xbd") return 8;
    std::cout << "qwen_tokenizer=OK merges=" << tokenizer.merge_count() << " tokens=" << ids.size()
              << " decoded=" << tokenizer.decode(ids) << " ids=";
    for (const auto id : ids) std::cout << id << ' ';
    std::cout << '\n';
  } catch (const std::exception& error) {
    std::cerr << "qwen tokenizer failed: " << error.what() << '\n';
    return 3;
  }
  return 0;
}
