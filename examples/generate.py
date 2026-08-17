import sys
sys.path.insert(0, "python")
from aicraft.generation import Generator, GenerationConfig
from aicraft.tokenizer import ByteTokenizer
from aicraft.toy_lm import ToyLanguageModel

if __name__ == "__main__":
    print(Generator(ToyLanguageModel(), ByteTokenizer()).generate("AICraft: ", GenerationConfig(max_new_tokens=24)))
