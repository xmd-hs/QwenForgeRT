import sys
sys.path.insert(0, "python")
from aicraft.generation import Generator, GenerationConfig
from aicraft.tokenizer import ByteTokenizer
from aicraft.toy_lm import ToyLanguageModel

def test_end_to_end_generation():
    tok = ByteTokenizer(); text = Generator(ToyLanguageModel(), tok).generate("A", GenerationConfig(max_new_tokens=2))
    assert text.startswith("A")
    assert len(text) >= 2

def test_penalties_change_greedy_repeated_token():
    class Model:
        def next_logits(self, ids): return [0.0, 4.0, 3.5]
    class Tokenizer:
        eos_id = 99
        def encode(self, text): return [1]
        def decode(self, ids): return ids
    assert Generator(Model(), Tokenizer()).generate("x", GenerationConfig(max_new_tokens=1, repetition_penalty=2.0)) == [1, 2]

def test_top_p_is_deterministic_and_truncates_tail():
    class Model:
        def next_logits(self, ids): return [4.0, 3.0, 0.0]
    class Tokenizer:
        eos_id = 99
        def encode(self, text): return []
        def decode(self, ids): return ids
    config = GenerationConfig(max_new_tokens=3, temperature=0.7, top_p=0.5, seed=7)
    first = Generator(Model(), Tokenizer()).generate("", config)
    second = Generator(Model(), Tokenizer()).generate("", config)
    assert first == second == [0, 0, 0]
