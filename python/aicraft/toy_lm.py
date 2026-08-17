import numpy as np

class ToyLanguageModel:
    """Deterministic tiny model used for end-to-end generation tests."""
    def __init__(self, vocab_size=258): self.vocab_size = vocab_size
    def next_logits(self, ids):
        logits = np.full(self.vocab_size, -10.0, dtype=np.float32)
        # Echo bytes in a predictable cycle; this validates serving, not quality.
        logits[(ids[-1] + 1) % 256] = 10.0
        return logits
