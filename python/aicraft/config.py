from dataclasses import dataclass, asdict
import json
from pathlib import Path

@dataclass
class ModelConfig:
    model_type: str = "aicraft-transformer"
    vocab_size: int = 32000
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_layers: int = 32
    num_heads: int = 32
    max_seq_len: int = 4096
    dtype: str = "float16"

    def save(self, path): Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
    @classmethod
    def load(cls, path): return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
