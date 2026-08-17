import json
from pathlib import Path

class ByteTokenizer:
    """Dependency-free byte tokenizer for demos and service smoke tests."""
    def __init__(self, bos_id=256, eos_id=257): self.bos_id, self.eos_id = bos_id, eos_id
    def encode(self, text, add_bos=True, add_eos=False):
        ids = list(text.encode("utf-8"))
        if add_bos: ids.insert(0, self.bos_id)
        if add_eos: ids.append(self.eos_id)
        return ids
    def decode(self, ids):
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")
    def save(self, path):
        Path(path).write_text(json.dumps({"type": "byte", "bos_id": self.bos_id, "eos_id": self.eos_id}), encoding="utf-8")
    @classmethod
    def load(cls, path):
        x = json.loads(Path(path).read_text(encoding="utf-8")); return cls(x["bos_id"], x["eos_id"])
