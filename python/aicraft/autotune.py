import json
from pathlib import Path
from dataclasses import dataclass, asdict

@dataclass
class TuneResult:
    tile_m: int = 16
    tile_n: int = 16
    warps: int = 4
    stages: int = 2
    latency_ms: float = 0.0

class AutotuneCache:
    def __init__(self, path="aicraft_autotune.json"):
        self.path = Path(path); self.data = {}
        if self.path.exists(): self.data = json.loads(self.path.read_text(encoding="utf-8"))
    @staticmethod
    def key(op, shape, dtype, device): return f"{op}|{','.join(map(str, shape))}|{dtype}|{device}"
    def get(self, op, shape, dtype, device):
        x = self.data.get(self.key(op, shape, dtype, device)); return TuneResult(**x) if x else None
    def update(self, op, shape, dtype, device, result):
        key = self.key(op, shape, dtype, device); old = self.get(op, shape, dtype, device)
        if old is None or result.latency_ms < old.latency_ms: self.data[key] = asdict(result)
    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True); self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

def search(cache, op, shape, dtype, device, candidates, measure):
    """Benchmark candidates with ``measure(config)->latency_ms`` and cache the winner."""
    best = None
    for candidate in candidates:
        latency = float(measure(candidate))
        result = TuneResult(**candidate, latency_ms=latency)
        if best is None or latency < best.latency_ms: best = result
    if best is None: raise ValueError("autotune candidate list is empty")
    cache.update(op, shape, dtype, device, best); cache.save(); return best
