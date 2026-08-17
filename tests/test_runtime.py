import sys
sys.path.insert(0, "python")
import numpy as np
from aicraft.service import build_demo_runtime
from aicraft.kv_cache import PagedKVCache
from aicraft.quantization import symmetric_int8, dequantize_int8

def test_runtime_output():
    rt = build_demo_runtime()
    out = rt.run({"x": np.ones((1, 4), dtype=np.float32)})["gelu"]
    assert out.shape == (1, 4)
    assert rt.stats.calls == 1

def test_kv_cache_lifecycle():
    cache = PagedKVCache(4, 16, 2, 8)
    ids = cache.allocate("r1", 17)
    assert len(ids) == 2
    cache.release("r1")
    assert cache.usage()["used_blocks"] == 0

def test_int8_roundtrip():
    x = np.array([-1.0, 0.0, 0.5, 1.0], dtype=np.float32)
    q, scale = symmetric_int8(x)
    assert np.max(np.abs(dequantize_int8(q, scale) - x)) < 0.01
