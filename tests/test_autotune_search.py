import sys
sys.path.insert(0, "python")
from aicraft.autotune import AutotuneCache, search

def test_search_caches_fastest(tmp_path):
    c = AutotuneCache(tmp_path / "tune.json")
    candidates = [{"tile_m": 16}, {"tile_m": 32}]
    best = search(c, "GEMM", (1,2,3), "fp32", "cuda:0", candidates, lambda x: 2 if x["tile_m"] == 16 else 1)
    assert best.tile_m == 32
