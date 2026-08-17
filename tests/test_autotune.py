import sys
sys.path.insert(0, "python")
from aicraft.autotune import AutotuneCache, TuneResult

def test_autotune_keeps_fastest(tmp_path):
    c = AutotuneCache(tmp_path / "tune.json")
    c.update("GEMM", (128,128,128), "fp32", "cuda:0", TuneResult(latency_ms=2))
    c.update("GEMM", (128,128,128), "fp32", "cuda:0", TuneResult(latency_ms=1))
    c.save(); assert c.get("GEMM", (128,128,128), "fp32", "cuda:0").latency_ms == 1
