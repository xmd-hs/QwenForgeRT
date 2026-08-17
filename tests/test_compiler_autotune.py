import sys
sys.path.insert(0, "python")
from aicraft.compiler import Compiler
from aicraft.ir import Graph, Node
from aicraft.autotune import AutotuneCache, TuneResult

def test_compiler_uses_real_gemm_shape(tmp_path):
    cache = AutotuneCache(tmp_path / "tune.json")
    cache.update("GEMM", (32, 64, 16), "fp32", "cuda:0", TuneResult(tile_m=32, latency_ms=1))
    g = Graph(outputs=["y"]); g.add(Node("GEMM", attrs={"M":32,"N":64,"K":16}, name="y"))
    result = Compiler("triton", cache).compile(g)
    assert "tile_m=32" in result.source
