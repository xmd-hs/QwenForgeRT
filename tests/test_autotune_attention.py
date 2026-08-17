import sys
sys.path.insert(0, "python")
from aicraft.compiler import Compiler
from aicraft.ir import Graph, Node
from aicraft.autotune import AutotuneCache, TuneResult

def test_attention_autotune_shape(tmp_path):
    c = AutotuneCache(tmp_path / "tune.json")
    c.update("Attention", (2, 128, 64), "fp16", "cuda:0", TuneResult(warps=8, latency_ms=1))
    g = Graph(outputs=["a"]); g.add(Node("Attention", attrs={"heads":2,"seq":128,"head_dim":64,"dtype":"fp16"}, name="a"))
    assert "autotune Attention" in Compiler("triton", c).compile(g).source
