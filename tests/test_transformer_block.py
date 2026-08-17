import sys
sys.path.insert(0, "python")
import numpy as np
from aicraft.models import llama_block_graph, random_weights
from aicraft.compiler import Compiler
from aicraft.runtime import Runtime

def test_llama_block_reference():
    graph = llama_block_graph()
    rt = Runtime(Compiler().compile(graph))
    weights = random_weights()
    x = np.random.randn(1, 4, 16).astype(np.float32)
    pos = np.arange(4, dtype=np.float32)
    out = rt.run({"x": x, "positions": pos, **weights})["out"]
    assert out.shape == x.shape
    assert np.isfinite(out).all()
