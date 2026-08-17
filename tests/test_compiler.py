import sys
sys.path.insert(0, "python")
from aicraft import Graph, Node, Compiler

def test_fuses_linear_bias_gelu():
    g = Graph(outputs=["gelu"])
    g.add(Node("Input", name="x"))
    g.add(Node("Const", attrs={"value": 1}, name="bias"))
    g.add(Node("Linear", inputs=["x"], name="linear"))
    g.add(Node("Add", inputs=["linear", "bias"], name="add"))
    g.add(Node("GELU", inputs=["add"], name="gelu"))
    c = Compiler("reference").compile(g)
    assert any(n.op == "FusedLinearBiasGELU" for n in c.graph.nodes)

def test_kernel_reference():
    import numpy as np
    from aicraft.kernels import rms_norm
    x = np.ones((2, 4), dtype=np.float32)
    y = rms_norm(x, np.ones(4, dtype=np.float32))
    assert np.allclose(y, 1.0, atol=1e-4)
