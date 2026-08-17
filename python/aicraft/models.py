import numpy as np
from .ir import Graph, Node

def llama_block_graph(hidden=16, intermediate=32, heads=2):
    """Create a small reference Llama-style block graph with external weights."""
    g = Graph(outputs=["out"])
    g.add(Node("Input", name="x"))
    g.add(Node("Input", name="positions"))
    g.add(Node("RoPE", inputs=["x", "positions"], attrs={"theta": 10000.0}, name="q_rope"))
    g.add(Node("RoPE", inputs=["x", "positions"], attrs={"theta": 10000.0}, name="k_rope"))
    g.add(Node("Attention", inputs=["q_rope", "k_rope", "x"], name="attn"))
    g.add(Node("Residual", inputs=["x", "attn"], name="attn_res"))
    g.add(Node("MLP", inputs=["attn_res", "w1", "w2", "w3"], name="mlp"))
    g.add(Node("Residual", inputs=["attn_res", "mlp"], name="out"))
    return g

def random_weights(hidden=16, intermediate=32, seed=0):
    rng = np.random.default_rng(seed)
    return {name: rng.standard_normal(shape).astype(np.float32) / np.sqrt(shape[1])
            for name, shape in {"w1": (intermediate, hidden), "w2": (hidden, intermediate), "w3": (intermediate, hidden)}.items()}
