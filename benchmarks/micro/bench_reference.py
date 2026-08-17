import sys, time
sys.path.insert(0, "python")
import numpy as np
from aicraft import Graph, Node, Compiler
from aicraft.runtime import Runtime

def main():
    hidden = 1024
    g = Graph(outputs=["gelu"])
    g.add(Node("Input", name="x"))
    g.add(Node("Const", attrs={"value": np.zeros(hidden, dtype=np.float32)}, name="bias"))
    g.add(Node("Linear", inputs=["x"], attrs={"weight": np.eye(hidden, dtype=np.float32)}, name="linear"))
    g.add(Node("Add", inputs=["linear", "bias"], name="add"))
    g.add(Node("GELU", inputs=["add"], name="gelu"))
    rt = Runtime(Compiler().compile(g)); x = np.random.randn(8, hidden).astype(np.float32)
    for _ in range(5): rt.run({"x": x})
    t0 = time.perf_counter()
    for _ in range(20): rt.run({"x": x})
    print({"avg_ms": (time.perf_counter() - t0) * 1000 / 20, "calls": rt.stats.calls})

if __name__ == "__main__": main()
