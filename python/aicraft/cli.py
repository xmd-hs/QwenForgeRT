import argparse, json
from .compiler import Compiler
from .ir import Graph, Node

def demo():
    g = Graph(outputs=["gelu"])
    g.add(Node("Input", name="x"))
    g.add(Node("Const", attrs={"value": 1}, name="bias"))
    g.add(Node("Linear", inputs=["x"], attrs={"out_features": 4096}, name="linear"))
    g.add(Node("Add", inputs=["linear", "bias"], name="add"))
    g.add(Node("GELU", inputs=["add"], name="gelu"))
    result = Compiler("triton").compile(g)
    print(json.dumps({"backend": result.backend, "graph": result.graph.to_dict(), "source": result.source}, indent=2))

def main():
    p = argparse.ArgumentParser(prog="aicraft")
    p.add_argument("command", choices=["demo"])
    args = p.parse_args()
    if args.command == "demo": demo()

if __name__ == "__main__": main()
