"""Optional PyTorch frontend. It is intentionally import-lazy for CPU-only CI."""
from .ir import Graph, Node

def from_spec(spec):
    """Build IR from a JSON-compatible node specification."""
    return Graph([Node(x["op"], x.get("inputs", []), x.get("attrs", {}), x["name"]) for x in spec["nodes"]], spec.get("outputs", []))

def from_torch_export(exported):
    """Translate a small subset of torch.export nodes; extend op registry per model."""
    graph = Graph()
    for n in exported.graph_module.graph.nodes:
        if n.op == "placeholder":
            graph.add(Node("Input", name=n.name))
        elif n.op == "call_function":
            target = str(n.target)
            op = "GELU" if "gelu" in target else "Add" if "add" in target else "CallFunction"
            inputs = [x.name for x in n.args if hasattr(x, "name")]
            graph.add(Node(op, inputs=inputs, name=n.name))
        elif n.op == "output":
            graph.outputs = [x.name for x in n.args[0] if hasattr(x, "name")]
    return graph
