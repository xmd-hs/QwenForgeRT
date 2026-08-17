from .ir import Graph, Node

def constant_fold(graph: Graph) -> Graph:
    # Keep this pass deliberately conservative: it folds scalar Add only.
    values = {}
    out = Graph(outputs=list(graph.outputs))
    referenced_names = {x for n in graph.nodes for x in n.inputs}
    for n in graph.nodes:
        if n.op == "Const":
            values[n.name] = n.attrs.get("value")
            if n.name in referenced_names or n.name in graph.outputs:
                out.add(n)
        elif n.op == "Add" and all(x in values for x in n.inputs):
            values[n.name] = values[n.inputs[0]] + values[n.inputs[1]]
        else:
            out.add(n)
    for name, value in values.items():
        if name in graph.outputs and not any(n.name == name for n in out.nodes):
            out.add(Node("Const", attrs={"value": value}, name=name))
    return out

def fuse_linear_bias_gelu(graph: Graph) -> Graph:
    """Fuse Linear -> Add(bias) -> GELU into one backend-friendly op."""
    by_name = {n.name: n for n in graph.nodes}
    consumed = set()
    out = Graph(outputs=list(graph.outputs))
    for n in graph.nodes:
        if n.name in consumed:
            continue
        if n.op == "Linear" and n.name in by_name:
            add = next((x for x in graph.nodes if x.op == "Add" and n.name in x.inputs), None)
            gelu = next((x for x in graph.nodes if x.op == "GELU" and add and add.name in x.inputs), None)
            if add and gelu:
                out.add(Node("FusedLinearBiasGELU", inputs=n.inputs + [add.inputs[1]], attrs={**n.attrs, "fused": True}, name=gelu.name))
                consumed.update({n.name, add.name, gelu.name})
                continue
        out.add(n)
    return out

def optimize(graph: Graph) -> Graph:
    return fuse_linear_bias_gelu(constant_fold(graph))
