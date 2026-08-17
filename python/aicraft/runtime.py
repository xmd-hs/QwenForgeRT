"""Small runtime executor with tracing and backend fallback."""
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Dict

@dataclass
class RuntimeStats:
    calls: int = 0
    total_ms: float = 0.0
    op_ms: Dict[str, float] = field(default_factory=dict)

    @property
    def avg_ms(self):
        return self.total_ms / self.calls if self.calls else 0.0

class Runtime:
    def __init__(self, compiled):
        self.compiled = compiled
        self.stats = RuntimeStats()

    def run(self, feeds: Dict[str, Any]) -> Dict[str, Any]:
        values = dict(feeds)
        started = perf_counter()
        for node in self.compiled.graph.nodes:
            t0 = perf_counter()
            if node.op in ("Input", "Const"):
                values.setdefault(node.name, node.attrs.get("value"))
            elif node.op == "Add":
                values[node.name] = values[node.inputs[0]] + values[node.inputs[1]]
            elif node.op == "GELU":
                from .kernels import gelu
                values[node.name] = gelu(values[node.inputs[0]])
            elif node.op == "RMSNorm":
                from .kernels import rms_norm
                values[node.name] = rms_norm(values[node.inputs[0]], values[node.inputs[1]])
            elif node.op == "Attention":
                from .kernels import attention
                values[node.name] = attention(*(values[x] for x in node.inputs))
            elif node.op == "RoPE":
                from .kernels import rope
                values[node.name] = rope(values[node.inputs[0]], values[node.inputs[1]], node.attrs.get("theta", 10000.0))
            elif node.op == "Residual":
                from .kernels import residual
                values[node.name] = residual(values[node.inputs[0]], values[node.inputs[1]])
            elif node.op == "MLP":
                from .kernels import mlp
                values[node.name] = mlp(*(values[x] for x in node.inputs))
            elif node.op == "TopKExperts":
                # Reference MoE routing: return selected expert ids and weights.
                import numpy as np
                logits = np.asarray(values[node.inputs[0]])
                k = int(node.attrs.get("k", 2))
                ids = np.argsort(logits, axis=-1)[..., -k:][..., ::-1]
                selected = np.take_along_axis(logits, ids, axis=-1)
                selected = np.exp(selected - np.max(selected, axis=-1, keepdims=True))
                weights = selected / np.sum(selected, axis=-1, keepdims=True)
                values[node.name] = (ids, weights)
            elif node.op == "FusedLinearBiasGELU":
                import numpy as np
                from .kernels import gelu
                x = values[node.inputs[0]]
                weight = node.attrs.get("weight")
                bias = values[node.inputs[1]]
                if weight is None:
                    raise ValueError("FusedLinearBiasGELU requires attrs['weight'] in reference runtime")
                values[node.name] = gelu(np.matmul(x, weight.T) + bias)
            elif node.op == "Linear":
                import numpy as np
                values[node.name] = np.matmul(values[node.inputs[0]], node.attrs["weight"].T)
            else:
                raise NotImplementedError(f"runtime op not implemented: {node.op}")
            self.stats.op_ms[node.op] = self.stats.op_ms.get(node.op, 0.0) + (perf_counter() - t0) * 1000
        self.stats.calls += 1
        self.stats.total_ms += (perf_counter() - started) * 1000
        return {name: values[name] for name in self.compiled.graph.outputs}
