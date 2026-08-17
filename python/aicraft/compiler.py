from dataclasses import dataclass
from .ir import Graph
from .passes import optimize

@dataclass
class CompiledGraph:
    graph: Graph
    backend: str
    source: str

class Compiler:
    def __init__(self, backend="reference", autotune_cache=None):
        self.backend = backend
        self.autotune_cache = autotune_cache

    def compile(self, graph: Graph) -> CompiledGraph:
        optimized = optimize(graph)
        tune = None
        tunes = []
        if self.autotune_cache:
            gemm = next((n for n in optimized.nodes if n.op in ("GEMM", "Linear")), None)
            if gemm:
                shape = tuple(gemm.attrs.get(k, 0) for k in ("M", "N", "K"))
                tune = self.autotune_cache.get("GEMM", shape, gemm.attrs.get("dtype", "fp32"), gemm.attrs.get("device", "cuda:0"))
            attn = next((n for n in optimized.nodes if n.op == "Attention"), None)
            if attn:
                shape = tuple(attn.attrs.get(k, 0) for k in ("heads", "seq", "head_dim"))
                x = self.autotune_cache.get("Attention", shape, attn.attrs.get("dtype", "fp32"), attn.attrs.get("device", "cuda:0"))
                if x: tunes.append(("Attention", x))
            kv = next((n for n in optimized.nodes if n.op in ("KVAppend", "KVRead")), None)
            if kv:
                shape = tuple(kv.attrs.get(k, 0) for k in ("tokens", "heads", "head_dim"))
                x = self.autotune_cache.get(kv.op, shape, kv.attrs.get("dtype", "fp32"), kv.attrs.get("device", "cuda:0"))
                if x: tunes.append((kv.op, x))
        if self.backend == "triton":
            source = "# Triton lowering placeholder\n# fused kernels: " + ", ".join(n.name for n in optimized.nodes if n.attrs.get("fused"))
            if tune: source += f"\n# autotune: {tune}"
            for name, value in tunes: source += f"\n# autotune {name}: {value}"
        elif self.backend == "cuda":
            source = "// CUDA lowering placeholder\n// backend ABI is stable; implement kernel launch here"
        else:
            source = "reference backend: execute nodes with NumPy/PyTorch"
        return CompiledGraph(optimized, self.backend, source)
