from pathlib import Path
import numpy as np

def load_checkpoint(path):
    """Load NPZ, or safetensors when the optional package is installed."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as f: return {k: f[k] for k in f.files}
    if path.suffix == ".safetensors":
        try:
            from safetensors.numpy import load_file
        except ImportError as exc:
            raise RuntimeError("install safetensors to load this checkpoint") from exc
        return load_file(str(path))
    raise ValueError(f"unsupported checkpoint format: {path.suffix}")
