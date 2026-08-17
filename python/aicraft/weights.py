import json
from pathlib import Path
import numpy as np

def save_weights(weights, path):
    path = Path(path)
    np.savez(path, **weights)
    meta = {"format": "aicraft.npz", "keys": list(weights), "version": 1}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

def load_weights(path):
    with np.load(path) as data:
        return {k: data[k] for k in data.files}
