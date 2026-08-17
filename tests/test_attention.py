import sys
sys.path.insert(0, "python")
import numpy as np
from aicraft.kernels import attention

def test_attention_probability_shape():
    q = np.random.randn(1, 2, 4, 8).astype(np.float32)
    k = np.random.randn(1, 2, 4, 8).astype(np.float32)
    v = np.random.randn(1, 2, 4, 8).astype(np.float32)
    y = attention(q, k, v)
    assert y.shape == q.shape
    assert np.isfinite(y).all()
