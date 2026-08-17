import math

def gelu(x):
    """Reference GELU; accepts scalars or numpy arrays."""
    try:
        import numpy as np
        return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))
    except ImportError:
        return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))

def rms_norm(x, weight, eps=1e-6):
    try:
        import numpy as np
        y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        return y * weight
    except ImportError:
        raise RuntimeError("rms_norm requires numpy for the reference backend")

def attention(q, k, v, scale=None):
    """Reference scaled dot-product attention, shape [..., seq, head]."""
    import numpy as np
    scale = scale or (1.0 / math.sqrt(q.shape[-1]))
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    return np.matmul(probs, v)

def rope(x, positions, theta=10000.0):
    """Apply rotary position embedding to [..., seq, heads, head_dim]."""
    import numpy as np
    d = x.shape[-1]
    half = d // 2
    inv = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) / half))
    pos = np.asarray(positions, dtype=np.float32)
    # Align positions with the sequence axis for [batch, seq, heads, dim].
    while pos.ndim < x.ndim - 2: pos = np.expand_dims(pos, axis=0)
    pos = np.expand_dims(pos, axis=-1)
    if x.ndim >= 4: pos = np.expand_dims(pos, axis=-2)
    angles = pos * inv
    c, s = np.cos(angles), np.sin(angles)
    a, b = x[..., :half], x[..., half:2 * half]
    return np.concatenate((a * c - b * s, a * s + b * c, x[..., 2 * half:]), axis=-1)

def residual(x, update):
    return x + update

def mlp(x, w1, w2, w3):
    """SwiGLU MLP: down(silu(gate(x)) * up(x))."""
    import numpy as np
    gate = np.matmul(x, w1.T)
    up = np.matmul(x, w3.T)
    silu = gate / (1.0 + np.exp(-gate))
    return np.matmul(silu * up, w2.T)
