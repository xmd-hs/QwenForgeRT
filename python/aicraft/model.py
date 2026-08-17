import numpy as np
from .kernels import attention, mlp, residual, rope, rms_norm

class TransformerBlock:
    def __init__(self, weights, eps=1e-6):
        self.w = weights; self.eps = eps

    def forward(self, x, positions):
        h = rms_norm(x, self.w["ln1"], self.eps)
        q = np.matmul(h, self.w["q"].T).reshape(*h.shape[:-1], self.w["q"].shape[0] // 8, 8)
        k = np.matmul(h, self.w["k"].T).reshape(*h.shape[:-1], self.w["k"].shape[0] // 8, 8)
        v = np.matmul(h, self.w["v"].T).reshape(*h.shape[:-1], self.w["v"].shape[0] // 8, 8)
        q = np.swapaxes(rope(q, positions), -3, -2)
        k = np.swapaxes(rope(k, positions), -3, -2)
        v = np.swapaxes(v, -3, -2)
        a = attention(q, k, v)
        a = np.swapaxes(a, -3, -2)
        a = np.matmul(a.reshape(*h.shape[:-1], -1), self.w["o"].T)
        h = residual(x, a)
        m = mlp(rms_norm(h, self.w["ln2"], self.eps), self.w["w1"], self.w["w2"], self.w["w3"])
        return residual(h, m)

class TransformerModel:
    def __init__(self, layers): self.layers = layers
    def forward(self, x, positions):
        for layer in self.layers: x = layer.forward(x, positions)
        return x
