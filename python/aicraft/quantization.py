import numpy as np

def symmetric_int8(weights):
    weights = np.asarray(weights, dtype=np.float32)
    scale = max(float(np.max(np.abs(weights))) / 127.0, 1e-12)
    return np.round(weights / scale).clip(-127, 127).astype(np.int8), scale

def dequantize_int8(values, scale):
    return np.asarray(values, dtype=np.float32) * float(scale)

def max_abs_error(reference, actual):
    return float(np.max(np.abs(np.asarray(reference) - np.asarray(actual))))
