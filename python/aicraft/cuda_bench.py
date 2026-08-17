import re
import subprocess
from pathlib import Path

def run_benchmark(executable, args=None, timeout=120):
    command = [str(Path(executable)), *(str(value) for value in (args or []))]
    out = subprocess.check_output(command, text=True, timeout=timeout)
    values = {}
    for key, value in re.findall(r"([a-z0-9_]+)=([0-9.eE+-]+)", out): values[key] = float(value)
    if not values: raise RuntimeError(f"unrecognized benchmark output: {out}")
    return values

def measure_executable(executable, metric="gemm_ms", args=None, timeout=120):
    values = run_benchmark(executable, args=args, timeout=timeout)
    if metric not in values: raise KeyError(metric)
    return values[metric]
