import json
from pathlib import Path
import statistics

def check_compatibility(current, baseline):
    issues = {}
    current_command, baseline_command = current.get("command"), baseline.get("command")
    if bool(current_command) != bool(baseline_command):
        issues["command_metadata"] = {"baseline_present": bool(baseline_command), "current_present": bool(current_command)}
    elif current_command and baseline_command:
        current_shape = [Path(current_command[0]).name, *current_command[1:]]
        baseline_shape = [Path(baseline_command[0]).name, *baseline_command[1:]]
        if current_shape != baseline_shape:
            issues["command"] = {"baseline": baseline_shape, "current": current_shape}
    current_gpus, baseline_gpus = current.get("gpus"), baseline.get("gpus")
    if bool(current_gpus) != bool(baseline_gpus):
        issues["gpu_metadata"] = {"baseline_present": bool(baseline_gpus), "current_present": bool(current_gpus)}
    elif current_gpus and baseline_gpus:
        current_devices = [(gpu.get("name"), gpu.get("memory_mib")) for gpu in current_gpus]
        baseline_devices = [(gpu.get("name"), gpu.get("memory_mib")) for gpu in baseline_gpus]
        if current_devices != baseline_devices:
            issues["gpus"] = {"baseline": baseline_devices, "current": current_devices}
    return issues

def percentiles(samples):
    if not samples: raise ValueError("samples cannot be empty")
    xs = sorted(float(x) for x in samples)
    def q(p): return xs[min(len(xs)-1, int(round((len(xs)-1)*p)))]
    return {"p50": q(.50), "p95": q(.95), "p99": q(.99), "mean": statistics.fmean(xs)}

def check_regression(current, baseline, max_slowdown=0.05):
    def flatten(d, prefix=""):
        out = {}
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict): out.update(flatten(v, key))
            elif isinstance(v, (int, float)): out[key] = v
        return out
    current, baseline = flatten(current), flatten(baseline)
    failures = {}
    for key, old in baseline.items():
        if key not in current: continue
        if "tokens_per_s" in key or key.endswith("throughput"):
            if current[key] < old * (1 - max_slowdown): failures[key] = {"baseline": old, "current": current[key]}
        elif "ms" in key or "mib" in key or key.endswith(("p50", "p95", "p99")):
            if current[key] > old * (1 + max_slowdown): failures[key] = {"baseline": old, "current": current[key]}
    return failures

def save_json(data, path): Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

def load_json(path): return json.loads(Path(path).read_text(encoding="utf-8"))
