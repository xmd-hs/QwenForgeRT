import argparse, hashlib, json, platform, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, "python")
from aicraft.cuda_bench import run_benchmark
from aicraft.perf import percentiles, save_json

def executable_metadata(path):
    resolved = Path(path).resolve()
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""): digest.update(chunk)
    return {"path": str(resolved), "size_bytes": resolved.stat().st_size, "sha256": digest.hexdigest()}

def gpu_metadata():
    try:
        output = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                          "--format=csv,noheader,nounits"], text=True, timeout=10)
        devices = []
        for line in output.splitlines():
            if not line.strip(): continue
            name, driver, memory = (part.strip() for part in line.split(",", 2))
            devices.append({"name": name, "driver_version": driver, "memory_mib": float(memory)})
        return devices
    except (OSError, subprocess.SubprocessError, ValueError):
        return []

def main():
    p=argparse.ArgumentParser();p.add_argument("--exe",required=True);p.add_argument("--out",default="current.json");p.add_argument("--runs",type=int,default=5);p.add_argument("--arg",action="append",default=[]);p.add_argument("--timeout",type=float,default=120);a=p.parse_args()
    samples={}; last={}
    for _ in range(a.runs):
        last=run_benchmark(a.exe,args=a.arg,timeout=a.timeout)
        for key, value in last.items():
            if key.endswith("_ms") or "tokens_per_s" in key or key.endswith("_mib"):
                samples.setdefault(key, []).append(value)
    report={key: percentiles(values) for key, values in samples.items()}
    report.update({"last": last, "command": [a.exe, *a.arg], "executable": executable_metadata(a.exe),
                   "gpus": gpu_metadata(), "platform": platform.platform(), "timestamp": time.time()})
    save_json(report,a.out); print(json.dumps(report,indent=2)); return 0
if __name__ == "__main__": raise SystemExit(main())
