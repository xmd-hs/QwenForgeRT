import subprocess
import sys

sys.path.insert(0, "python")
from aicraft.cuda_bench import run_benchmark


def test_cuda_benchmark_forwards_arguments_and_timeout(monkeypatch):
    observed = {}
    def fake_check_output(command, **kwargs):
        observed["command"] = command; observed.update(kwargs)
        return "qwen_fp16_decode_benchmark=OK avg_ms=12.5 p50_ms=12.0 p95_ms=13.0 tokens_per_s=80\n"
    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    values = run_benchmark("bench.exe", ["model", 16], timeout=7)
    assert observed["command"] == ["bench.exe", "model", "16"]
    assert observed["timeout"] == 7
    assert values["avg_ms"] == 12.5
    assert values["p50_ms"] == 12.0
    assert values["p95_ms"] == 13.0
