import sys
sys.path.insert(0, "python")
from aicraft.cuda_bench import run_benchmark

def test_benchmark_parser(monkeypatch):
    monkeypatch.setattr("subprocess.check_output", lambda *a, **k: "gemm_ms=0.25 gemm_tflops=1.2 rmsnorm_ms=0.01\n")
    x = run_benchmark("fake.exe")
    assert x["gemm_ms"] == 0.25 and x["gemm_tflops"] == 1.2
