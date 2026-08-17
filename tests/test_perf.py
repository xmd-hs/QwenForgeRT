import sys
sys.path.insert(0, "python")
from aicraft.perf import percentiles, check_regression

def test_percentiles_and_regression():
    x = percentiles([1,2,3,4,5]); assert x["p50"] == 3
    assert "p95" in x and check_regression({"p95": 1.2}, {"p95": 1})
    failures = check_regression({"tokens_per_s":90,"gpu_used_mib":110}, {"tokens_per_s":100,"gpu_used_mib":100}, .05)
    assert "tokens_per_s" in failures and "gpu_used_mib" in failures
