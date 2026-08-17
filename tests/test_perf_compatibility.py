import sys
sys.path.insert(0, "python")
from aicraft.perf import check_compatibility


def test_performance_reports_require_same_shape_and_gpu():
    baseline = {"command": ["decode.exe", "model", "16"], "gpus": [{"name": "GPU-A", "memory_mib": 8192}]}
    assert check_compatibility({"command": ["decode.exe", "model", "16"], "gpus": [{"name": "GPU-A", "memory_mib": 8192}]}, baseline) == {}
    issues = check_compatibility({"command": ["prefill.exe", "model", "8"], "gpus": [{"name": "GPU-B", "memory_mib": 16384}]}, baseline)
    assert "command" in issues and "gpus" in issues
    missing = check_compatibility({"command": ["decode.exe", "model", "16"], "gpus": [{"name": "GPU-A", "memory_mib": 8192}]}, {})
    assert "command_metadata" in missing and "gpu_metadata" in missing
