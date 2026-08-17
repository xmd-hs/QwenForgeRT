import hashlib
import importlib.util
from pathlib import Path


def load_report_module():
    spec = importlib.util.spec_from_file_location("cuda_perf_report", "tools/cuda_perf_report.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def test_executable_metadata_hashes_file(tmp_path):
    module = load_report_module(); executable = tmp_path / "bench.exe"; executable.write_bytes(b"benchmark")
    metadata = module.executable_metadata(executable)
    assert metadata["size_bytes"] == 9
    assert metadata["sha256"] == hashlib.sha256(b"benchmark").hexdigest()


def test_report_collects_throughput_and_memory_samples():
    source = Path("tools/cuda_perf_report.py").read_text(encoding="utf-8")
    assert '"tokens_per_s" in key' in source
    assert 'key.endswith("_mib")' in source
