import argparse

import pytest

from aicraft.service import estimate_model_memory_mib, parse_cuda_model_spec


def test_parse_cuda_model_spec():
    name, path = parse_cuda_model_spec("qwen=D:/models/qwen")
    assert name == "qwen" and str(path).replace("\\", "/") == "D:/models/qwen"
    for invalid in ("qwen", "=model", "qwen="):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_cuda_model_spec(invalid)


def test_estimate_model_memory_uses_all_weight_shards(tmp_path):
    (tmp_path / "a.safetensors").write_bytes(b"x" * 1024)
    shard = tmp_path / "shards"
    shard.mkdir()
    (shard / "b.safetensors").write_bytes(b"x" * 3072)
    (tmp_path / "ignored.bin").write_bytes(b"x" * 8192)
    assert estimate_model_memory_mib(tmp_path, 2.0) == pytest.approx(8192 / (1024 * 1024))


def test_estimate_model_memory_validates_inputs(tmp_path):
    with pytest.raises(ValueError, match="没有 safetensors"):
        estimate_model_memory_mib(tmp_path)
    with pytest.raises(ValueError, match="大于 0"):
        estimate_model_memory_mib(tmp_path, 0)
