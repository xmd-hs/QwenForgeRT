import subprocess
import sys
from pathlib import Path
import pytest

sys.path.insert(0, "python")
from aicraft.cuda_generator import CudaQwenGenerator, GenerationCancelled
from aicraft.generation import GenerationConfig


def test_cuda_generator_parses_cli_text(monkeypatch, tmp_path):
    executable = tmp_path / "generator.exe"; executable.write_bytes(b"")
    model = tmp_path / "model"; model.mkdir()
    def fake_run(command, **kwargs):
        assert command[1] == str(model)
        assert command[10] == "17"
        assert kwargs["shell"] is False
        return subprocess.CompletedProcess(command, 0, "qwen_fp16_generation=OK prompt_tokens=3 finish_reason=stop tokens=10 11\ntext= answer\n", "")
    monkeypatch.setattr(subprocess, "run", fake_run)
    generator = CudaQwenGenerator(model, executable)
    assert generator.generate("prompt", GenerationConfig(max_new_tokens=2, seed=17)) == " answer"
    assert generator.usage() == {"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}
    assert generator.finish_reason() == "stop"


def test_cuda_generator_cancels_active_process(tmp_path):
    executable = tmp_path / "generator.exe"; executable.write_bytes(b"")
    model = tmp_path / "model"; model.mkdir()
    generator = CudaQwenGenerator(model, executable)
    class Process:
        terminated = False
        killed = False
        def poll(self): return None
        def terminate(self): self.terminated = True
        def wait(self, timeout=None): return 0
    process = Process(); generator._processes["request"] = process
    assert generator.cancel("request") is True
    assert process.terminated is True
    assert generator.cancel("missing") is False


def test_cancelled_generation_raises_distinct_error(monkeypatch, tmp_path):
    executable = tmp_path / "generator.exe"; executable.write_bytes(b"")
    model = tmp_path / "model"; model.mkdir(); generator = CudaQwenGenerator(model, executable)
    class Process:
        returncode = -1
        def poll(self): return None
        def terminate(self): pass
        def wait(self, timeout=None): return 0
        def communicate(self, timeout=None): generator.cancel("request"); return "", ""
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: Process())
    with pytest.raises(GenerationCancelled):
        generator.generate("prompt", GenerationConfig(request_id="request"))


def test_close_terminates_processes_and_disables_readiness(tmp_path):
    executable = tmp_path / "generator.exe"; executable.write_bytes(b"")
    model = tmp_path / "model"; model.mkdir(); (model / "config.json").write_text("{}")
    generator = CudaQwenGenerator(model, executable)
    class Process:
        terminated = False
        killed = False
        def poll(self): return None
        def terminate(self): self.terminated = True
        def wait(self, timeout=None): return 0
    process = Process(); generator._processes["request"] = process
    assert generator.is_ready() is True
    generator.close()
    assert process.terminated is True
    assert generator.is_ready() is False


def test_close_force_kills_process_after_grace_period(tmp_path):
    executable = tmp_path / "generator.exe"; executable.write_bytes(b"")
    model = tmp_path / "model"; model.mkdir(); (model / "config.json").write_text("{}")
    generator = CudaQwenGenerator(model, executable, terminate_grace_seconds=0)

    class Process:
        terminated = False
        killed = False
        def poll(self): return None if not self.killed else -9
        def terminate(self): self.terminated = True
        def kill(self): self.killed = True
        def wait(self, timeout=None):
            if not self.killed: raise subprocess.TimeoutExpired("generator", timeout)
            return -9

    process = Process(); generator._processes["request"] = process
    generator.close()
    assert process.terminated is True
    assert process.killed is True


def test_cuda_generator_warmup_runs_one_greedy_token(monkeypatch, tmp_path):
    executable = tmp_path / "generator.exe"; executable.write_bytes(b"")
    model = tmp_path / "model"; model.mkdir(); (model / "config.json").write_text("{}")
    observed = {}
    def fake_run(command, **kwargs):
        observed["command"] = command
        return subprocess.CompletedProcess(command, 0, "text= warm\n", "")
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert CudaQwenGenerator(model, executable).warmup() == " warm"
    assert observed["command"][2:] == ["1", "", "0.0", "0", "1.0", "1.0", "0.0", "0.0", "0"]


def test_cuda_generator_formats_qwen_chatml(tmp_path):
    executable = tmp_path / "generator.exe"; executable.write_bytes(b"")
    model = tmp_path / "model"; model.mkdir()
    prompt = CudaQwenGenerator(model, executable).format_chat([
        {"role":"system","content":"Be concise."},{"role":"user","content":"Hello"}
    ])
    assert prompt == "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
