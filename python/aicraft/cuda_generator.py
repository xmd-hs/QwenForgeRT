"""Adapter that exposes the CUDA Qwen CLI through the service generator API."""

from pathlib import Path
import subprocess
import threading
import re


class GenerationCancelled(RuntimeError):
    pass


class CudaQwenGenerator:
    includes_prompt = False
    def __init__(self, model_dir, executable, timeout_seconds=120, terminate_grace_seconds=1.0):
        self.model_dir = Path(model_dir)
        self.executable = Path(executable)
        self.timeout_seconds = timeout_seconds
        self.terminate_grace_seconds = max(0.0, float(terminate_grace_seconds))
        self._lock = threading.Lock()
        self._processes = {}
        self._cancelled = set()
        self._closed = False
        self._usage = threading.local()
        if not self.model_dir.is_dir():
            raise ValueError(f"CUDA model directory does not exist: {self.model_dir}")
        if not self.executable.is_file():
            raise ValueError(f"CUDA generator executable does not exist: {self.executable}")

    def is_ready(self):
        return not self._closed and self.model_dir.is_dir() and (self.model_dir / "config.json").is_file() and self.executable.is_file()

    def warmup(self):
        from .generation import GenerationConfig
        if not self.is_ready(): raise RuntimeError("CUDA generator is not ready for warmup")
        return self.generate("", GenerationConfig(max_new_tokens=1, temperature=0.0, top_k=0, seed=0))

    def format_chat(self, messages):
        allowed = {"system", "user", "assistant", "tool"}
        parts = []
        for message in messages:
            role = message.get("role")
            content = message.get("content", "")
            if role not in allowed: raise ValueError(f"unsupported chat role: {role}")
            if not isinstance(content, str): raise ValueError("chat message content must be a string")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def generate(self, prompt, config):
        if self._closed: raise RuntimeError("CUDA generator is closed")
        command = [str(self.executable), str(self.model_dir), str(config.max_new_tokens), prompt,
                   str(config.temperature), str(config.top_k), str(config.top_p), str(config.repetition_penalty),
                   str(config.frequency_penalty), str(config.presence_penalty), str(config.seed), *config.stop]
        if config.request_id:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, shell=False)
            with self._lock: self._processes[config.request_id] = process
            cancelled = False
            try:
                stdout, stderr = process.communicate(timeout=self.timeout_seconds)
            except subprocess.TimeoutExpired:
                process.kill(); process.communicate(); raise
            finally:
                with self._lock:
                    self._processes.pop(config.request_id, None)
                    cancelled = config.request_id in self._cancelled
                    self._cancelled.discard(config.request_id)
            if cancelled: raise GenerationCancelled(f"generation request {config.request_id} was cancelled")
            returncode = process.returncode
        else:
            completed = subprocess.run(command, check=False, capture_output=True, text=True,
                                       timeout=self.timeout_seconds, shell=False)
            stdout, stderr, returncode = completed.stdout, completed.stderr, completed.returncode
        if returncode != 0:
            detail = stderr.strip() or stdout.strip() or f"exit code {returncode}"
            raise RuntimeError(f"CUDA generation failed: {detail}")
        prompt_match = re.search(r"prompt_tokens=(\d+)", stdout)
        token_match = re.search(r"(?:^|\s)tokens=([^\r\n]*)", stdout, re.MULTILINE)
        prompt_tokens = int(prompt_match.group(1)) if prompt_match else 0
        completion_tokens = len(token_match.group(1).split()) if token_match and token_match.group(1).strip() else 0
        self._usage.value = {"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens,"total_tokens":prompt_tokens+completion_tokens}
        reason_match = re.search(r"finish_reason=(stop|length)", stdout)
        self._usage.finish_reason = reason_match.group(1) if reason_match else "length"
        for line in reversed(stdout.splitlines()):
            if line.startswith("text="):
                return line[len("text="):]
        raise RuntimeError("CUDA generation output did not contain text=")

    def usage(self):
        return getattr(self._usage, "value", {"prompt_tokens":0,"completion_tokens":0,"total_tokens":0})

    def finish_reason(self):
        return getattr(self._usage, "finish_reason", "length")

    def cancel(self, request_id):
        with self._lock:
            process = self._processes.get(request_id)
            if process is not None and process.poll() is None: self._cancelled.add(request_id)
        if process is None or process.poll() is not None: return False
        process.terminate()
        threading.Thread(target=self._reap_process, args=(process,), daemon=True).start()
        return True

    def _reap_process(self, process):
        try:
            process.wait(timeout=self.terminate_grace_seconds)
        except subprocess.TimeoutExpired:
            if process.poll() is None:
                process.kill()
            process.wait()

    def close(self):
        with self._lock:
            self._closed = True
            processes = list(self._processes.items())
            self._cancelled.update(request_id for request_id, _ in processes)
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
                self._reap_process(process)
