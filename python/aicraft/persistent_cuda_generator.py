"""Persistent line-protocol adapter for a long-running CUDA model worker."""

import queue
import subprocess
import threading

from .cuda_generator import CudaQwenGenerator, GenerationCancelled


class PersistentCudaQwenGenerator(CudaQwenGenerator):
    def __init__(self, model_dir, executable, timeout_seconds=120, terminate_grace_seconds=1.0, worker_args=()):
        super().__init__(model_dir, executable, timeout_seconds, terminate_grace_seconds)
        self.worker_args = tuple(str(value) for value in worker_args)
        self._worker = None
        self._write_lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._pending = {}
        self._early = {}

    def is_ready(self):
        worker_alive = self._worker is None or self._worker.poll() is None
        return super().is_ready() and worker_alive

    def _start_worker(self):
        with self._start_lock:
            if self._closed: raise RuntimeError("CUDA generator is closed")
            if self._worker is not None and self._worker.poll() is None: return self._worker
            self._worker = subprocess.Popen(
                [str(self.executable), str(self.model_dir), "--worker", *self.worker_args],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", shell=False, bufsize=1,
            )
            ready = self._readline(self._worker).rstrip("\r\n")
            if ready != "READY":
                worker = self._worker; self._stop_worker(worker)
                raise RuntimeError(f"persistent CUDA worker did not become ready: {ready!r}")
            threading.Thread(target=self._reader_loop, args=(self._worker,), daemon=True).start()
            return self._worker

    @staticmethod
    def _hex(value): return value.encode("utf-8").hex()

    def generate(self, prompt, config):
        request_id = config.request_id or "anonymous"
        stops = ",".join(self._hex(stop) for stop in config.stop)
        command = "\t".join(("GENERATE", request_id, str(config.max_new_tokens), str(config.temperature),
                              str(config.top_k), str(config.top_p), str(config.repetition_penalty),
                              str(config.frequency_penalty), str(config.presence_penalty), str(config.seed),
                              self._hex(prompt), stops)) + "\n"
        worker = self._start_worker(); responses = queue.Queue(maxsize=1)
        with self._lock:
            if request_id in self._pending: raise RuntimeError(f"duplicate persistent request ID: {request_id}")
            self._pending[request_id] = responses
            early = self._early.pop(request_id, None)
            if early is not None: responses.put_nowait(early)
        try:
            with self._write_lock: worker.stdin.write(command); worker.stdin.flush()
            try: response = responses.get(timeout=self.timeout_seconds)
            except queue.Empty:
                self.cancel(request_id)
                raise subprocess.TimeoutExpired([str(self.executable), "--worker"], self.timeout_seconds)
        finally:
            with self._lock: self._pending.pop(request_id, None)
        if response.startswith("CANCELLED\t"): raise GenerationCancelled(f"generation request {request_id} was cancelled")
        if not response:
            detail = worker.stderr.read().strip() if worker.poll() is not None else "worker closed its output"
            raise RuntimeError(f"persistent CUDA worker failed: {detail}")
        fields = response.rstrip("\r\n").split("\t")
        if fields[0] == "ERR":
            message = bytes.fromhex(fields[2]).decode("utf-8") if len(fields) > 2 else "unknown worker error"
            raise RuntimeError(f"persistent CUDA worker failed: {message}")
        if len(fields) != 8 or fields[0] != "OK": raise RuntimeError("invalid persistent CUDA worker response")
        prompt_tokens, completion_tokens = int(fields[2]), int(fields[3])
        self._usage.value = {"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens,
                             "total_tokens":prompt_tokens+completion_tokens}
        self._usage.finish_reason = fields[4]
        self._usage.prefix_tokens = int(fields[5])
        return bytes.fromhex(fields[7]).decode("utf-8")

    def prefix_tokens(self):
        return getattr(self._usage,"prefix_tokens",0)

    def _reader_loop(self, worker):
        while worker.poll() is None:
            line = worker.stdout.readline()
            if not line: break
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 2: continue
            with self._lock:
                destination = self._pending.get(fields[1])
                if destination is None: self._early[fields[1]] = line
            if destination is not None:
                try: destination.put_nowait(line)
                except queue.Full: pass
        with self._lock: pending = list(self._pending.values())
        for destination in pending:
            try: destination.put_nowait("")
            except queue.Full: pass

    def _readline(self, worker):
        result = queue.Queue(maxsize=1)
        threading.Thread(target=lambda: result.put(worker.stdout.readline()), daemon=True).start()
        try: return result.get(timeout=self.timeout_seconds)
        except queue.Empty:
            self._stop_worker(worker)
            raise subprocess.TimeoutExpired([str(self.executable), "--worker"], self.timeout_seconds)

    def cancel(self, request_id):
        with self._lock:
            if request_id not in self._pending: return False
            worker = self._worker
        if worker is not None and worker.poll() is None:
            with self._write_lock: worker.stdin.write(f"CANCEL\t{request_id}\n"); worker.stdin.flush()
        return True

    def _stop_worker(self, worker):
        if worker.poll() is None:
            worker.terminate(); self._reap_process(worker)
        if self._worker is worker: self._worker = None

    def close(self):
        with self._lock:
            self._closed = True
            worker = self._worker
        if worker is not None: self._stop_worker(worker)
