from collections import deque
from dataclasses import dataclass, field
import threading
import time

@dataclass
class Request:
    request_id: str
    tokens: list
    max_new_tokens: int = 1
    generated: list = field(default_factory=list)
    state: str = "queued"
    created_at: float = field(default_factory=time.time)
    finished_at: float = 0.0

class ContinuousBatchScheduler:
    """Thread-safe token-step scheduler that admits new work between decode rounds."""
    def __init__(self, max_batch_size=8):
        self.max_batch_size = max(1, int(max_batch_size))
        self.queue = deque()
        self.active = {}
        self.completed = {}
        self._queued_ids = set()
        self._lock = threading.RLock()

    def submit(self, request):
        if request.max_new_tokens < 1: raise ValueError("max_new_tokens must be positive")
        with self._lock:
            if request.request_id in self.active: raise ValueError("duplicate request id")
            request.state = "queued"; self.queue.append(request); self._queued_ids.add(request.request_id)
            self.active[request.request_id] = request
        return request

    def next_batch(self):
        with self._lock:
            batch = []
            while self.queue and len(batch) < self.max_batch_size:
                request = self.queue.popleft(); self._queued_ids.discard(request.request_id)
                if request.state != "queued" or request.request_id not in self.active: continue
                request.state = "running"; batch.append(request)
            return batch

    def complete(self, request_id, tokens):
        with self._lock:
            request = self.active.get(request_id)
            if request is None: raise KeyError(request_id)
            if request.state != "running": raise RuntimeError("request is not running")
            remaining = request.max_new_tokens - len(request.generated)
            request.generated.extend(list(tokens)[:remaining])
            if len(request.generated) >= request.max_new_tokens:
                request.state = "finished"; request.finished_at = time.time()
                self.active.pop(request_id, None); self.completed[request_id] = request
            else:
                request.state = "queued"; self.queue.append(request); self._queued_ids.add(request_id)
            return request

    def cancel(self, request_id):
        with self._lock:
            request = self.active.pop(request_id, None)
            if request is None: return None
            request.state = "cancelled"; request.finished_at = time.time()
            self._queued_ids.discard(request_id); self.completed[request_id] = request
            return request

    def snapshot(self):
        with self._lock:
            return {"queued":len(self._queued_ids), "active":len(self.active), "completed":len(self.completed)}
