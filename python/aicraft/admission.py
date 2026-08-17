from collections import deque
import threading
import time


class FifoAdmissionController:
    def __init__(self, capacity=1):
        self.capacity = max(1, int(capacity))
        self._active = 0
        self._queue = deque()
        self._condition = threading.Condition()

    @property
    def active(self):
        with self._condition: return self._active

    @property
    def waiting(self):
        with self._condition: return len(self._queue)

    def acquire(self, cancelled=None, timeout=None):
        ticket = object()
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._condition:
            self._queue.append(ticket)
            while True:
                if cancelled is not None and cancelled.is_set():
                    self._remove(ticket)
                    return False
                if self._queue[0] is ticket and self._active < self.capacity:
                    self._queue.popleft()
                    self._active += 1
                    self._condition.notify_all()
                    return True
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    self._remove(ticket)
                    return False
                self._condition.wait(0.1 if remaining is None else min(0.1, remaining))

    def release(self):
        with self._condition:
            if self._active <= 0: raise RuntimeError("admission slot released without acquire")
            self._active -= 1
            self._condition.notify_all()

    def _remove(self, ticket):
        try: self._queue.remove(ticket)
        except ValueError: pass
        self._condition.notify_all()
