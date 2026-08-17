import threading

from aicraft.server import Handler


class Registry:
    def __init__(self):
        self.calls = []

    def cancel(self, request_id, model_name):
        self.calls.append((request_id, model_name))
        return True


def test_disconnect_cancellation_uses_request_and_model_id():
    handler = object.__new__(Handler)
    handler.registry = Registry()
    assert handler._cancel_generation("request-1", "qwen") is True
    assert handler.registry.calls == [("request-1", "qwen")]


def test_disconnect_monitor_cancels_closed_connection(monkeypatch):
    handler = object.__new__(Handler)
    handler.registry = Registry()

    class ClosedConnection:
        def recv(self, size, flags):
            return b""

    handler.connection = ClosedConnection()
    monkeypatch.setattr("aicraft.server.select.select", lambda *args: ([handler.connection], [], []))
    handler._monitor_disconnect(threading.Event(), "request-2", "qwen")
    assert handler.registry.calls == [("request-2", "qwen")]
