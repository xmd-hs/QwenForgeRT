import sys
sys.path.insert(0, "python")
from aicraft.registry import ModelRegistry


class Backend:
    def __init__(self, ready): self.value = ready
    def is_ready(self): return self.value
    def cancel(self, request_id): return request_id == "active"


def test_registry_readiness_tracks_backends():
    registry = ModelRegistry()
    assert registry.ready() is False
    registry.register("model", Backend(True))
    assert registry.ready() is True
    registry.register("model", Backend(False))
    assert registry.ready() is False
    assert registry.cancel("active") is True
    assert registry.cancel("missing") is False
