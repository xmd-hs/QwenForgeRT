import threading

import pytest

from aicraft.registry import ModelRegistry


class Snapshot:
    def __init__(self, free_mib, total_mib=8192, device=0):
        self.device = device
        self.free_mib = free_mib
        self.total_mib = total_mib


class Probe:
    def __init__(self, free_mib):
        self.free_mib = free_mib
        self.available = True
    def snapshot(self):
        return Snapshot(self.free_mib) if self.available else None


class Generator:
    includes_prompt = True
    def __init__(self, name, started=None, release=None):
        self.name = name; self.closed = False; self.started = started; self.release = release
    def warmup(self): pass
    def is_ready(self): return not self.closed
    def generate(self, prompt, config):
        if self.started: self.started.set()
        if self.release: self.release.wait(timeout=2)
        return self.name
    def usage(self): return {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    def close(self): self.closed = True


def test_memory_budget_evicts_idle_lru_and_reloads():
    created = []
    def factory(name):
        def create():
            generator = Generator(name); created.append(generator); return generator
        return create
    registry = ModelRegistry(memory_budget_mib=100)
    registry.register_lazy("a", factory("a"), memory_mib=60)
    registry.register_lazy("b", factory("b"), memory_mib=60)
    assert registry.get("a")["generator"].generate("", object()) == "a"
    assert registry.get("b")["generator"].generate("", object()) == "b"
    states = {model["id"]: model["status"] for model in registry.models()}
    assert states == {"a": "evicted", "b": "resident"}
    assert created[0].closed is True
    assert registry.metrics()["evictions"] == 1
    assert registry.get("a")["generator"].generate("", object()) == "a"
    assert registry.metrics()["loads"] == 3


def test_active_model_is_never_evicted_and_budget_rejects():
    started, release = threading.Event(), threading.Event()
    registry = ModelRegistry(memory_budget_mib=80)
    registry.register_lazy("active", lambda: Generator("active", started, release), memory_mib=60)
    registry.register_lazy("other", lambda: Generator("other"), memory_mib=60)
    result = {}
    thread = threading.Thread(target=lambda: result.setdefault("value", registry.get("active")["generator"].generate("", object())))
    thread.start(); assert started.wait(timeout=2)
    with pytest.raises(RuntimeError, match="no idle reloadable model"):
        registry.get("other")["generator"].generate("", object())
    assert registry.metrics()["active_leases"] == 1
    release.set(); thread.join(timeout=2); assert result["value"] == "active"
    assert registry.get("other")["generator"].generate("", object()) == "other"


def test_model_metadata_and_close_guard():
    started, release = threading.Event(), threading.Event()
    registry = ModelRegistry(memory_budget_mib=100)
    registry.register_lazy("m", lambda: Generator("m", started, release), metadata={"backend": "cuda"}, memory_mib=50)
    thread = threading.Thread(target=lambda: registry.get("m")["generator"].generate("", object()))
    thread.start(); assert started.wait(timeout=2)
    with pytest.raises(RuntimeError, match="active models"): registry.close()
    model = registry.models()[0]
    assert model["backend"] == "cuda" and model["active_requests"] == 1 and model["memory_mib"] == 50
    release.set(); thread.join(timeout=2); registry.close()


def test_failed_replacement_keeps_existing_model():
    registry = ModelRegistry(memory_budget_mib=50)
    original = Generator("original")
    registry.register("m", original, memory_mib=40)
    with pytest.raises(RuntimeError, match="exceeds configured"):
        registry.register("m", Generator("replacement"), memory_mib=60)
    proxy = registry.get("m")["generator"]
    assert proxy.generate("", object()) == "original"
    assert proxy.includes_prompt is True
    assert original.closed is False


def test_replacement_counts_only_new_model_memory():
    registry = ModelRegistry(memory_budget_mib=50)
    original = Generator("original")
    replacement = Generator("replacement")
    registry.register("m", original, memory_mib=40)
    registry.register("m", replacement, memory_mib=45)
    assert original.closed is True
    assert registry.get("m")["generator"].generate("", object()) == "replacement"


def test_realtime_cuda_memory_reserves_kv_cache_and_reports_metrics():
    probe = Probe(75)
    registry = ModelRegistry(memory_probe=probe, kv_cache_reserve_mib=20)
    registry.register_lazy("m", lambda: Generator("m"), memory_mib=60)
    with pytest.raises(RuntimeError, match="CUDA free memory"):
        registry.get("m")["generator"].generate("", object())
    metrics = registry.metrics()
    assert metrics["gpu_probe_available"] == 1
    assert metrics["gpu_free_mib"] == 75
    assert metrics["kv_cache_budget_mib"] == 55
    assert metrics["realtime_rejections"] == 1


def test_realtime_cuda_memory_evicts_idle_model_then_rechecks():
    probe = Probe(200)
    registry = ModelRegistry(memory_probe=probe, kv_cache_reserve_mib=20)
    def create_a():
        generator = Generator("a")
        original_close = generator.close
        def close():
            original_close()
            probe.free_mib = 120
        generator.close = close
        return generator
    registry.register_lazy("a", create_a, memory_mib=60)
    registry.register_lazy("b", lambda: Generator("b"), memory_mib=60)
    assert registry.get("a")["generator"].generate("", object()) == "a"
    probe.free_mib = 50
    assert registry.get("b")["generator"].generate("", object()) == "b"
    assert {model["id"]: model["status"] for model in registry.models()} == {"a": "evicted", "b": "resident"}
    assert registry.metrics()["evictions"] == 1


def test_unavailable_cuda_probe_falls_back_to_static_budget():
    probe = Probe(100)
    probe.available = False
    registry = ModelRegistry(memory_budget_mib=80, memory_probe=probe, kv_cache_reserve_mib=20)
    registry.register_lazy("a", lambda: Generator("a"), memory_mib=60)
    registry.register_lazy("b", lambda: Generator("b"), memory_mib=60)
    assert registry.get("a")["generator"].generate("", object()) == "a"
    assert registry.get("b")["generator"].generate("", object()) == "b"
    assert registry.metrics()["gpu_probe_available"] == 0


def test_postload_check_rejects_model_that_consumes_kv_reserve():
    probe = Probe(100)
    created = []
    def create():
        generator = Generator("m")
        def warmup():
            probe.free_mib = 10
        generator.warmup = warmup
        created.append(generator)
        return generator
    registry = ModelRegistry(memory_probe=probe, kv_cache_reserve_mib=20)
    registry.register_lazy("m", create, memory_mib=60)
    with pytest.raises(RuntimeError, match="consumed KV cache reserve"):
        registry.get("m")["generator"].generate("", object())
    assert created[0].closed is True
    assert registry.models()[0]["status"] == "evicted"
    assert registry.metrics()["postload_rejections"] == 1
