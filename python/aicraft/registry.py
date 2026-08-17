import threading


class _ManagedGenerator:
    def __init__(self, registry, name):
        self._registry = registry
        self._name = name
        self._usage = threading.local()

    def generate(self, prompt, config):
        generator = self._registry._acquire(self._name)
        try:
            result = generator.generate(prompt, config)
            self._usage.value = generator.usage() if hasattr(generator, "usage") else {
                "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            self._usage.finish_reason = generator.finish_reason() if hasattr(generator, "finish_reason") else "length"
            self._usage.prefix_tokens = generator.prefix_tokens() if hasattr(generator, "prefix_tokens") else 0
            return result
        finally:
            self._registry._release(self._name)

    def format_chat(self, messages):
        generator = self._registry._acquire(self._name)
        try:
            if hasattr(generator, "format_chat"): return generator.format_chat(messages)
            return "\n".join(str(message.get("content", "")) for message in messages)
        finally:
            self._registry._release(self._name)

    def is_ready(self): return self._registry._is_ready(self._name)
    def cancel(self, request_id): return self._registry.cancel(request_id, self._name)
    def usage(self): return getattr(self._usage, "value", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    def finish_reason(self): return getattr(self._usage, "finish_reason", "length")
    def prefix_tokens(self): return getattr(self._usage, "prefix_tokens", 0)

    @property
    def includes_prompt(self):
        return self._registry._generator_attribute(self._name, "includes_prompt", False)


class ModelRegistry:
    def __init__(self, max_models=8, memory_budget_mib=None, memory_probe=None, kv_cache_reserve_mib=0):
        if max_models <= 0: raise ValueError("max_models must be positive")
        if memory_budget_mib is not None and float(memory_budget_mib) <= 0: raise ValueError("memory budget must be positive")
        if float(kv_cache_reserve_mib) < 0: raise ValueError("KV cache reserve must be non-negative")
        self._models = {}
        self.max_models = int(max_models)
        self.memory_budget_mib = None if memory_budget_mib is None else float(memory_budget_mib)
        self.memory_probe = memory_probe
        self.kv_cache_reserve_mib = float(kv_cache_reserve_mib)
        self._lock = threading.RLock()
        self._clock = 0
        self._loads = self._evictions = self._budget_rejections = self._realtime_rejections = 0
        self._postload_rejections = 0
        self._last_gpu_free_mib = self._last_gpu_total_mib = 0.0
        self._last_gpu_device = -1
        self._gpu_probe_available = False

    def register(self, name, generator, runtime=None, metadata=None, memory_mib=0, factory=None):
        memory_mib = float(memory_mib)
        if not name or generator is None or memory_mib < 0: raise ValueError("invalid model registration")
        with self._lock:
            if name not in self._models and len(self._models) >= self.max_models: raise RuntimeError("model registry capacity reached")
            old = self._models.get(name)
            if old and old["active"]: raise RuntimeError("cannot replace an active model")
            self._ensure_budget(memory_mib, name)
            try:
                if hasattr(generator, "warmup"): generator.warmup()
            except Exception:
                self._close_generator(generator)
                raise
            if old:
                self._close_generator(old["generator"])
                self._models.pop(name)
            self._clock += 1
            self._models[name] = self._entry(name, generator, runtime, metadata, memory_mib, factory, "resident")
            self._models[name]["last_used"] = self._clock

    def register_lazy(self, name, factory, runtime=None, metadata=None, memory_mib=0):
        memory_mib = float(memory_mib)
        if not name or not callable(factory) or memory_mib < 0: raise ValueError("invalid lazy model registration")
        with self._lock:
            if name not in self._models and len(self._models) >= self.max_models: raise RuntimeError("model registry capacity reached")
            old = self._models.get(name)
            if old and old["active"]: raise RuntimeError("cannot replace an active model")
            if old:
                self._close_generator(old["generator"])
                self._models.pop(name)
            self._models[name] = self._entry(name, None, runtime, metadata, memory_mib, factory, "evicted")

    def _entry(self, name, generator, runtime, metadata, memory_mib, factory, state):
        return {"name": name, "generator": generator, "proxy": _ManagedGenerator(self, name),
                "runtime": runtime, "metadata": {"owned_by": "aicraft", **(metadata or {})},
                "memory_mib": memory_mib, "factory": factory, "state": state,
                "active": 0, "last_used": 0}

    def remove(self, name):
        with self._lock:
            item = self._models.get(name)
            if item and item["active"]: raise RuntimeError("cannot remove an active model")
            item = self._models.pop(name, None)
            if item: self._close_generator(item["generator"])

    def get(self, name):
        with self._lock:
            if name not in self._models: raise KeyError(name)
            item = self._models[name]
            return {"generator": item["proxy"], "runtime": item["runtime"], "metadata": self._metadata(item)}

    def models(self):
        with self._lock:
            return [{"id": name, "object": "model", **self._metadata(item)} for name, item in self._models.items()]

    def _metadata(self, item):
        return {**item["metadata"], "status": item["state"], "memory_mib": item["memory_mib"],
                "active_requests": item["active"]}

    def _acquire(self, name):
        with self._lock:
            if name not in self._models: raise KeyError(name)
            item = self._models[name]
            if item["generator"] is None:
                if not item["factory"]: raise RuntimeError(f"model is evicted and cannot be reloaded: {name}")
                self._ensure_budget(item["memory_mib"], name)
                self._ensure_realtime_memory(item["memory_mib"], name)
                generator = item["factory"]()
                try:
                    if hasattr(generator, "warmup"): generator.warmup()
                    self._ensure_postload_kv_reserve(name)
                except Exception:
                    self._close_generator(generator)
                    raise
                item["generator"] = generator
                item["state"] = "resident"
                self._loads += 1
            item["active"] += 1
            self._clock += 1
            item["last_used"] = self._clock
            return item["generator"]

    def _release(self, name):
        with self._lock:
            item = self._models.get(name)
            if not item or item["active"] <= 0: raise RuntimeError("model lease released without acquire")
            item["active"] -= 1
            self._clock += 1
            item["last_used"] = self._clock

    def _ensure_budget(self, required_mib, exclude):
        if self.memory_budget_mib is None: return
        if required_mib > self.memory_budget_mib:
            self._budget_rejections += 1
            raise RuntimeError("model exceeds configured memory budget")
        resident_mib = sum(item["memory_mib"] for name, item in self._models.items()
                           if name != exclude and item["state"] == "resident")
        while resident_mib + required_mib > self.memory_budget_mib:
            victim_mib = self._oldest_idle_model_memory_mib(exclude)
            if not self._evict_idle_model(exclude):
                self._budget_rejections += 1
                raise RuntimeError("insufficient model memory budget: no idle reloadable model can be evicted")
            resident_mib -= victim_mib

    def _oldest_idle_model_memory_mib(self, exclude):
        candidates = [item for name, item in self._models.items()
                      if name != exclude and item["state"] == "resident" and item["active"] == 0 and item["factory"]]
        return min(candidates, key=lambda item: item["last_used"])["memory_mib"] if candidates else 0.0

    def _ensure_realtime_memory(self, required_mib, exclude):
        snapshot = self._snapshot_gpu_memory()
        if snapshot is None:
            return
        required_with_kv = float(required_mib) + self.kv_cache_reserve_mib
        while snapshot[0] < required_with_kv:
            if not self._evict_idle_model(exclude):
                self._realtime_rejections += 1
                raise RuntimeError("insufficient CUDA free memory after reserving KV cache")
            snapshot = self._snapshot_gpu_memory()
            if snapshot is None:
                return

    def _ensure_postload_kv_reserve(self, exclude):
        snapshot = self._snapshot_gpu_memory()
        if snapshot is None:
            return
        while snapshot[0] < self.kv_cache_reserve_mib:
            if not self._evict_idle_model(exclude):
                self._realtime_rejections += 1
                self._postload_rejections += 1
                raise RuntimeError("CUDA model load consumed KV cache reserve")
            snapshot = self._snapshot_gpu_memory()
            if snapshot is None:
                return

    def _evict_idle_model(self, exclude):
        candidates = [item for name, item in self._models.items()
                      if name != exclude and item["state"] == "resident" and item["active"] == 0 and item["factory"]]
        if not candidates:
            return False
        victim = min(candidates, key=lambda item: item["last_used"])
        self._close_generator(victim["generator"])
        victim["generator"] = None
        victim["state"] = "evicted"
        self._evictions += 1
        return True

    def _snapshot_gpu_memory(self):
        if self.memory_probe is None:
            return None
        try:
            snapshot = self.memory_probe.snapshot()
            if snapshot is None:
                self._gpu_probe_available = False
                return None
            device, free_mib, total_mib = int(snapshot.device), float(snapshot.free_mib), float(snapshot.total_mib)
            if free_mib < 0 or total_mib <= 0:
                self._gpu_probe_available = False
                return None
        except (AttributeError, TypeError, ValueError, OSError):
            self._gpu_probe_available = False
            return None
        self._gpu_probe_available = True
        self._last_gpu_device = device
        self._last_gpu_free_mib, self._last_gpu_total_mib = free_mib, total_mib
        return free_mib, total_mib

    def _resident_mib(self):
        return sum(item["memory_mib"] for item in self._models.values() if item["state"] == "resident")

    def _is_ready(self, name):
        with self._lock:
            item = self._models.get(name)
            if not item: return False
            if item["generator"] is None: return item["factory"] is not None
            return not hasattr(item["generator"], "is_ready") or item["generator"].is_ready()

    def _generator_attribute(self, name, attribute, default=None):
        with self._lock:
            item = self._models.get(name)
            if not item or item["generator"] is None:
                return default
            return getattr(item["generator"], attribute, default)

    def ready(self):
        with self._lock: return bool(self._models) and all(self._is_ready(name) for name in self._models)

    def cancel(self, request_id, model_name=None):
        with self._lock:
            items = [self._models[model_name]] if model_name in self._models else self._models.values() if model_name is None else []
            generators = [item["generator"] for item in items if item["generator"] is not None]
        return any(hasattr(generator, "cancel") and generator.cancel(request_id) for generator in generators)

    def metrics(self):
        with self._lock:
            self._snapshot_gpu_memory()
            kv_cache_budget_mib = max(0.0, self._last_gpu_free_mib - self.kv_cache_reserve_mib) if self._gpu_probe_available else 0.0
            return {"budget_mib": self.memory_budget_mib or 0.0, "resident_mib": self._resident_mib(),
                    "resident_models": sum(item["state"] == "resident" for item in self._models.values()),
                    "evicted_models": sum(item["state"] == "evicted" for item in self._models.values()),
                    "active_leases": sum(item["active"] for item in self._models.values()),
                    "loads": self._loads, "evictions": self._evictions,
                    "budget_rejections": self._budget_rejections,
                    "gpu_probe_available": int(self._gpu_probe_available),
                    "gpu_device": self._last_gpu_device if self._gpu_probe_available else -1,
                    "gpu_free_mib": self._last_gpu_free_mib if self._gpu_probe_available else 0.0,
                    "gpu_total_mib": self._last_gpu_total_mib if self._gpu_probe_available else 0.0,
                    "kv_cache_reserve_mib": self.kv_cache_reserve_mib,
                    "kv_cache_budget_mib": kv_cache_budget_mib,
                    "realtime_rejections": self._realtime_rejections,
                    "postload_rejections": self._postload_rejections}

    def close(self):
        with self._lock:
            if any(item["active"] for item in self._models.values()): raise RuntimeError("cannot close registry with active models")
            generators = [item["generator"] for item in self._models.values()]
            for item in self._models.values(): item["generator"] = None; item["state"] = "evicted"
        for generator in generators: self._close_generator(generator)

    @staticmethod
    def _close_generator(generator):
        if generator is not None and hasattr(generator, "close"): generator.close()
