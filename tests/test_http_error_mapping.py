import json
import threading
import urllib.error
import urllib.request

import pytest

from http.server import HTTPServer
from aicraft.registry import ModelRegistry
from aicraft.server import Handler
from aicraft.service import build_demo_runtime


class UnavailableGenerator:
    def is_ready(self): return False


class FailingGenerator:
    def generate(self, prompt, config): raise RuntimeError("inference launch failed")


@pytest.mark.parametrize("model,status,error_type", [
    ("unavailable", 503, "backend_unavailable"),
    ("failing", 500, "backend_error"),
])
def test_generation_error_status_mapping(model, status, error_type):
    runtime = build_demo_runtime()
    registry = ModelRegistry()
    registry.register("unavailable", UnavailableGenerator(), runtime)
    registry.register("failing", FailingGenerator(), runtime)
    Handler.runtime = runtime; Handler.registry = registry
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        body = json.dumps({"model":model,"prompt":"A","max_tokens":1}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/completions", data=body, headers={"Content-Type":"application/json"})
        with pytest.raises(urllib.error.HTTPError) as caught: urllib.request.urlopen(request)
        assert caught.value.code == status
        assert json.loads(caught.value.read())["error"]["type"] == error_type
    finally:
        server.shutdown(); thread.join(timeout=2)


def test_streaming_backend_failure_is_an_sse_error_event():
    runtime = build_demo_runtime(); registry = ModelRegistry()
    registry.register("failing", FailingGenerator(), runtime)
    Handler.runtime = runtime; Handler.registry = registry
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        body = json.dumps({"model":"failing","prompt":"A","max_tokens":1,"stream":True}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/completions", data=body, headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(request) as response:
            stream = response.read().decode()
        event = json.loads(next(line[6:] for line in stream.splitlines() if line.startswith("data: {") and '"error"' in line))
        assert event["error"]["type"] == "backend_error"
        assert event["error"]["status"] == 500
        assert "data: [DONE]" in stream
    finally:
        server.shutdown(); thread.join(timeout=2)
