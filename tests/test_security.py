import json
import sys
import threading
import urllib.error
import urllib.request

sys.path.insert(0, "python")

from http.server import HTTPServer

from aicraft.generation import Generator
from aicraft.guard import RequestGuard
from aicraft.registry import ModelRegistry
from aicraft.server import Handler
from aicraft.service import build_demo_runtime
from aicraft.tokenizer import ByteTokenizer
from aicraft.toy_lm import ToyLanguageModel


def test_tenant_model_authorization_filters_list_and_denies_generation():
    runtime = build_demo_runtime()
    generator = Generator(ToyLanguageModel(), ByteTokenizer())
    registry = ModelRegistry()
    registry.register("model-a", generator, runtime)
    registry.register("model-b", generator, runtime)
    Handler.runtime = runtime
    Handler.generator = generator
    Handler.registry = registry
    Handler.model_name = "model-a"
    Handler.guard = RequestGuard(api_keys={"tenant-a-key": {"tenant": "tenant-a", "models": ["model-a"]}}, rate=100)
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    headers = {"Authorization": "Bearer tenant-a-key"}
    try:
        models_request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/models", headers=headers)
        with urllib.request.urlopen(models_request) as response:
            models = json.loads(response.read())
        assert [item["id"] for item in models["data"]] == ["model-a"]

        denied_request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}/v1/completions",
            data=json.dumps({"model": "model-b", "prompt": "A", "max_tokens": 1}).encode(),
            headers={"Content-Type": "application/json", **headers},
        )
        try:
            urllib.request.urlopen(denied_request)
            assert False
        except urllib.error.HTTPError as error:
            assert error.code == 403
            assert json.loads(error.read())["error"]["type"] == "model_access_denied"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        Handler.guard = RequestGuard()
        Handler.model_name = "aicraft-demo"
