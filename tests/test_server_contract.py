import sys, json, threading, urllib.request
import urllib.error
import pytest
sys.path.insert(0, "python")
from http.server import HTTPServer
from aicraft.server import Handler, serve
from aicraft.service import build_demo_runtime
from aicraft.generation import Generator
from aicraft.tokenizer import ByteTokenizer
from aicraft.toy_lm import ToyLanguageModel
from aicraft.registry import ModelRegistry

def test_openai_contract_smoke():
    Handler.runtime = build_demo_runtime(); Handler.generator = Generator(ToyLanguageModel(), ByteTokenizer())
    Handler.registry = ModelRegistry(); Handler.registry.register("aicraft-demo", Handler.generator, Handler.runtime)
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        body = json.dumps({"prompt": "A", "max_tokens": 1}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/completions", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as response:
            payload = json.loads(response.read())
        assert payload["object"] == "text_completion"
        assert payload["id"] and payload["model"] == "aicraft-demo"
        assert isinstance(payload["created"], int)
        assert payload["usage"]["total_tokens"] >= payload["usage"]["prompt_tokens"]
        assert not payload["choices"][0]["text"].startswith("A")
        stop_text=payload["choices"][0]["text"]
        if stop_text:
            stopped_request=urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/completions",data=json.dumps({"prompt":"A","max_tokens":1,"stop":stop_text}).encode(),headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(stopped_request) as response:stopped=json.loads(response.read())
            assert stopped["choices"][0]["text"]=="" and stopped["choices"][0]["finish_reason"]=="stop"
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/metrics") as response:
            metrics = response.read().decode()
        total_line=next(line for line in metrics.splitlines() if line.startswith("aicraft_generation_total "))
        assert int(total_line.split()[-1]) >= 1
        assert "aicraft_generation_active 0" in metrics
        assert "aicraft_generation_queue_wait_seconds_count " in metrics
        assert "aicraft_generation_duration_seconds_count " in metrics
        assert "aicraft_prompt_tokens_total " in metrics
        assert "aicraft_completion_tokens_total " in metrics
        assert "aicraft_tokens_total " in metrics
        assert "aicraft_prefix_cache_hits_total " in metrics
        assert "aicraft_prefix_tokens_reused_total " in metrics
        bad = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/completions", data=json.dumps({"prompt":"A","max_tokens":0}).encode(), headers={"Content-Type":"application/json"})
        try: urllib.request.urlopen(bad); assert False
        except urllib.error.HTTPError as error: assert error.code == 400
        for invalid in ({"top_p":0},{"top_p":1.1},{"repetition_penalty":0},{"frequency_penalty":2.1},{"presence_penalty":-2.1}):
            request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/completions", data=json.dumps({"prompt":"A","max_tokens":1,**invalid}).encode(), headers={"Content-Type":"application/json"})
            with pytest.raises(urllib.error.HTTPError) as error: urllib.request.urlopen(request)
            assert error.value.code == 400
        stream_body = json.dumps({"messages":[{"role":"user","content":"A"}],"max_tokens":1,"stream":True,"stream_options":{"include_usage":True}}).encode()
        stream_request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/chat/completions",data=stream_body,headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(stream_request) as response:
            assert response.headers["X-Request-ID"]
            stream=response.read().decode()
        first = next(line[6:] for line in stream.splitlines() if line.startswith("data: {") and '"content"' in line)
        chunk=json.loads(first);assert chunk["object"]=="chat.completion.chunk";assert "content" in chunk["choices"][0]["delta"]
        final = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith("data: {")][-1]
        assert final["usage"]["total_tokens"] >= 1
        custom = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/completions", data=body, headers={"Content-Type":"application/json","X-Request-ID":"client-request-1"})
        with urllib.request.urlopen(custom) as response:
            assert response.headers["X-Request-ID"] == "client-request-1"
        missing = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/completions", data=json.dumps({"model":"missing","prompt":"A","max_tokens":1}).encode(), headers={"Content-Type":"application/json"})
        with pytest.raises(urllib.error.HTTPError) as missing_error: urllib.request.urlopen(missing)
        assert missing_error.value.code == 404
    finally:
        server.shutdown(); thread.join(timeout=2)
