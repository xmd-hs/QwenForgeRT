import json
import time
import threading
import math
import ssl
from .guard import RequestGuard
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import subprocess
import select
import socket
from .cuda_generator import GenerationCancelled
from .admission import FifoAdmissionController

class RequestConflict(RuntimeError):
    pass

class ModelNotFound(LookupError):
    pass

class BackendUnavailable(RuntimeError):
    pass

class QueueTimeout(TimeoutError):
    pass

class AuthorizationDenied(PermissionError):
    pass

class Handler(BaseHTTPRequestHandler):
    runtime = None
    generator = None
    model_name = "aicraft-demo"
    guard = RequestGuard()
    registry = None
    max_body_bytes = 2 * 1024 * 1024
    inference_slots = FifoAdmissionController(1)
    queue_timeout = 30.0
    metrics_lock = threading.Lock()
    waiting_generations = 0
    active_generations = 0
    generation_calls = 0
    generation_failures = 0
    generation_cancellations = 0
    queue_timeouts = 0
    generation_total_ms = 0.0
    queue_wait_seconds_sum = 0.0
    queue_wait_seconds_count = 0
    queue_wait_seconds_max = 0.0
    generation_duration_seconds_sum = 0.0
    generation_duration_seconds_count = 0
    prompt_tokens_total = 0
    completion_tokens_total = 0
    tokens_total = 0
    prefix_cache_hits_total = 0
    prefix_tokens_reused_total = 0
    max_new_tokens = 4096
    max_prompt_chars = 1024 * 1024
    requests_lock = threading.Lock()
    cancellable_requests = {}
    audit_enabled = True
    def log_message(self, fmt, *args):
        # Keep access logs structured and easy to ship to a log collector.
        print(json.dumps({"event": "http", "client": self.client_address[0], "request": fmt % args}))
    def do_GET(self):
        self._request_id = self.guard.request_id()
        self._tenant = "anonymous"
        if self.path != "/healthz":
            allowed, code, message = self.guard.check(self.headers)
            if not allowed:
                self._send(code, {"error": {"message": message, "type": "auth_or_rate_limit"}})
                return
            self._principal = self.guard.principal(self.headers)
            self._tenant = self._principal["tenant"]
        if self.path == "/v1/models":
            data = self.registry.models() if self.registry else [{"id": self.model_name, "object": "model", "owned_by": "aicraft"}]
            if self.path == "/v1/models":
                data = [model for model in data if self.guard.model_allowed(self._principal, model["id"])]
            self._send(200, {"object": "list", "data": data})
        elif self.path == "/healthz":
            self._send(200, {"status": "ok"})
        elif self.path == "/readyz":
            ready = self.runtime is not None and (self.registry is None or self.registry.ready())
            self._send(200 if ready else 503, {"status": "ready" if ready else "not_ready"})
        elif self.path == "/metrics":
            s = self.runtime.stats
            cls = type(self)
            with cls.metrics_lock:
                calls=cls.generation_calls; avg=cls.generation_total_ms/calls if calls else 0.0
                extra=[f"aicraft_generation_waiting {cls.waiting_generations}",f"aicraft_generation_active {cls.active_generations}",f"aicraft_generation_total {calls}",f"aicraft_generation_failures_total {cls.generation_failures}",f"aicraft_generation_cancellations_total {cls.generation_cancellations}",f"aicraft_generation_queue_timeouts_total {cls.queue_timeouts}",f"aicraft_generation_avg_ms {avg}",f"aicraft_generation_queue_wait_seconds_sum {cls.queue_wait_seconds_sum}",f"aicraft_generation_queue_wait_seconds_count {cls.queue_wait_seconds_count}",f"aicraft_generation_queue_wait_seconds_max {cls.queue_wait_seconds_max}",f"aicraft_generation_duration_seconds_sum {cls.generation_duration_seconds_sum}",f"aicraft_generation_duration_seconds_count {cls.generation_duration_seconds_count}",f"aicraft_prompt_tokens_total {cls.prompt_tokens_total}",f"aicraft_completion_tokens_total {cls.completion_tokens_total}",f"aicraft_tokens_total {cls.tokens_total}",f"aicraft_prefix_cache_hits_total {cls.prefix_cache_hits_total}",f"aicraft_prefix_tokens_reused_total {cls.prefix_tokens_reused_total}"]
                if self.registry:
                    memory=self.registry.metrics();extra.extend([f"aicraft_model_memory_budget_mib {memory['budget_mib']}",f"aicraft_model_memory_resident_mib {memory['resident_mib']}",f"aicraft_model_resident {memory['resident_models']}",f"aicraft_model_evicted {memory['evicted_models']}",f"aicraft_model_active_leases {memory['active_leases']}",f"aicraft_model_loads_total {memory['loads']}",f"aicraft_model_evictions_total {memory['evictions']}",f"aicraft_model_budget_rejections_total {memory['budget_rejections']}",f"aicraft_cuda_memory_probe_available {memory['gpu_probe_available']}",f"aicraft_cuda_memory_bottleneck_device {memory['gpu_device']}",f"aicraft_cuda_memory_free_mib {memory['gpu_free_mib']}",f"aicraft_cuda_memory_total_mib {memory['gpu_total_mib']}",f"aicraft_cuda_kv_cache_reserve_mib {memory['kv_cache_reserve_mib']}",f"aicraft_cuda_kv_cache_budget_mib {memory['kv_cache_budget_mib']}",f"aicraft_cuda_memory_realtime_rejections_total {memory['realtime_rejections']}",f"aicraft_cuda_memory_postload_rejections_total {memory['postload_rejections']}"])
            body = "\n".join(["# HELP aicraft_requests_total Total runtime requests", "# TYPE aicraft_requests_total counter", f"aicraft_requests_total {s.calls}", "# HELP aicraft_request_avg_ms Average runtime request latency", "# TYPE aicraft_request_avg_ms gauge", f"aicraft_request_avg_ms {s.avg_ms}",*extra]) + "\n"
            self.send_response(200); self.send_header("Content-Type", "text/plain; version=0.0.4"); self.end_headers(); self.wfile.write(body.encode())
        else:
            self._send(404, {"error": "not found"})
    def do_POST(self):
        self._sse_started = False
        self._request_id = self.guard.request_id()
        self._tenant = "anonymous"
        allowed, code, message = self.guard.check(self.headers)
        if not allowed: self._send(code, {"error": {"message": message, "type": "auth_or_rate_limit"}}); return
        self._principal = self.guard.principal(self.headers)
        self._tenant = self._principal["tenant"]
        try:
            self._request_id = self.guard.request_id(self.headers)
        except ValueError as error:
            self._send(400, {"error": {"message": str(error), "type": "invalid_request_id"}}); return
        if self.path not in ("/run", "/v1/completions", "/v1/chat/completions", "/v1/cancel"):
            self._send(404, {"error": "not found"}); return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size > self.max_body_bytes: raise ValueError("request body too large")
            feeds = json.loads(self.rfile.read(size))
            if not isinstance(feeds, dict): raise ValueError("request body must be a JSON object")
            if self.path == "/v1/cancel":
                request_id = feeds.get("request_id")
                if not isinstance(request_id, str) or not request_id: raise ValueError("request_id must be a non-empty string")
                cancelled = self._cancel_request(request_id, feeds.get("model"))
                self._send(200 if cancelled else 404, {"request_id": request_id, "cancelled": cancelled}); return
            if self.path == "/run":
                try:
                    import numpy as np
                    feeds = {k: np.asarray(v, dtype=np.float32) for k, v in feeds.items()}
                except ImportError:
                    pass
            if self.path == "/run":
                result = self.runtime.run(feeds)
                self._send(200, {"outputs": {k: v.tolist() if hasattr(v, "tolist") else v for k, v in result.items()}})
            else:
                model_name = feeds.get("model", self.model_name)
                if not self.guard.model_allowed(self._principal, model_name):
                    raise AuthorizationDenied(f"tenant is not authorized for model: {model_name}")
                self._audit_model = model_name
                if self.registry:
                    try: backend = self.registry.get(model_name)
                    except KeyError: raise ModelNotFound(f"model not found: {model_name}")
                else: backend = {"generator": self.generator, "runtime": self.runtime}
                if backend["generator"] is None: raise BackendUnavailable("text generation backend is not configured")
                if hasattr(backend["generator"], "is_ready") and not backend["generator"].is_ready():
                    raise BackendUnavailable(f"model backend is not ready: {model_name}")
                from .generation import GenerationConfig
                if self.path == "/v1/chat/completions":
                    messages = feeds.get("messages", [])
                    if not isinstance(messages, list) or not messages:
                        raise ValueError("messages must be a non-empty list")
                    if any(not isinstance(message,dict) for message in messages): raise ValueError("each chat message must be an object")
                    if hasattr(backend["generator"],"format_chat"): prompt=backend["generator"].format_chat(messages)
                    else: prompt = "\n".join(str(m.get("content", "")) for m in messages)
                else:
                    prompt = feeds.get("prompt", "")
                if not isinstance(prompt, str): raise ValueError("prompt must be a string")
                if int(feeds.get("n",1)) != 1: raise ValueError("only n=1 is currently supported")
                if len(prompt) > self.max_prompt_chars: raise ValueError("prompt exceeds configured character limit")
                max_tokens=int(feeds.get("max_tokens",16));temperature=float(feeds.get("temperature",0.0));top_k=int(feeds.get("top_k",0));top_p=float(feeds.get("top_p",1.0));repetition_penalty=float(feeds.get("repetition_penalty",1.0));frequency_penalty=float(feeds.get("frequency_penalty",0.0));presence_penalty=float(feeds.get("presence_penalty",0.0));seed=int(feeds.get("seed",0))
                if max_tokens <= 0 or max_tokens > self.max_new_tokens: raise ValueError(f"max_tokens must be between 1 and {self.max_new_tokens}")
                if not math.isfinite(temperature) or temperature < 0.0: raise ValueError("temperature must be finite and non-negative")
                if top_k < 0: raise ValueError("top_k must be non-negative")
                if not math.isfinite(top_p) or top_p <= 0.0 or top_p > 1.0: raise ValueError("top_p must be finite and in (0, 1]")
                if not math.isfinite(repetition_penalty) or repetition_penalty <= 0.0: raise ValueError("repetition_penalty must be finite and positive")
                if not math.isfinite(frequency_penalty) or frequency_penalty < -2.0 or frequency_penalty > 2.0: raise ValueError("frequency_penalty must be finite and between -2 and 2")
                if not math.isfinite(presence_penalty) or presence_penalty < -2.0 or presence_penalty > 2.0: raise ValueError("presence_penalty must be finite and between -2 and 2")
                if seed < 0 or seed > 0xffffffffffffffff: raise ValueError("seed must fit uint64")
                stop=feeds.get("stop",[])
                if isinstance(stop,str):stop=[stop]
                if not isinstance(stop,list) or len(stop)>4 or any(not isinstance(item,str) or not item for item in stop):raise ValueError("stop must be a string or an array of up to four non-empty strings")
                is_stream=bool(feeds.get("stream", False));include_usage=False
                if is_stream:
                    stream_options=feeds.get("stream_options",{})
                    if not isinstance(stream_options,dict):raise ValueError("stream_options must be an object")
                    include_usage=bool(stream_options.get("include_usage",False))
                cfg = GenerationConfig(max_new_tokens=max_tokens, temperature=temperature, top_k=top_k, top_p=top_p,
                    repetition_penalty=repetition_penalty, frequency_penalty=frequency_penalty,
                    presence_penalty=presence_penalty, seed=seed, request_id=self._request_id, stop=tuple(stop))
                request_event = self._register_request(self._request_id, model_name, self._tenant)
                if is_stream:
                    self._sse_started = True
                    self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.send_header("X-Request-ID", self._request_id); self.end_headers()
                    text = self._generate_stream(backend["generator"], prompt, cfg, model_name, request_event)
                    usage = backend["generator"].usage() if hasattr(backend["generator"], "usage") else {"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}
                    continuation = self._continuation(backend["generator"], prompt, text)
                    continuation,stopped=self._apply_stop(continuation,stop)
                    for ch in continuation:
                        if self.path == "/v1/chat/completions":
                            event = json.dumps({"id":self._request_id,"object":"chat.completion.chunk","created":int(time.time()),"model":model_name,"choices":[{"delta":{"content":ch},"index":0,"finish_reason":None}]})
                        else:
                            event = json.dumps({"id":self._request_id,"object":"text_completion","created":int(time.time()),"model":model_name,"choices":[{"text":ch,"index":0,"finish_reason":None}]})
                        self.wfile.write(("data: " + event + "\n\n").encode()); self.wfile.flush(); time.sleep(0.001)
                    backend_reason=backend["generator"].finish_reason() if hasattr(backend["generator"],"finish_reason") else "length"
                    finish_reason="stop" if stopped else backend_reason
                    if self.path == "/v1/chat/completions": final={"id":self._request_id,"object":"chat.completion.chunk","created":int(time.time()),"model":model_name,"choices":[{"delta":{},"index":0,"finish_reason":finish_reason}]}
                    else: final={"id":self._request_id,"object":"text_completion","created":int(time.time()),"model":model_name,"choices":[{"text":"","index":0,"finish_reason":finish_reason}]}
                    if include_usage: final["usage"]=usage
                    self.wfile.write(("data: "+json.dumps(final)+"\n\n").encode());self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
                else:
                    text = self._generate(backend["generator"], prompt, cfg, model_name, request_event)
                    text = self._continuation(backend["generator"], prompt, text)
                    text,stopped=self._apply_stop(text,stop);backend_reason=backend["generator"].finish_reason() if hasattr(backend["generator"],"finish_reason") else "length";finish_reason="stop" if stopped else backend_reason
                    usage = backend["generator"].usage() if hasattr(backend["generator"], "usage") else {"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}
                    if self.path == "/v1/chat/completions":
                        self._send(200, {"id":self._request_id,"object":"chat.completion","created":int(time.time()),"model":model_name,"choices":[{"message":{"role":"assistant","content":text},"index":0,"finish_reason":finish_reason}],"usage":usage})
                    else:
                        self._send(200, {"id":self._request_id,"object":"text_completion","created":int(time.time()),"model":model_name,"choices":[{"text":text,"index":0,"finish_reason":finish_reason}],"usage":usage})
        except GenerationCancelled as error:
            self._send_failure(499, "cancelled", str(error))
        except RequestConflict as error:
            self._send_failure(409, "request_conflict", str(error))
        except ModelNotFound as error:
            self._send_failure(404, "model_not_found", str(error))
        except AuthorizationDenied as error:
            self._send_failure(403, "model_access_denied", str(error))
        except BackendUnavailable as error:
            self._send_failure(503, "backend_unavailable", str(error))
        except (BrokenPipeError, ConnectionResetError):
            self._cancel_generation(getattr(self, "_request_id", ""), None)
        except QueueTimeout:
            self._send_failure(429, "queue_timeout", "inference queue is full")
        except subprocess.TimeoutExpired:
            self._send_failure(504, "timeout", "CUDA generation timed out")
        except json.JSONDecodeError:
            self._send_failure(400, "invalid_json", "request body is not valid JSON")
        except (RuntimeError, OSError) as error:
            self._send_failure(500, "backend_error", str(error))
        except Exception as e:
            self._send_failure(400, "invalid_request", str(e))
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("X-Request-ID", getattr(self, "_request_id", "")); self.end_headers(); self.wfile.write(data)
        self._audit(code)

    def _audit(self, status):
        if not type(self).audit_enabled:
            return
        print(json.dumps({"event": "audit", "request_id": getattr(self, "_request_id", ""), "method": self.command,
                          "path": self.path.split("?", 1)[0], "status": status, "tenant": getattr(self, "_tenant", "anonymous"),
                          "model": getattr(self, "_audit_model", None), "client": self.client_address[0]}))

    def _send_failure(self, status, error_type, message):
        body = {"error": {"type": error_type, "message": message, "status": status}}
        if not getattr(self, "_sse_started", False):
            self._send(status, body)
            return
        try:
            self.wfile.write(("data: " + json.dumps(body) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _generate(self, generator, prompt, config, model_name=None, cancelled=None):
        cls=type(self)
        if cancelled is None:
            cancelled = self._register_request(config.request_id, model_name, getattr(self, "_tenant", "anonymous"))
        with cls.metrics_lock: cls.waiting_generations += 1
        acquired = False
        queue_started = time.perf_counter()
        execution_started = None
        try:
            acquired = self.inference_slots.acquire(cancelled=cancelled, timeout=self.queue_timeout)
            waited = time.perf_counter() - queue_started
            with cls.metrics_lock:
                cls.queue_wait_seconds_sum += waited
                cls.queue_wait_seconds_count += 1
                cls.queue_wait_seconds_max = max(cls.queue_wait_seconds_max, waited)
            if not acquired:
                if cancelled.is_set():
                    raise GenerationCancelled(f"generation request {config.request_id} was cancelled while queued")
                with cls.metrics_lock: cls.queue_timeouts += 1
                raise QueueTimeout("inference queue timeout")
            with cls.metrics_lock:
                cls.waiting_generations -= 1
                cls.active_generations += 1
            if cancelled.is_set():
                raise GenerationCancelled(f"generation request {config.request_id} was cancelled before execution")
            started=time.perf_counter(); execution_started=started
            result=generator.generate(prompt, config)
            prompt_tokens, completion_tokens = self._usage_tokens(generator)
            prefix_tokens = generator.prefix_tokens() if hasattr(generator,"prefix_tokens") else 0
            with cls.metrics_lock:
                cls.generation_calls += 1; cls.generation_total_ms += (time.perf_counter()-started)*1000.0
                cls.prompt_tokens_total += prompt_tokens
                cls.completion_tokens_total += completion_tokens
                cls.tokens_total += prompt_tokens + completion_tokens
                if prefix_tokens>0: cls.prefix_cache_hits_total += 1
                cls.prefix_tokens_reused_total += max(0,int(prefix_tokens))
            return result
        except GenerationCancelled:
            with cls.metrics_lock: cls.generation_cancellations += 1
            raise
        except QueueTimeout:
            raise
        except Exception:
            with cls.metrics_lock: cls.generation_failures += 1
            raise
        finally:
            with cls.metrics_lock:
                if execution_started is not None:
                    cls.generation_duration_seconds_sum += time.perf_counter() - execution_started
                    cls.generation_duration_seconds_count += 1
                if acquired: cls.active_generations -= 1
                else: cls.waiting_generations -= 1
            if acquired: self.inference_slots.release()
            with cls.requests_lock:
                cls.cancellable_requests.pop(config.request_id, None)

    @staticmethod
    def _usage_tokens(generator):
        if not hasattr(generator, "usage"): return 0, 0
        try:
            usage = generator.usage()
            return max(0, int(usage.get("prompt_tokens", 0))), max(0, int(usage.get("completion_tokens", 0)))
        except (AttributeError, TypeError, ValueError):
            return 0, 0

    def _register_request(self, request_id, model_name, tenant="anonymous"):
        cls = type(self)
        cancelled = threading.Event()
        with cls.requests_lock:
            if request_id in cls.cancellable_requests:
                raise RequestConflict(f"request ID is already active: {request_id}")
            cls.cancellable_requests[request_id] = (cancelled, model_name, tenant)
        return cancelled

    def _generate_stream(self, generator, prompt, config, model_name, cancelled=None):
        stopped = threading.Event()
        monitor = threading.Thread(
            target=self._monitor_disconnect,
            args=(stopped, config.request_id, model_name),
            daemon=True,
        )
        monitor.start()
        try:
            return self._generate(generator, prompt, config, model_name, cancelled)
        finally:
            stopped.set()
            monitor.join(timeout=0.2)

    def _monitor_disconnect(self, stopped, request_id, model_name):
        while not stopped.is_set():
            try:
                readable, _, _ = select.select([self.connection], [], [], 0.1)
                if not readable:
                    continue
                if self.connection.recv(1, socket.MSG_PEEK) == b"":
                    self._cancel_generation(request_id, model_name)
                    return
                stopped.wait(0.05)
            except (OSError, ValueError):
                self._cancel_generation(request_id, model_name)
                return

    def _cancel_generation(self, request_id, model_name):
        return self._cancel_request(request_id, model_name, internal=True)

    def _cancel_request(self, request_id, model_name, internal=False):
        if not request_id:
            return False
        cls = type(self)
        queued = False
        with cls.requests_lock:
            item = cls.cancellable_requests.get(request_id)
            if item is not None and item[2] == getattr(self, "_tenant", "anonymous") and (model_name is None or item[1] == model_name):
                item[0].set()
                queued = True
        if not queued and not internal:
            return False
        active = self.registry.cancel(request_id, model_name) if self.registry else (
            hasattr(self.generator, "cancel") and self.generator.cancel(request_id)
        )
        return queued or active

    @staticmethod
    def _continuation(generator, prompt, text):
        if getattr(generator, "includes_prompt", False) and text.startswith(prompt):
            return text[len(prompt):]
        return text

    @staticmethod
    def _apply_stop(text, stops):
        positions=[text.find(stop) for stop in stops if stop in text]
        return (text[:min(positions)],True) if positions else (text,False)

def serve(runtime, host="127.0.0.1", port=8080, generator=None, api_key=None, api_keys=None, rate=20.0, registry=None, model_name=None, max_concurrent=1, queue_timeout=30.0, max_new_tokens=4096, max_prompt_chars=1024*1024, tls_certfile=None, tls_keyfile=None, tls_client_ca=None, tls_require_client_cert=False, audit_enabled=True):
    Handler.runtime = runtime
    Handler.generator = generator
    Handler.guard = RequestGuard(api_key=api_key, api_keys=api_keys, rate=rate)
    Handler.audit_enabled = bool(audit_enabled)
    Handler.registry = registry
    if model_name is not None:
        Handler.model_name = model_name
    Handler.inference_slots = FifoAdmissionController(max_concurrent)
    Handler.queue_timeout = float(queue_timeout)
    Handler.max_new_tokens = max(1, int(max_new_tokens))
    Handler.max_prompt_chars = max(1, int(max_prompt_chars))
    with Handler.metrics_lock:
        Handler.waiting_generations = Handler.active_generations = 0
        Handler.generation_calls = Handler.generation_failures = Handler.generation_cancellations = Handler.queue_timeouts = 0
        Handler.generation_total_ms = 0.0
        Handler.queue_wait_seconds_sum = Handler.queue_wait_seconds_max = 0.0
        Handler.queue_wait_seconds_count = 0
        Handler.generation_duration_seconds_sum = 0.0
        Handler.generation_duration_seconds_count = 0
        Handler.prompt_tokens_total = Handler.completion_tokens_total = Handler.tokens_total = 0
        Handler.prefix_cache_hits_total = Handler.prefix_tokens_reused_total = 0
    with Handler.requests_lock:
        Handler.cancellable_requests = {}
    server = ThreadingHTTPServer((host, port), Handler)
    if bool(tls_certfile) != bool(tls_keyfile):
        server.server_close()
        raise ValueError("TLS certificate and key must be configured together")
    if tls_require_client_cert and not tls_client_ca:
        server.server_close()
        raise ValueError("TLS client CA is required when client certificates are mandatory")
    if tls_certfile:
        try:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.minimum_version = ssl.TLSVersion.TLSv1_2
            context.load_cert_chain(tls_certfile, tls_keyfile)
            if tls_client_ca:
                context.load_verify_locations(cafile=tls_client_ca)
                context.verify_mode = ssl.CERT_REQUIRED if tls_require_client_cert else ssl.CERT_OPTIONAL
            server.socket = context.wrap_socket(server.socket, server_side=True)
        except Exception:
            server.server_close()
            raise
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if registry is not None: registry.close()
