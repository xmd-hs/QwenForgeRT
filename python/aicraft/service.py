"""Command-line entry point for the demo and CUDA-backed HTTP service."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .compiler import Compiler
from .cuda_generator import CudaQwenGenerator
from .gpu_memory import CudaMemoryProbe
from .generation import Generator
from .ir import Graph, Node
from .persistent_cuda_generator import PersistentCudaQwenGenerator
from .registry import ModelRegistry
from .runtime import Runtime
from .server import serve
from .tokenizer import ByteTokenizer
from .toy_lm import ToyLanguageModel


def build_demo_runtime():
    graph = Graph(outputs=["gelu"])
    graph.add(Node("Input", name="x"))
    graph.add(Node("Const", attrs={"value": np.ones((4,), dtype=np.float32)}, name="bias"))
    graph.add(Node("Linear", inputs=["x"], attrs={"weight": np.eye(4, dtype=np.float32)}, name="linear"))
    graph.add(Node("Add", inputs=["linear", "bias"], name="add"))
    graph.add(Node("GELU", inputs=["add"], name="gelu"))
    return Runtime(Compiler("reference").compile(graph))


def parse_cuda_model_spec(spec):
    name, separator, directory = spec.partition("=")
    name, directory = name.strip(), directory.strip()
    if not separator or not name or not directory:
        raise argparse.ArgumentTypeError("CUDA 模型格式必须为 名称=模型目录")
    return name, Path(directory)


def estimate_model_memory_mib(model_dir, overhead_factor=2.0):
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise ValueError(f"CUDA 模型目录不存在: {model_dir}")
    if overhead_factor <= 0:
        raise ValueError("CUDA 显存开销系数必须大于 0")
    files = list(model_dir.rglob("*.safetensors"))
    if not files:
        raise ValueError(f"CUDA 模型目录中没有 safetensors 权重: {model_dir}")
    return sum(path.stat().st_size for path in files) / (1024 * 1024) * float(overhead_factor)


def parse_cuda_device_list(value):
    try:
        devices = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("CUDA Tensor Parallel 设备必须是逗号分隔的整数") from error
    if not devices or any(device < 0 for device in devices) or len(set(devices)) != len(devices):
        raise argparse.ArgumentTypeError("CUDA Tensor Parallel 设备不能为空、不能为负且不能重复")
    return devices


def load_api_key_file(path):
    value = Path(path).read_text(encoding="utf-8").strip()
    if not value or "\n" in value or "\r" in value:
        raise ValueError("API key file must contain exactly one non-empty line")
    return value


def load_auth_config(path):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("keys"), dict):
        raise ValueError("auth config must be an object with a keys object")
    return document["keys"]


def _cuda_factory(model_dir, executable, persistent, timeout, tensor_parallel_devices=()):
    generator_type = PersistentCudaQwenGenerator if persistent else CudaQwenGenerator
    if tensor_parallel_devices and not persistent:
        raise ValueError("Tensor Parallel 需要常驻 CUDA Worker")
    worker_args = ("--tp-devices=" + ",".join(map(str, tensor_parallel_devices)),) if tensor_parallel_devices else ()
    return lambda: generator_type(model_dir, executable, timeout_seconds=timeout, worker_args=worker_args) if persistent else generator_type(model_dir, executable, timeout_seconds=timeout)


def _parser():
    parser = argparse.ArgumentParser(prog="aicraft-serve")
    parser.add_argument("--host", default=os.getenv("AICRAFT_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("AICRAFT_PORT", "8080")))
    parser.add_argument("--api-key", default=os.getenv("AICRAFT_API_KEY"))
    parser.add_argument("--api-key-file", default=os.getenv("AICRAFT_API_KEY_FILE"))
    parser.add_argument("--auth-config", default=os.getenv("AICRAFT_AUTH_CONFIG"))
    parser.add_argument("--tls-cert", default=os.getenv("AICRAFT_TLS_CERT"))
    parser.add_argument("--tls-key", default=os.getenv("AICRAFT_TLS_KEY"))
    parser.add_argument("--tls-client-ca", default=os.getenv("AICRAFT_TLS_CLIENT_CA"))
    parser.add_argument("--tls-require-client-cert", action="store_true")
    parser.add_argument("--disable-audit-log", action="store_true")
    parser.add_argument("--rate", type=float, default=20.0)
    parser.add_argument("--max-concurrent", type=int, default=1)
    parser.add_argument("--queue-timeout", type=float, default=30.0)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--max-prompt-chars", type=int, default=1024 * 1024)
    parser.add_argument("--cuda-model", action="append", default=[], metavar="名称=模型目录")
    parser.add_argument("--cuda-model-dir")
    parser.add_argument("--cuda-model-name", default="qwen2.5-0.5b-instruct")
    parser.add_argument("--cuda-executable")
    parser.add_argument("--cuda-memory-budget-mib", type=float)
    parser.add_argument("--cuda-memory-overhead-factor", type=float, default=2.0)
    parser.add_argument("--cuda-kv-cache-reserve-mib", type=float, default=512.0)
    parser.add_argument("--cuda-memory-device", type=int, default=0)
    parser.add_argument("--cuda-timeout", type=float, default=120.0)
    parser.add_argument("--cuda-tp-devices", type=parse_cuda_device_list, default=(), metavar="0,1")
    parser.add_argument("--no-persistent-worker", action="store_true")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    configured_auth = sum(value is not None for value in (args.api_key, args.api_key_file, args.auth_config))
    if configured_auth > 1:
        raise SystemExit("configure only one of --api-key, --api-key-file, or --auth-config")
    try:
        api_key = load_api_key_file(args.api_key_file) if args.api_key_file else args.api_key
        api_keys = load_auth_config(args.auth_config) if args.auth_config else None
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"invalid authentication configuration: {error}") from error
    specs = [parse_cuda_model_spec(spec) for spec in args.cuda_model]
    if args.cuda_model_dir:
        specs.append((args.cuda_model_name, Path(args.cuda_model_dir)))
    names = [name for name, _ in specs]
    if len(names) != len(set(names)):
        raise SystemExit("CUDA 模型名称不能重复")
    if specs and not args.cuda_executable:
        raise SystemExit("配置 CUDA 模型时必须提供 --cuda-executable")

    try:
        probe_devices = args.cuda_tp_devices or (args.cuda_memory_device,)
        memory_probe = CudaMemoryProbe(probe_devices) if specs else None
        registry = ModelRegistry(memory_budget_mib=args.cuda_memory_budget_mib,
                                 memory_probe=memory_probe,
                                 kv_cache_reserve_mib=args.cuda_kv_cache_reserve_mib)
    except ValueError as error:
        raise SystemExit(f"invalid CUDA memory configuration: {error}") from error
    runtime = build_demo_runtime()

    if specs:
        for name, model_dir in specs:
            memory_mib = estimate_model_memory_mib(model_dir, args.cuda_memory_overhead_factor)
            registry.register_lazy(
                name,
                _cuda_factory(model_dir, args.cuda_executable, not args.no_persistent_worker, args.cuda_timeout, args.cuda_tp_devices),
                runtime=runtime,
                metadata={"backend": "cuda", "model_dir": str(model_dir), "tensor_parallel_devices": list(args.cuda_tp_devices)},
                memory_mib=memory_mib,
            )
        default_name = specs[0][0]
        generator = registry.get(default_name)["generator"]
    else:
        default_name = "aicraft-demo"
        generator = Generator(ToyLanguageModel(), ByteTokenizer())
        registry.register(default_name, generator, runtime=runtime, metadata={"backend": "reference"})

    serve(runtime, host=args.host, port=args.port, generator=generator, api_key=api_key, api_keys=api_keys,
          rate=args.rate, registry=registry, model_name=default_name,
          max_concurrent=args.max_concurrent, queue_timeout=args.queue_timeout,
          max_new_tokens=args.max_new_tokens, max_prompt_chars=args.max_prompt_chars,
          tls_certfile=args.tls_cert, tls_keyfile=args.tls_key, tls_client_ca=args.tls_client_ca,
          tls_require_client_cert=args.tls_require_client_cert, audit_enabled=not args.disable_audit_log)


if __name__ == "__main__":
    main()
