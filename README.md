# FlashInferRT

FlashInferRT 是面向 NVIDIA GPU 的轻量级 Transformer 推理运行时。项目使用 C++17、CUDA C++ 和 CMake，实现 Qwen2.5-0.5B-Instruct 的单卡 FP16 端到端推理，并提供算子、Runtime、图优化、KV Cache、测试和 HTTP 服务完整链路。

## 已实现能力

- Qwen 24 层 FP16 Prefill/Decode，以及 FP16 与 FP32 真实输出误差回归。
- GEMM、RMSNorm、RoPE、Softmax、GQA Attention、Paged KV Cache 和 GPU 采样算子。
- 分块 Paged Attention、CUDA Graph、前缀缓存、变长批量解码和 Prefill/Decode 分离调度。
- Graph IR、常量折叠、Linear + Bias + GELU 融合、Autotune Cache 和性能回归门禁。
- 常驻 CUDA Worker、OpenAI 风格 HTTP API、取消、限流、指标和容器部署配置。
- 多模型惰性加载、显存预算、空闲 LRU 淘汰、活跃请求租约保护和模型级指标。
- Tensor Parallel 分片规划：rank/device 映射，以及 Attention、KV Head 和 MLP 维度的严格分片校验。
- Tensor Parallel 集合通信契约：rank 同步 all-reduce、超时和故障传播，供后续 NCCL 传输替换。
- NCCL 单进程多设备 communicator：动态加载 NCCL，创建 rank communicator 并提供分组 FP16/FP32 all-reduce。
- Qwen Tensor Parallel 权重加载：QKV/Gate/Up 行分片、O/Down 列分片、Norm 复制，避免完整权重副本。
- 多设备 Qwen FP16 Worker：按 rank 加载局部权重、维护本地 KV Cache 和复制 hidden state，Attention 与 MLP 投影边界均通过 NCCL FP16 all-reduce 同步。

当前单卡本地推理链路已经完整，多 GPU Worker 已完成编译验证；真实多卡 NCCL 推理验收、跨卡 Paged KV/前缀缓存、批量 Decode、生产安全和大规模集群压测仍是后续方向。

## 快速开始

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q -p no:cacheprovider
cmake -S . -B out/cuda -DAICRAFT_ENABLE_CUDA=ON
cmake --build out/cuda --config Release
ctest --test-dir out/cuda -C Release --output-on-failure -j 1
```

详细内容见：[架构与源码阅读](docs/架构与源码阅读.md)、[使用与部署](docs/使用与部署.md)、[测试与性能](docs/测试与性能.md)、[开发状态与优化](docs/开发状态与优化.md)。

项目采用 Apache-2.0 许可证，第三方组件边界见 `NOTICE`。
