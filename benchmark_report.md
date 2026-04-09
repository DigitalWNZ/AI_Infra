# MiMo-V2-Flash Benchmark Report

## 测试环境

| 项目 | RTX PRO 6000 Blackwell (本机) | H200 (对比基线) |
|------|-------------------------------|-----------------|
| GPU | 8x RTX PRO 6000 SE (96GB GDDR7) | 8x H200 (80GB HBM3e) |
| 架构 | SM 12.0 (Blackwell) | SM 9.0 (Hopper) |
| 显存带宽 | ~2 TB/s per GPU | ~4.8 TB/s per GPU |
| 驱动 | 580.126.09 / CUDA 13.0 | - |
| 推理框架 | SGLang 0.5.10 | SGLang |
| 并行策略 | TP=4, DP=2 (dp-attention) | - |
| Attention | Triton backend | FlashInfer |
| Context Length | 16384 | - |

## 测试工具

使用 `sglang.bench_serving` 标准基准测试工具，`random` 数据集，默认启用 `ignore_eos`。

KV Cache 利用率通过 `/v1/loads` API 在测试过程中以 0.3s 间隔采样。

---

## 测试结果

### 1. 4K Prefill (input_len=4096, output_len=1, num_prompts=20)

| 指标 | RTX PRO 6000 x8 | H200 x8 | 比值 |
|------|-----------------|---------|------|
| Median TTFT | 139.28 ms | 293.73 ms | **2.11x 更快** |
| P99 TTFT | 152.05 ms | - | - |
| Input Throughput | 267,258 tok/s | 49,438 tok/s | (并发聚合，不可直接对比) |
| KV 利用率 (avg / max) | 0% / 0.10% | - | - |

### 2. 4K Decode BS=32 (input_len=4096, output_len=1024, concurrency=32)

| 指标 | RTX PRO 6000 x8 | H200 x8 | 比值 |
|------|-----------------|---------|------|
| Output Throughput | 684.61 tok/s | 1,978 tok/s | 0.35x |
| Peak Output Throughput | 1,085 tok/s | - | - |
| Median TTFT | 183.27 ms | - | - |
| Median ITL | 27.29 ms | 16.18 ms | 0.59x |
| Median TPOT | 27.09 ms | 16.18 ms | 0.60x |
| P99 ITL | 33.56 ms | - | - |
| KV 利用率 (avg / max) | 2.03% / 4.11% | - | - |
| KV 峰值 Tokens | 43,666 / 1,063,527 | - | - |
| Running Reqs (avg / max) | 8.7 / 16 | - | - |

### 3. 16K Prefill (input_len=14000, output_len=1, num_prompts=10)

| 指标 | RTX PRO 6000 x8 | H200 x8 | 比值 |
|------|-----------------|---------|------|
| Median TTFT | 149.70 ms | 566.96 ms | **3.78x 更快** |
| P99 TTFT | 158.77 ms | - | - |
| Input Throughput | 350,383 tok/s | 49,767 tok/s | (并发聚合，不可直接对比) |
| KV 利用率 (avg / max) | 0% / 0% | - | - |

### 4. 16K Decode BS=8 (input_len=14000, output_len=1024, concurrency=8)

| 指标 | RTX PRO 6000 x8 | H200 x8 | 比值 |
|------|-----------------|---------|------|
| Output Throughput | 227.96 tok/s | - | - |
| Peak Output Throughput | 384 tok/s | - | - |
| Median TTFT | 151.63 ms | - | - |
| Median ITL | 20.20 ms | - | - |
| Median TPOT | 20.28 ms | - | - |
| P99 ITL | 21.36 ms | - | - |
| KV 利用率 (avg / max) | 1.71% / 3.26% | - | - |
| KV 峰值 Tokens | 34,672 / 1,063,527 | - | - |
| Running Reqs (avg / max) | 2.3 / 4 | - | - |

### 5. 16K Decode BS=32 (input_len=14000, output_len=1024, concurrency=32)

| 指标 | RTX PRO 6000 x8 | H200 x8 | 比值 |
|------|-----------------|---------|------|
| Output Throughput | 679.03 tok/s | 2,057 tok/s | 0.33x |
| Peak Output Throughput | 1,085 tok/s | - | - |
| Median TTFT | 257.12 ms | - | - |
| Median ITL | 27.31 ms | 15.56 ms | 0.57x |
| Median TPOT | 27.30 ms | 15.56 ms | 0.57x |
| P99 ITL | 29.58 ms | - | - |
| KV 利用率 (avg / max) | 5.70% / 11.06% | - | - |
| KV 峰值 Tokens | 117,672 / 1,063,527 | - | - |
| Running Reqs (avg / max) | 8.9 / 16 | - | - |

---

## 汇总对比

| 场景 | 指标 | RTX PRO 6000 x8 | H200 x8 | 比值 |
|------|------|-----------------|---------|------|
| 4K Prefill | Median TTFT | 139 ms | 294 ms | **2.11x 更快** |
| 4K Decode BS=32 | Output Throughput | 685 tok/s | 1,978 tok/s | 0.35x |
| 4K Decode BS=32 | Median ITL | 27.3 ms | 16.2 ms | 0.59x |
| 4K Decode BS=32 | Median TPOT | 27.1 ms | 16.2 ms | 0.60x |
| 16K Prefill | Median TTFT | 150 ms | 567 ms | **3.78x 更快** |
| 16K Decode BS=8 | Output Throughput | 228 tok/s | - | - |
| 16K Decode BS=8 | Median ITL | 20.2 ms | - | - |
| 16K Decode BS=32 | Output Throughput | 679 tok/s | 2,057 tok/s | 0.33x |
| 16K Decode BS=32 | Median ITL | 27.3 ms | 15.6 ms | 0.57x |
| 16K Decode BS=32 | Median TPOT | 27.3 ms | 15.6 ms | 0.57x |

## KV Cache 利用率汇总

| 场景 | KV Cache 大小 | Token 容量 | 平均利用率 | 峰值利用率 | 峰值 Tokens |
|------|-------------|-----------|-----------|-----------|------------|
| 4K Prefill | 45.3 GB x2 | 1,063,527 x2 | ~0% | 0.10% | - |
| 4K Decode BS=32 | 45.3 GB x2 | 1,063,527 x2 | 2.03% | 4.11% | 43,666 |
| 16K Prefill | 45.3 GB x2 | 1,063,527 x2 | ~0% | 0% | - |
| 16K Decode BS=8 | 45.3 GB x2 | 1,063,527 x2 | 1.71% | 3.26% | 34,672 |
| 16K Decode BS=32 | 45.3 GB x2 | 1,063,527 x2 | 5.70% | 11.06% | 117,672 |

---

## 结论

### 1. Prefill 阶段 (Compute-bound)

RTX PRO 6000 Blackwell 在 Prefill 阶段表现优异：
- 4K Prefill TTFT 比 H200 快 **2.11 倍** (139ms vs 294ms)
- 16K Prefill TTFT 比 H200 快 **3.78 倍** (150ms vs 567ms)

Blackwell 架构的 FP8 算力优势在计算密集的 Prefill 阶段充分体现。序列越长优势越大，说明 Blackwell 的矩阵计算单元在处理大规模注意力计算时效率更高。

### 2. Decode 阶段 (Memory-bandwidth-bound)

Decode 阶段 RTX PRO 6000 明显落后于 H200：
- Output 吞吐量约为 H200 的 **0.33-0.35x**
- ITL/TPOT 延迟约为 H200 的 **0.57-0.60x**

根本原因是显存带宽差异：GDDR7 (~2 TB/s) vs HBM3e (~4.8 TB/s)，约 2.4 倍差距。Decode 阶段每个 token 需要读取全部模型权重，是纯带宽瓶颈操作。

### 3. KV Cache 利用率

- 每个 DP rank 分配 **45.3 GB** KV Cache 空间，容量 **1,063,527 tokens**
- 即使最重的测试场景 (16K Decode BS=32)，峰值利用率也仅 **11.06%**
- KV Cache 远未成为瓶颈，有大量空间支持更高的并发请求数或更长的上下文

### 4. 性能差距根因分析

| 因素 | 影响 |
|------|------|
| HBM vs GDDR 带宽 | GDDR7 ~2 TB/s vs HBM3e ~4.8 TB/s，2.4x 差距，直接影响 decode 吞吐 |
| NVLink vs PCIe 互联 | H200 NVLink 900 GB/s vs PCIe，TP 通信开销更大 |
| Attention 后端 | Triton (非 FlashInfer)，存在优化空间 |
| MTP 未启用 | H200 可能启用了 Multi-Token Prediction，可提升 decode 吞吐 |

### 5. 优化方向

1. 升级 CUDA toolkit 到 12.9+，启用原生 FlashInfer attention backend
2. 探索启用 MTP (Multi-Token Prediction)
3. 增大 batch size 上限，充分利用闲置的 KV Cache 空间
4. 调优 DP/TP 配置组合
5. 启用 CUDA Graph 优化

---

## 复现命令

```bash
# 启动服务
FLASHINFER_CUDA_ARCH_LIST="12.0f" python3 -m sglang.launch_server \
    --model-path ~/models/mimo-v2-flash \
    --served-model-name mimo-v2-flash \
    --tp-size 8 --dp-size 2 --enable-dp-attention \
    --page-size 1 --host 0.0.0.0 --port 9001 \
    --trust-remote-code --mem-fraction-static 0.88 \
    --max-running-requests 64 --chunked-prefill-size 8192 \
    --tool-call-parser mimo --context-length 16384 --attention-backend triton

# 4K Prefill
python3 -m sglang.bench_serving --backend sglang-oai --base-url http://localhost:9001 \
    --model mimo-v2-flash --tokenizer ~/models/mimo-v2-flash \
    --dataset-name random --random-input-len 4096 --random-output-len 1 \
    --num-prompts 20 --request-rate 1000 --disable-stream

# 4K Decode BS=32
python3 -m sglang.bench_serving --backend sglang-oai --base-url http://localhost:9001 \
    --model mimo-v2-flash --tokenizer ~/models/mimo-v2-flash \
    --dataset-name random --random-input-len 4096 --random-output-len 1024 \
    --num-prompts 32 --max-concurrency 32 --request-rate 1000

# 16K Prefill
python3 -m sglang.bench_serving --backend sglang-oai --base-url http://localhost:9001 \
    --model mimo-v2-flash --tokenizer ~/models/mimo-v2-flash \
    --dataset-name random --random-input-len 14000 --random-output-len 1 \
    --num-prompts 10 --request-rate 1000 --disable-stream

# 16K Decode BS=8
python3 -m sglang.bench_serving --backend sglang-oai --base-url http://localhost:9001 \
    --model mimo-v2-flash --tokenizer ~/models/mimo-v2-flash \
    --dataset-name random --random-input-len 14000 --random-output-len 1024 \
    --num-prompts 8 --max-concurrency 8 --request-rate 1000

# 16K Decode BS=32
python3 -m sglang.bench_serving --backend sglang-oai --base-url http://localhost:9001 \
    --model mimo-v2-flash --tokenizer ~/models/mimo-v2-flash \
    --dataset-name random --random-input-len 14000 --random-output-len 1024 \
    --num-prompts 32 --max-concurrency 32 --request-rate 1000
```
