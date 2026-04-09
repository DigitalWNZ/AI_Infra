# MiMo-V2-Flash 性能测试报告

## 测试环境

| 项目 | 本机 (RTX PRO 6000 Blackwell) | 对比基线 (H200) |
|------|------------------------------|----------------|
| GPU | 8x RTX PRO 6000 SE (96GB) | 8x H200 (80GB) |
| 架构 | SM 12.0 (Blackwell) | SM 9.0 (Hopper) |
| 驱动 | 580.126.09 / CUDA 13.0 | - |
| 推理框架 | SGLang 0.5.10 | SGLang (GPU) |
| 并行策略 | TP=4, DP=2 (dp-attention) | - |
| Attention | Triton backend | FlashInfer |
| PyTorch | 2.9.1+cu128 | - |
| Context Length | 16384 | - |

## 测试工具

使用 `sglang.bench_serving` 标准基准测试工具，`random` 数据集，`--disable-ignore-eos`。

---

## 测试结果

### 1. 4K Prefill (input_len=4096, output_len=1)

| 指标 | RTX PRO 6000 x8 | H200 x8 | 对比 |
|------|-----------------|---------|------|
| Input Throughput | 10,735 tok/s | 49,438 tok/s | 0.22x |
| Median TTFT | 2,674.95 ms | 293.73 ms | 9.1x 慢 |
| P99 TTFT | 4,056.76 ms | - | - |

### 2. 4K Decode (input_len=4096, output_len=1024, BS=32)

| 指标 | RTX PRO 6000 x8 | H200 x8 | 对比 |
|------|-----------------|---------|------|
| Output Throughput | 552.95 tok/s | 1,978 tok/s | 0.28x |
| Peak Output Throughput | 1,116 tok/s | - | - |
| Median TTFT | 4,081.98 ms | - | - |
| Median ITL | 27.05 ms | 16.18 ms | 1.67x 慢 |
| P99 ITL | 28.27 ms | - | - |
| Median TPOT | 29.97 ms | 16.18 ms | 1.85x 慢 |

### 3. 16K Prefill (input_len=14000, output_len=1)

| 指标 | RTX PRO 6000 x8 | H200 x8 | 对比 |
|------|-----------------|---------|------|
| Input Throughput | 14,634 tok/s | 49,767 tok/s | 0.29x |
| Median TTFT | 3,442.90 ms | 566.96 ms | 6.1x 慢 |
| P99 TTFT | 3,983.56 ms | - | - |

### 4. 16K Decode BS=8 (input_len=14000, output_len=1024, BS=8)

| 指标 | RTX PRO 6000 x8 | H200 x8 | 对比 |
|------|-----------------|---------|------|
| Output Throughput | 204.18 tok/s | - | - |
| Peak Output Throughput | 392 tok/s | - | - |
| Median TTFT | 2,182.40 ms | - | - |
| Median ITL | 20.17 ms | - | - |
| Median TPOT | 20.34 ms | - | - |

### 5. 16K Decode BS=32 (input_len=14000, output_len=1024, BS=32)

| 指标 | RTX PRO 6000 x8 | H200 x8 | 对比 |
|------|-----------------|---------|------|
| Output Throughput | 475.41 tok/s | 2,057 tok/s | 0.23x |
| Peak Output Throughput | 1,122 tok/s | - | - |
| Median TTFT | 3,921.37 ms | - | - |
| Median ITL | 27.42 ms | 15.56 ms | 1.76x 慢 |
| Median TPOT | 36.73 ms | 15.56 ms | 2.36x 慢 |

---

## 汇总对比

| 场景 | 指标 | RTX PRO 6000 x8 | H200 x8 | 比值 |
|------|------|-----------------|---------|------|
| 4K Prefill | Throughput (tok/s) | 10,735 | 49,438 | 0.22x |
| 4K Prefill | TTFT (ms) | 2,675 | 294 | 9.1x 慢 |
| 4K Decode BS=32 | Throughput (tok/s) | 553 | 1,978 | 0.28x |
| 4K Decode BS=32 | ITL (ms) | 27.05 | 16.18 | 1.67x 慢 |
| 16K Prefill | Throughput (tok/s) | 14,634 | 49,767 | 0.29x |
| 16K Prefill | TTFT (ms) | 3,443 | 567 | 6.1x 慢 |
| 16K Decode BS=32 | Throughput (tok/s) | 475 | 2,057 | 0.23x |
| 16K Decode BS=32 | ITL (ms) | 27.42 | 15.56 | 1.76x 慢 |

---

## 分析

### 性能差距原因

1. **HBM 带宽差异**: H200 (4.8 TB/s HBM3e) vs RTX PRO 6000 Blackwell (~2 TB/s GDDR7) — 约 2.4x 带宽差距，decode 阶段是 memory-bound，直接影响吞吐
2. **NVLink 互联**: H200 使用 NVLink 高速互联 (900 GB/s)，RTX PRO 6000 可能使用 PCIe — TP 通信开销更大
3. **Attention 后端**: 本机使用 Triton 后端 (非 FlashInfer)，存在性能差距
4. **CUDA toolkit 限制**: 使用 CUDA 12.8 toolkit (非 12.9+)，部分内核可能未达到最优
5. **无 MTP**: H200 基线可能启用了 MTP (Multi-Token Prediction)，报告显示 MTP 可 2x 提升 decode 吞吐

### 优化方向

1. 升级 CUDA toolkit 到 12.9+，启用原生 FlashInfer attention
2. 探索启用 MTP (3 层 MTP 设计)
3. 调优 `--mem-fraction-static` 和 batch size 上限
4. 启用 CUDA Graph (`--disable-cuda-graph` 当前未使用，但默认可能已开启)
5. 测试不同 DP/TP 配置组合

---

## 复现命令

```bash
# 启动服务
FLASHINFER_CUDA_ARCH_LIST="12.0f" python3 -m sglang.launch_server \
    --model-path /home/wangez/mimo_on_b40/mimo-v2-flash \
    --served-model-name mimo-v2-flash \
    --tp-size 8 --dp-size 2 --enable-dp-attention \
    --page-size 1 --host 0.0.0.0 --port 9001 \
    --trust-remote-code --mem-fraction-static 0.88 \
    --max-running-requests 64 --chunked-prefill-size 8192 \
    --tool-call-parser mimo --context-length 16384 --attention-backend triton

# 4K Prefill
python3 -m sglang.bench_serving --backend sglang-oai --base-url http://localhost:9001 \
    --model mimo-v2-flash --tokenizer /path/to/mimo-v2-flash \
    --dataset-name random --random-input-len 4096 --random-output-len 1 \
    --num-prompts 20 --request-rate 1000 --disable-stream --disable-ignore-eos

# 4K Decode BS=32
python3 -m sglang.bench_serving --backend sglang-oai --base-url http://localhost:9001 \
    --model mimo-v2-flash --tokenizer /path/to/mimo-v2-flash \
    --dataset-name random --random-input-len 4096 --random-output-len 1024 \
    --num-prompts 32 --max-concurrency 32 --request-rate 1000 --disable-ignore-eos

# 16K Prefill
python3 -m sglang.bench_serving --backend sglang-oai --base-url http://localhost:9001 \
    --model mimo-v2-flash --tokenizer /path/to/mimo-v2-flash \
    --dataset-name random --random-input-len 14000 --random-output-len 1 \
    --num-prompts 10 --request-rate 1000 --disable-stream --disable-ignore-eos

# 16K Decode BS=8
python3 -m sglang.bench_serving --backend sglang-oai --base-url http://localhost:9001 \
    --model mimo-v2-flash --tokenizer /path/to/mimo-v2-flash \
    --dataset-name random --random-input-len 14000 --random-output-len 1024 \
    --num-prompts 8 --max-concurrency 8 --request-rate 1000 --disable-ignore-eos

# 16K Decode BS=32
python3 -m sglang.bench_serving --backend sglang-oai --base-url http://localhost:9001 \
    --model mimo-v2-flash --tokenizer /path/to/mimo-v2-flash \
    --dataset-name random --random-input-len 14000 --random-output-len 1024 \
    --num-prompts 32 --max-concurrency 32 --request-rate 1000 --disable-ignore-eos
```
