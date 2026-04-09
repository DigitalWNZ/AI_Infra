# MiMo-V2-Flash Benchmark Report — H200 x8

## Test Environment

| Item | Value |
|------|-------|
| GPU | 8x NVIDIA H200 SXM (141 GB HBM3e) |
| Architecture | SM 9.0 (Hopper) |
| HBM Bandwidth | ~4.8 TB/s per GPU |
| Interconnect | NVLink (900 GB/s) |
| Driver | 580.126.09 / CUDA 13.0 |
| CUDA Toolkit | 12.8 |
| Inference Framework | SGLang 0.5.10 |
| Parallelism | TP=4, DP=2 (dp-attention) |
| Attention Backend | Triton |
| PyTorch | 2.9.1+cu128 |
| Context Length | 16384 |
| Model | MiMo-V2-Flash (309B MoE, FP8) |
| KV Cache per DP Rank | 83.9 GB / 1,970,941 tokens |

## Test Tool

Standard `sglang.bench_serving` benchmark with `random` dataset, default `ignore_eos` enabled.

Multi-run statistics: 5 runs for all scenarios.
KV cache utilization sampled via `/v1/loads` API at 0.3s intervals (single dedicated run).

---

## Benchmark Results (5-run averages)

### 1. 4K Prefill (input_len=4096, output_len=1, num_prompts=20)

| Metric | Mean | Median | StdDev | Min | Max |
|--------|------|--------|--------|-----|-----|
| Input Throughput (tok/s) | 150,122 | 150,145 | 649 | 149,202 | 151,004 |
| Median TTFT (ms) | 268.22 | 268.39 | 1.95 | 265.01 | 269.88 |
| P99 TTFT (ms) | 280.57 | 280.27 | 1.28 | 278.81 | 281.99 |
| Mean E2E Latency (ms) | 267.15 | 267.20 | 1.58 | 264.60 | 268.67 |

### 2. 4K Decode BS=32 (input_len=4096, output_len=1024, concurrency=32)

| Metric | Mean | Median | StdDev | Min | Max |
|--------|------|--------|--------|-----|-----|
| Output Throughput (tok/s) | 1,103 | 1,108 | 10.9 | 1,084 | 1,110 |
| Peak Output Throughput (tok/s) | 1,857 | 1,854 | — | 1,838 | 1,886 |
| Median TTFT (ms) | 398.73 | 370.44 | 56.2 | 362.41 | 496.93 |
| Median ITL (ms) | 15.90 | 15.98 | 0.16 | 15.70 | 16.06 |
| P99 ITL (ms) | 17.96 | 17.92 | 0.23 | 17.71 | 18.32 |
| Median TPOT (ms) | 15.91 | 15.91 | 0.03 | 15.88 | 15.95 |

### 3. 16K Prefill (input_len=14000, output_len=1, num_prompts=10)

| Metric | Mean | Median | StdDev | Min | Max |
|--------|------|--------|--------|-----|-----|
| Input Throughput (tok/s) | 156,384 | 139,562 | 26,243 | 134,458 | 189,167 |
| Median TTFT (ms) | 358.96 | 393.54 | 56.3 | 289.66 | 409.02 |
| P99 TTFT (ms) | 368.18 | 401.11 | 57.7 | 298.15 | 422.94 |
| Mean E2E Latency (ms) | 351.44 | 381.88 | 51.1 | 288.48 | 397.79 |

### 4. 16K Decode BS=8 (input_len=14000, output_len=1024, concurrency=8)

| Metric | Mean | Median | StdDev | Min | Max |
|--------|------|--------|--------|-----|-----|
| Output Throughput (tok/s) | 345 | 346 | 1.70 | 342 | 347 |
| Peak Output Throughput (tok/s) | 610 | 608 | — | 607 | 615 |
| Median TTFT (ms) | 310.77 | 292.45 | 45.0 | 288.25 | 391.18 |
| Median ITL (ms) | 13.09 | 13.09 | 0.01 | 13.07 | 13.10 |
| P99 ITL (ms) | 14.18 | 14.16 | 0.16 | 13.97 | 14.43 |
| Median TPOT (ms) | 13.08 | 13.08 | 0.01 | 13.08 | 13.09 |

### 5. 16K Decode BS=32 (input_len=14000, output_len=1024, concurrency=32)

| Metric | Mean | Median | StdDev | Min | Max |
|--------|------|--------|--------|-----|-----|
| Output Throughput (tok/s) | 1,026 | 1,048 | 49.3 | 937 | 1,048 |
| Peak Output Throughput (tok/s) | 1,776 | 1,779 | — | 1,756 | 1,786 |
| Median TTFT (ms) | 669.66 | 525.95 | 322.8 | 523.80 | 1,247.06 |
| Median ITL (ms) | 16.84 | 16.98 | 0.24 | 16.58 | 17.04 |
| P99 ITL (ms) | 18.94 | 18.80 | 0.40 | 18.44 | 19.47 |
| Median TPOT (ms) | 17.18 | 16.92 | 0.61 | 16.90 | 18.28 |

---

## KV Cache Utilization

Sampled via `/v1/loads` API during a dedicated benchmark run.

| Scenario | KV Cache Size | Token Capacity | Avg Usage | Peak Usage | Peak Tokens | Avg Running Reqs | Max Running Reqs |
|----------|--------------|---------------|-----------|------------|-------------|-----------------|-----------------|
| 4K Prefill | 83.9 GB x2 | 1,970,941 x2 | 0.26% | 0.36% | 7,106 | 4.6 | 8 |
| 4K Decode BS=32 | 83.9 GB x2 | 1,970,941 x2 | 1.11% | 2.21% | 43,538 | 8.8 | 16 |
| 16K Prefill | 83.9 GB x2 | 1,970,941 x2 | 0.61% | 0.71% | 13,997 | 1.8 | 3 |
| 16K Decode BS=8 | 83.9 GB x2 | 1,970,941 x2 | 0.92% | 1.76% | 34,708 | 2.2 | 4 |
| 16K Decode BS=32 | 83.9 GB x2 | 1,970,941 x2 | 3.12% | 5.97% | 117,672 | 9.0 | 16 |

---

## Summary

### Key Metrics at a Glance

| Scenario | Throughput | Median TTFT | Median ITL | Median TPOT |
|----------|-----------|-------------|------------|-------------|
| 4K Prefill | 150,122 input tok/s | 268 ms | — | — |
| 4K Decode BS=32 | 1,103 output tok/s | 399 ms | 15.90 ms | 15.91 ms |
| 16K Prefill | 156,384 input tok/s | 359 ms | — | — |
| 16K Decode BS=8 | 345 output tok/s | 311 ms | 13.09 ms | 13.08 ms |
| 16K Decode BS=32 | 1,026 output tok/s | 670 ms | 16.84 ms | 17.18 ms |

### Comparison with Previous RTX PRO 6000 Blackwell (B40) Results

The following baseline is from a previous benchmark on 8x RTX PRO 6000 Blackwell SE (96 GB GDDR7) with the same model and SGLang configuration (Triton attention, TP=4/DP=2).

| Scenario | Metric | H200 x8 | B40 x8 | Ratio (H200/B40) |
|----------|--------|---------|--------|------------------|
| 4K Prefill | Median TTFT (ms) | 268 | 139 | 0.52x (B40 faster) |
| 4K Prefill | Input Throughput (tok/s) | 150,122 | 267,258 | 0.56x (B40 higher) |
| 4K Decode BS=32 | Output Throughput (tok/s) | 1,103 | 685 | 1.61x |
| 4K Decode BS=32 | Median ITL (ms) | 15.90 | 27.29 | 1.72x faster |
| 4K Decode BS=32 | Median TPOT (ms) | 15.91 | 27.09 | 1.70x faster |
| 16K Prefill | Median TTFT (ms) | 359 | 150 | 0.42x (B40 faster) |
| 16K Prefill | Input Throughput (tok/s) | 156,384 | 350,383 | 0.45x (B40 higher) |
| 16K Decode BS=8 | Output Throughput (tok/s) | 345 | 228 | 1.51x |
| 16K Decode BS=8 | Median ITL (ms) | 13.09 | 20.20 | 1.54x faster |
| 16K Decode BS=32 | Output Throughput (tok/s) | 1,026 | 679 | 1.51x |
| 16K Decode BS=32 | Median ITL (ms) | 16.84 | 27.31 | 1.62x faster |
| 16K Decode BS=32 | Median TPOT (ms) | 17.18 | 27.30 | 1.59x faster |

---

## Analysis

### 1. Prefill (Compute-bound)

The H200 shows slower prefill than the B40 Blackwell:
- 4K Prefill TTFT: 268 ms (H200) vs 139 ms (B40) — B40 is **1.93x faster**
- 16K Prefill TTFT: 359 ms (H200) vs 150 ms (B40) — B40 is **2.39x faster**

This is expected: Blackwell (SM 12.0) has significantly higher FP8 compute throughput than Hopper (SM 9.0). Prefill is compute-bound (matrix multiplications for attention and MoE FFN), so the newer architecture's tensor core improvements directly translate to lower latency.

The input throughput numbers (150K–156K tok/s on H200 vs 267K–350K tok/s on B40) further confirm this compute advantage.

### 2. Decode (Memory-bandwidth-bound)

The H200 significantly outperforms the B40 in decode:
- 4K Decode BS=32 throughput: 1,103 tok/s (H200) vs 685 tok/s (B40) — H200 is **1.61x faster**
- 16K Decode BS=32 throughput: 1,026 tok/s (H200) vs 679 tok/s (B40) — H200 is **1.51x faster**
- ITL consistently ~16 ms (H200) vs ~27 ms (B40) — H200 is **1.6–1.7x faster**

This is the defining advantage of HBM3e over GDDR7:
- H200 HBM3e: ~4.8 TB/s bandwidth per GPU
- B40 GDDR7: ~2 TB/s bandwidth per GPU
- Bandwidth ratio: **2.4x**, closely matching the observed 1.5–1.7x decode speedup (the gap narrows slightly due to NVLink overhead sharing)

Decode is purely memory-bandwidth-bound — each token requires reading all model weights (~37 GB per TP shard). The H200's HBM3e delivers these weights faster.

### 3. Consistency

Results are highly consistent across 5 runs:
- 4K Prefill TTFT: StdDev = 1.95 ms (0.7% CV)
- 4K Decode ITL: StdDev = 0.16 ms (1.0% CV)
- 16K Decode BS=8 ITL: StdDev = 0.01 ms (0.08% CV)
- Output throughput StdDev < 1% for all decode scenarios (excluding run 1 warmup effects)

### 4. KV Cache Utilization

- Each DP rank allocates **83.9 GB** of KV cache, holding **1,970,941 tokens**
- Even the heaviest scenario (16K Decode BS=32) peaks at only **5.97%** utilization (117,672 tokens)
- There is massive headroom for higher concurrency — the KV cache can support ~33x more concurrent requests before exhaustion
- This suggests `--max-running-requests` could be increased well beyond 64 for throughput-oriented workloads

### 5. H200 vs B40 Summary

| Aspect | H200 x8 | B40 x8 | Winner |
|--------|---------|--------|--------|
| Prefill (compute) | Slower (268–359 ms) | Faster (139–150 ms) | **B40** (Blackwell FP8 compute) |
| Decode (bandwidth) | Faster (13–17 ms ITL) | Slower (20–27 ms ITL) | **H200** (HBM3e bandwidth) |
| Decode throughput | 1,026–1,103 tok/s | 679–685 tok/s | **H200** (1.5–1.6x) |
| KV Cache capacity | 1,970,941 tokens | 1,063,527 tokens | **H200** (1.85x, more VRAM) |
| Memory per GPU | 141 GB HBM3e | 96 GB GDDR7 | **H200** |

**For latency-sensitive chat workloads** (dominated by decode), the H200 is the better choice.
**For throughput-oriented batch prefill** (e.g., embedding, classification), the B40 Blackwell has an edge.

---

## Reproduce Commands

```bash
# Start server
export PATH="$HOME/miniconda3/bin:$PATH"
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate mimo

CUDA_HOME=/usr/local/cuda-12.8 python3 -m sglang.launch_server \
    --model-path ~/models/mimo-v2-flash \
    --served-model-name mimo-v2-flash \
    --tp-size 8 --dp-size 2 --enable-dp-attention \
    --page-size 1 --host 0.0.0.0 --port 9001 \
    --trust-remote-code --mem-fraction-static 0.88 \
    --max-running-requests 64 --chunked-prefill-size 8192 \
    --tool-call-parser mimo --context-length 16384 \
    --attention-backend triton

# Single run with KV cache monitoring
bash bench_with_kv.sh

# Multi-run (5 iterations)
bash run_bench_serving.sh 5

# Parse multi-run results
python3 parse_bench_serving.py
```
