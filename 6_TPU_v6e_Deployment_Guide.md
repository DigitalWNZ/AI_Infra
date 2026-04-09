# LLM Deployment on Google Cloud TPU v6e (Trillium)

A comprehensive guide for deploying Large Language Models on TPU v6e, written for engineers familiar with GPU-based LLM deployment (SGLang, vLLM on NVIDIA GPUs).

---

## Table of Contents

1. [TPU v6e Architecture Overview](#1-tpu-v6e-architecture-overview)
2. [GPU vs TPU: Key Conceptual Differences](#2-gpu-vs-tpu-key-conceptual-differences)
3. [Provisioning a TPU v6e VM on GCP](#3-provisioning-a-tpu-v6e-vm-on-gcp)
4. [Environment Setup](#4-environment-setup)
5. [Framework Selection](#5-framework-selection)
6. [Deploying with vLLM on TPU](#6-deploying-with-vllm-on-tpu)
7. [Deploying with JetStream + MaxText](#7-deploying-with-jetstream--maxtext)
8. [Benchmarking on TPU](#8-benchmarking-on-tpu)
9. [TPU Commands Explained](#9-tpu-commands-explained)
10. [Troubleshooting](#10-troubleshooting)
11. [Cost and Performance Comparison](#11-cost-and-performance-comparison)

---

## 1. TPU v6e Architecture Overview

### What is a TPU?

A Tensor Processing Unit (TPU) is Google's custom-designed ASIC (Application-Specific Integrated Circuit) for machine learning workloads. Unlike NVIDIA GPUs which are general-purpose parallel processors adapted for ML, TPUs are purpose-built for matrix operations — the core computation in neural networks.

### TPU v6e (Trillium) Specifications

| Spec | TPU v6e | H200 (for comparison) |
|------|---------|----------------------|
| Architecture | Trillium (2024) | Hopper (2022) |
| Compute Units | 2 TensorCores per chip, each with 2 MXUs | 132 SMs, 528 Tensor Cores |
| BF16 Performance | ~918 TFLOPS per chip | ~1,979 TFLOPS |
| INT8 Performance | ~1,836 TOPS per chip | ~3,958 TOPS |
| HBM | 32 GB HBM per chip | 141 GB HBM3e |
| HBM Bandwidth | ~1.6 TB/s per chip | ~4.8 TB/s |
| Interconnect | ICI (Inter-Chip Interconnect) | NVLink 900 GB/s |
| TDP | ~100W per chip | ~700W |
| Programming Model | XLA (JAX/PyTorch-XLA) | CUDA |

### TPU Topology and Naming

TPU v6e chips are physically arranged in 2D or 3D mesh topologies. The naming convention is:

```
v6e-{N}    where N = number of chips

Examples:
  v6e-1    →  1 chip,   32 GB HBM       (single host)
  v6e-4    →  4 chips, 128 GB HBM       (single host)
  v6e-8    →  8 chips, 256 GB HBM       (single host)
  v6e-16   → 16 chips, 512 GB HBM       (multi-host, 2 VMs)
  v6e-32   → 32 chips,   1 TB HBM       (multi-host, 4 VMs)
  v6e-64   → 64 chips,   2 TB HBM       (multi-host, 8 VMs)
  v6e-256  → 256 chips,  8 TB HBM       (multi-host, 32 VMs)
```

**Single-host vs Multi-host**:
- **Single-host** (v6e-1 to v6e-8): All chips are on one VM. Simpler to manage, chips communicate via ICI on the same board.
- **Multi-host** (v6e-16+): Chips span multiple VMs. Each VM has 8 chips. VMs are connected via ICI over the data center network. You must SSH into each VM and run the serving process on all of them.

### Memory Planning for LLMs

With 32 GB per chip, memory planning is critical:

```
Model Memory per Chip ≈ (Model Size in GB) / (Number of Chips) + KV Cache + Activations

Examples with BF16 (2 bytes/param):
  Llama-3.1-8B   (16 GB BF16)  → fits on v6e-1 (32 GB)
  Llama-3.1-70B  (140 GB BF16) → needs v6e-8 (256 GB) minimum
  Llama-3.1-405B (810 GB BF16) → needs v6e-32 (1 TB) minimum
  MiMo-V2-Flash  (292 GB FP8)  → needs v6e-16 (512 GB), v6e-32 for headroom

With INT8 quantization (1 byte/param):
  Llama-3.1-70B  (70 GB INT8)  → fits on v6e-4 (128 GB)
  Llama-3.1-405B (405 GB INT8) → needs v6e-16 (512 GB)
```

> **Key difference from GPUs**: Each H200 has 141 GB, so 8x H200 = 1,128 GB. To get equivalent memory on TPU v6e, you need v6e-32 (1,024 GB) or v6e-64 (2,048 GB). TPU v6e compensates with lower per-chip cost and efficient inter-chip communication.

---

## 2. GPU vs TPU: Key Conceptual Differences

### The Software Stack

```
GPU Stack                          TPU Stack
─────────                          ─────────
SGLang / vLLM                      JetStream / vLLM (TPU) / MaxText
PyTorch + CUDA                     JAX + XLA  or  PyTorch/XLA
cuDNN / NCCL / FlashAttention      XLA compiler / libtpu / Pallas kernels
NVIDIA Driver                      TPU driver (built into VM image)
NVIDIA GPU Hardware                Google TPU Hardware
```

### Mental Model Translation

| GPU Concept | TPU Equivalent | Notes |
|-------------|---------------|-------|
| `nvidia-smi` | No direct equivalent | Use `jax.devices()`, monitoring APIs, or GCP Console |
| CUDA cores / SMs | MXUs (Matrix Multiply Units) | MXUs are specialized for matmul; no general-purpose compute |
| CUDA | XLA (Accelerated Linear Algebra) | XLA is a compiler, not a runtime — it compiles entire computation graphs |
| `nvcc` (CUDA compiler) | XLA compiler (runs automatically) | No manual compilation step; XLA compiles JAX/PyTorch code on first run |
| Tensor Parallelism (TP) | Tensor Parallelism via GSPMD/pjit | Specified as mesh sharding, not per-rank code |
| NCCL (GPU-to-GPU comms) | ICI (Inter-Chip Interconnect) | Built into TPU hardware, no software library needed |
| NVLink (900 GB/s) | ICI (~400 Gbps per link, multi-link) | ICI is a mesh topology; aggregate bandwidth scales with chip count |
| `CUDA_VISIBLE_DEVICES` | `TPU_VISIBLE_CHIPS` / `TPU_CHIPS_PER_HOST_BOUNDS` | Control chip visibility |
| GPU persistence mode | Always on | TPU driver is always loaded in the VM image |
| CUDA graphs | XLA compilation cache | XLA compiles and caches optimized HLO graphs automatically |
| FlashAttention | Pallas FlashAttention / Splash Attention | TPU has custom attention kernels written in Pallas (TPU kernel language) |
| FP8 quantization | INT8 quantization (AQT) | TPU v6e supports INT8 natively; FP8 support is limited |
| DeepGEMM JIT | XLA fusion passes | XLA automatically fuses and optimizes matrix operations |

### Key Mindset Shifts

1. **No driver installation**: TPU VMs come pre-configured with the TPU runtime. There is no equivalent of "install NVIDIA driver → install CUDA toolkit → install PyTorch+cu128". You just install JAX or PyTorch/XLA and it works.

2. **Compilation instead of kernel libraries**: On GPU, you install pre-compiled kernels (FlashAttention, sgl-kernel). On TPU, the XLA compiler generates optimized kernels from your code. First run is slow (compilation), subsequent runs are fast (cached). This is similar to DeepGEMM JIT but applies to the entire model.

3. **Sharding is declarative**: On GPU, tensor parallelism requires manual rank assignment (`tp-size 8`). On TPU, you declare a logical mesh of devices and how tensors are sharded across it. The XLA compiler handles the rest.

4. **Everything is a VM**: There's no "attach a TPU to an existing VM" (unlike GPU). A TPU VM is a VM that *is* the TPU — the CPU and TPU chips are part of the same node.

---

## 3. Provisioning a TPU v6e VM on GCP

### Prerequisites

```bash
# Install or update gcloud CLI
# https://cloud.google.com/sdk/docs/install
gcloud version
# Needs >= 450.0.0

# Authenticate
gcloud auth login

# Set your project
gcloud config set project YOUR_PROJECT_ID

# Enable required APIs
gcloud services enable tpu.googleapis.com
gcloud services enable compute.googleapis.com
```

### Check TPU v6e Availability

```bash
# List available TPU types in a zone
gcloud compute tpus accelerator-types list --zone=us-east5-b --filter="v6e"

# Common zones with TPU v6e availability (as of 2025):
#   us-east5-b, us-east5-c
#   us-central1-a
#   europe-west4-b
#   us-south1-a
```

### Create a TPU VM

#### Option A: On-demand (immediate, higher cost)

```bash
# Single-host: v6e-8 (8 chips, 256 GB HBM)
gcloud compute tpus tpu-vm create my-tpu-v6e \
    --zone=us-east5-b \
    --accelerator-type=v6e-8 \
    --version=v2-alpha-tpuv6e \
    --preemptible  # optional: ~60-70% cheaper but can be preempted

# Multi-host: v6e-16 (16 chips, 512 GB, 2 VMs)
gcloud compute tpus tpu-vm create my-tpu-v6e-16 \
    --zone=us-east5-b \
    --accelerator-type=v6e-16 \
    --version=v2-alpha-tpuv6e
```

#### Option B: Queued Resources (for guaranteed capacity)

```bash
# Request a v6e-8 with queued resource (waits until capacity is available)
gcloud compute tpus queued-resources create my-queued-tpu \
    --zone=us-east5-b \
    --accelerator-type=v6e-8 \
    --runtime-version=v2-alpha-tpuv6e \
    --node-id=my-tpu-v6e \
    --best-effort  # optional: lower priority but cheaper

# Check status
gcloud compute tpus queued-resources describe my-queued-tpu --zone=us-east5-b
```

### SSH into the TPU VM

```bash
# Single-host TPU VM
gcloud compute tpus tpu-vm ssh my-tpu-v6e --zone=us-east5-b

# Multi-host: SSH into a specific worker (0-indexed)
gcloud compute tpus tpu-vm ssh my-tpu-v6e-16 --zone=us-east5-b --worker=0
gcloud compute tpus tpu-vm ssh my-tpu-v6e-16 --zone=us-east5-b --worker=1

# Run a command on ALL workers simultaneously (essential for multi-host)
gcloud compute tpus tpu-vm ssh my-tpu-v6e-16 --zone=us-east5-b \
    --worker=all --command="hostname"
```

### TPU VM Runtime Versions

The `--version` flag specifies the TPU VM image. Key options:

| Version | Description |
|---------|-------------|
| `v2-alpha-tpuv6e` | Latest stable for v6e, includes JAX + PyTorch/XLA |
| `tpu-ubuntu2204-base` | Minimal Ubuntu image, install frameworks yourself |

> **Recommendation**: Use `v2-alpha-tpuv6e` — it comes with JAX, PyTorch/XLA, and libtpu pre-installed.

### Attach Persistent Storage (for large models)

TPU VMs have limited boot disk space. For large models, attach a persistent disk or use GCS:

```bash
# Option A: Google Cloud Storage (recommended — no disk management)
# Upload model to GCS, download to VM at runtime
gsutil -m cp -r gs://your-bucket/models/llama-70b ~/models/

# Option B: Attach a persistent disk
gcloud compute disks create model-disk \
    --size=1000GB --type=pd-ssd --zone=us-east5-b

gcloud compute tpus tpu-vm attach-disk my-tpu-v6e \
    --zone=us-east5-b \
    --disk=model-disk \
    --mode=read-write

# SSH in and mount
sudo mkfs.ext4 /dev/sdb
sudo mkdir -p /mnt/models
sudo mount /dev/sdb /mnt/models
```

---

## 4. Environment Setup

### Pre-flight Checks (after SSH into TPU VM)

```bash
# Check TPU chips are visible
ls /dev/accel*
# Should show: /dev/accel0 /dev/accel1 ... /dev/accel7 (for v6e-8)
# These are TPU device files — equivalent of /dev/nvidia* on GPU

# Check TPU chip count
ls /dev/accel* | wc -l
# Should match your accelerator type (8 for v6e-8)

# Check TPU runtime
cat /etc/tpu_runtime_version
# Shows the TPU runtime/driver version

# Check Python version
python3 --version
# The v2-alpha image comes with Python 3.10

# Check available memory
free -h
# TPU VMs typically have ~200-400 GB system RAM (for model loading staging)

# Check disk space
df -h /home
```

### Install JAX (if not pre-installed)

```bash
# Check if JAX is already available
python3 -c "import jax; print(jax.__version__); print(jax.devices())"
# On v2-alpha image, this should work out of the box
# Output should show TpuDevice entries, e.g.:
# [TpuDevice(id=0, ...), TpuDevice(id=1, ...), ..., TpuDevice(id=7, ...)]

# If JAX is not installed or needs updating:
pip install -U "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
```

### Install PyTorch/XLA (if needed for vLLM)

```bash
# Check if PyTorch/XLA is available
python3 -c "import torch; import torch_xla; print(torch.__version__); print(torch_xla.__version__)"

# If not installed:
pip install torch torch_xla[tpu] -f https://storage.googleapis.com/libtpu-releases/index.html
```

### Verify TPU Access

```bash
# JAX verification (most reliable test)
python3 -c "
import jax
print(f'JAX version: {jax.__version__}')
print(f'Devices: {jax.device_count()} TPU chips')
for d in jax.devices():
    print(f'  {d}')
# Run a simple computation on TPU
import jax.numpy as jnp
x = jnp.ones((1000, 1000))
y = jnp.dot(x, x)
print(f'Matmul result shape: {y.shape}, sum: {y[0,0]:.0f}')
print('TPU is working!')
"

# PyTorch/XLA verification
python3 -c "
import torch
import torch_xla.core.xla_model as xm
device = xm.xla_device()
print(f'XLA device: {device}')
t = torch.randn(1000, 1000, device=device)
r = torch.mm(t, t)
print(f'Matmul on TPU OK, shape: {r.shape}')
"
```

### Create a Virtual Environment (recommended)

```bash
# Create and activate a venv
python3 -m venv ~/tpu-env
source ~/tpu-env/bin/activate

# Install JAX for TPU
pip install -U "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

# Or install PyTorch/XLA for TPU
pip install torch torch_xla[tpu] -f https://storage.googleapis.com/libtpu-releases/index.html
```

---

## 5. Framework Selection

### Comparison of TPU Inference Frameworks

| Feature | vLLM (TPU) | JetStream + MaxText | JetStream + PyTorch/XLA |
|---------|-----------|-------------------|------------------------|
| **Backend** | PyTorch/XLA | JAX | PyTorch/XLA |
| **API** | OpenAI-compatible | gRPC + HTTP | gRPC + HTTP |
| **Quantization** | BF16, INT8 (planned) | BF16, INT8 (AQT) | BF16, INT8 |
| **Continuous batching** | Yes | Yes | Yes |
| **PagedAttention** | Yes (TPU-adapted) | No (uses Splash Attention) | Yes |
| **Ease of use** | High (familiar API) | Medium (Google-specific) | Medium |
| **Maturity on TPU** | Growing (experimental) | Production-ready | Growing |
| **Best for** | Teams already using vLLM | Maximum TPU performance | PyTorch models on TPU |

### Recommendation

- **If you want the fastest path and are familiar with vLLM/SGLang**: Use **vLLM with TPU backend**. The API is OpenAI-compatible (same as SGLang), so your existing client code works unchanged.
- **If you want maximum TPU-native performance**: Use **JetStream + MaxText**. This is Google's optimized stack and generally delivers the best throughput on TPU.
- **For production workloads**: Consider **JetStream** — it's what Google uses internally and has the most TPU-specific optimizations.

This guide covers both vLLM (Section 6) and JetStream (Section 7).

---

## 6. Deploying with vLLM on TPU

### 6.1 Install vLLM with TPU Support

```bash
# Ensure you're on a TPU VM with PyTorch/XLA
source ~/tpu-env/bin/activate

# Install vLLM with TPU support
pip install vllm

# Verify
python3 -c "import vllm; print(vllm.__version__)"
```

### 6.2 Download Model

```bash
# Same as GPU — use huggingface_hub to download
mkdir -p ~/models

pip install huggingface_hub

# Example: Download Llama-3.1-70B-Instruct
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'meta-llama/Llama-3.1-70B-Instruct',
    local_dir='/home/$USER/models/llama-3.1-70b-instruct'
)
print('Download complete')
"

# Or from GCS (faster if model is already in your bucket)
gsutil -m cp -r gs://your-bucket/models/llama-3.1-70b-instruct ~/models/
```

### 6.3 Launch vLLM Server on TPU

```bash
# For a single-host v6e-8 (8 chips) with Llama-3.1-70B
vllm serve ~/models/llama-3.1-70b-instruct \
    --device tpu \
    --tensor-parallel-size 8 \
    --max-model-len 8192 \
    --dtype bfloat16 \
    --port 8000 \
    --host 0.0.0.0

# With more tuning options
vllm serve ~/models/llama-3.1-70b-instruct \
    --device tpu \
    --tensor-parallel-size 8 \
    --max-model-len 16384 \
    --dtype bfloat16 \
    --max-num-seqs 64 \
    --block-size 16 \
    --swap-space 16 \
    --port 8000 \
    --host 0.0.0.0 \
    --trust-remote-code
```

**Parameter mapping from SGLang (GPU) to vLLM (TPU)**:

| SGLang (GPU) | vLLM (TPU) | Notes |
|-------------|-----------|-------|
| `--tp-size 8` | `--tensor-parallel-size 8` | Same concept, different flag name |
| `--dp-size 2` | Not yet supported on TPU | Data parallelism planned for future vLLM-TPU |
| `--mem-fraction-static 0.88` | `--gpu-memory-utilization 0.88` | Same concept (confusingly still called "gpu" in vLLM) |
| `--context-length 16384` | `--max-model-len 16384` | Maximum sequence length |
| `--max-running-requests 64` | `--max-num-seqs 64` | Max concurrent sequences |
| `--attention-backend triton` | Automatic (XLA) | vLLM on TPU uses XLA-compiled attention |
| `--chunked-prefill-size 8192` | `--enable-chunked-prefill` | Chunked prefill support |
| N/A | `--device tpu` | **Required**: tells vLLM to use TPU instead of GPU |
| N/A | `--dtype bfloat16` | TPU v6e works best with BF16 |

### 6.4 Startup Behavior

```
Expected startup timeline on v6e-8 with Llama-3.1-70B:

  T+0:00     Server args parsed, initializing TPU devices
  T+0:10     PyTorch/XLA connects to 8 TPU chips
  T+0:30     Loading model weights (BF16 safetensors)
  T+2:00     Sharding weights across 8 chips (TP=8)
  T+3:00     XLA compilation begins (first trace)
  T+8:00     XLA compilation complete, compiled graphs cached
  T+8:30     Warmup request processed
  T+9:00     Server ready: "Application startup complete"

  Total: ~8-10 minutes for first launch
  Subsequent launches: ~3-4 minutes (XLA cache hit)
```

> **Important**: XLA compilation on first launch is equivalent to DeepGEMM JIT compilation on GPU. The compiled graphs are cached in `/tmp/xla_compilation_cache` (or a configurable path). Subsequent launches reuse the cache and are much faster.

### 6.5 Verify Deployment

```bash
# Health check
curl -s http://localhost:8000/health
# Should return "OK" or HTTP 200

# List models
curl -s http://localhost:8000/v1/models | python3 -m json.tool

# Test inference (same OpenAI-compatible API as SGLang!)
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3.1-70b-instruct",
    "messages": [{"role": "user", "content": "Hello! What is 2+2?"}],
    "max_tokens": 256
  }' | python3 -m json.tool
```

### 6.6 Multi-Host Deployment (v6e-16+)

For v6e-16 (2 VMs with 8 chips each), you must run vLLM on all VMs simultaneously:

```bash
# Run on ALL workers at once
gcloud compute tpus tpu-vm ssh my-tpu-v6e-16 --zone=us-east5-b \
    --worker=all --command="
cd ~ && source tpu-env/bin/activate && \
vllm serve ~/models/llama-3.1-70b-instruct \
    --device tpu \
    --tensor-parallel-size 16 \
    --max-model-len 16384 \
    --dtype bfloat16 \
    --port 8000 \
    --host 0.0.0.0
"

# The API endpoint is on worker 0
# Connect to worker 0's IP:8000
```

---

## 7. Deploying with JetStream + MaxText

JetStream is Google's high-performance inference engine designed specifically for TPUs. It generally provides the best throughput and latency on TPU hardware.

### 7.1 Install JetStream and MaxText

```bash
# Clone the repositories
cd ~
git clone https://github.com/google/JetStream.git
git clone https://github.com/google/maxtext.git

# Install JetStream
cd ~/JetStream
pip install -e .

# Install MaxText dependencies
cd ~/maxtext
pip install -r requirements.txt

# Verify
python3 -c "import jetstream; print('JetStream OK')"
```

### 7.2 Convert Model Weights to MaxText Format

JetStream/MaxText requires weights in a specific format (MaxText checkpoint). You need to convert from HuggingFace format.

```bash
# Download the HuggingFace model first (if not already done)
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'meta-llama/Llama-3.1-70B-Instruct',
    local_dir='/home/$USER/models/llama-3.1-70b-instruct'
)
"

# Convert HuggingFace checkpoint to MaxText format
# This creates a scanned checkpoint on GCS or local disk
cd ~/maxtext

python3 MaxText/llama_or_mistral_ckpt.py \
    --base-model-path ~/models/llama-3.1-70b-instruct \
    --model-size llama3.1-70b \
    --maxtext-model-path ~/models/llama-3.1-70b-maxtext

# For INT8 quantized serving (recommended for TPU v6e to save memory):
python3 MaxText/llama_or_mistral_ckpt.py \
    --base-model-path ~/models/llama-3.1-70b-instruct \
    --model-size llama3.1-70b \
    --maxtext-model-path ~/models/llama-3.1-70b-maxtext-int8 \
    --quantize int8
```

### 7.3 Launch JetStream Server

```bash
cd ~/JetStream

# Launch with MaxText engine on v6e-8
python3 -m jetstream.entrypoints.http.api_server \
    --port 9000 \
    --config "MaxtextInterleavedServer.config" \
    --model_name llama-3.1-70b \
    --checkpoint_path ~/models/llama-3.1-70b-maxtext \
    --tokenizer_path ~/models/llama-3.1-70b-instruct/tokenizer.model \
    --quantization "" \
    --max_prefill_predict_length 8192 \
    --max_target_length 16384 \
    --per_device_batch_size 4 \
    --ici_fsdp_parallelism 1 \
    --ici_tensor_parallelism 8

# With INT8 quantization:
python3 -m jetstream.entrypoints.http.api_server \
    --port 9000 \
    --config "MaxtextInterleavedServer.config" \
    --model_name llama-3.1-70b \
    --checkpoint_path ~/models/llama-3.1-70b-maxtext-int8 \
    --tokenizer_path ~/models/llama-3.1-70b-instruct/tokenizer.model \
    --quantization "int8" \
    --max_prefill_predict_length 8192 \
    --max_target_length 16384 \
    --per_device_batch_size 8 \
    --ici_fsdp_parallelism 1 \
    --ici_tensor_parallelism 8
```

**JetStream parallelism parameters explained**:

| Parameter | Meaning |
|-----------|---------|
| `--ici_tensor_parallelism 8` | Shard model weights across 8 chips (like `--tp-size 8` on GPU) |
| `--ici_fsdp_parallelism 1` | Fully Sharded Data Parallelism factor (1 = disabled) |
| `--per_device_batch_size 4` | Max batch size per TPU chip |
| `--max_prefill_predict_length 8192` | Max input prompt length |
| `--max_target_length 16384` | Max total sequence length (input + output) |

For multi-host (v6e-16+), additional parameters:

| Parameter | Meaning |
|-----------|---------|
| `--ici_tensor_parallelism 8` | TP within a single host (over ICI) |
| `--dcn_tensor_parallelism 2` | TP across hosts (over DCN/network) |

### 7.4 Test JetStream Server

```bash
# JetStream provides a gRPC interface by default
# For HTTP, use the HTTP API server:

# Health check
curl -s http://localhost:9000/health

# Inference request
curl -s http://localhost:9000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is the capital of France?",
    "max_tokens": 256
  }'
```

### 7.5 JetStream Benchmark Tool

```bash
# JetStream includes a built-in benchmarking tool
cd ~/JetStream

python3 -m jetstream.tools.requester \
    --server localhost:9000 \
    --tokenizer ~/models/llama-3.1-70b-instruct/tokenizer.model \
    --num-prompts 100 \
    --max-input-length 4096 \
    --max-output-length 1024 \
    --request-rate 10
```

---

## 8. Benchmarking on TPU

### 8.1 Using vLLM's Benchmark Tool (for vLLM-TPU deployments)

Since vLLM on TPU exposes the same OpenAI-compatible API, you can use similar benchmarking tools:

```bash
# Install the benchmark tool
pip install vllm

# Run benchmark (similar to sglang.bench_serving)
python3 -m vllm.entrypoints.openai.api_server &  # start server first

python3 -m vllm.benchmarks.benchmark_serving \
    --backend openai \
    --base-url http://localhost:8000 \
    --model llama-3.1-70b-instruct \
    --dataset-name random \
    --random-input-len 4096 \
    --random-output-len 1024 \
    --num-prompts 32 \
    --request-rate 1000
```

### 8.2 Key Metrics to Collect

Same metrics as GPU benchmarks — the numbers just come from a different backend:

| Metric | Description | How it differs on TPU |
|--------|-------------|----------------------|
| TTFT | Time to first token | Includes XLA compilation time on first request |
| ITL | Inter-token latency | Generally competitive with GPU for batch decode |
| TPOT | Time per output token | Depends on HBM bandwidth per chip |
| Throughput | Tokens/second | TPU often wins on throughput/$ |

### 8.3 TPU-Specific Monitoring

```bash
# Monitor TPU utilization (no nvidia-smi equivalent, use these instead):

# 1. JAX profiling (trace TPU operations)
# Set environment variable before launching server:
export TPU_PROFILE_DURATION_MS=10000
export TPU_PROFILE_LOG_DIR=/tmp/tpu_profile

# 2. Use Google Cloud Monitoring
# TPU metrics are automatically sent to Cloud Monitoring:
#   - tpu/cpu/utilization
#   - tpu/memory/usage
#   - tpu/accelerator/duty_cycle
# View in GCP Console → Monitoring → Metrics Explorer

# 3. Programmatic check via JAX
python3 -c "
import jax
for d in jax.devices():
    stats = d.memory_stats()
    if stats:
        used = stats.get('bytes_in_use', 0) / 1e9
        limit = stats.get('bytes_limit', 0) / 1e9
        print(f'{d.id}: {used:.1f}/{limit:.1f} GB ({used/limit*100:.1f}%)')
    else:
        print(f'{d.id}: stats not available')
"

# 4. TensorBoard profiling (most detailed)
pip install tensorboard-plugin-profile

# Add to server launch environment:
export XLA_FLAGS="--xla_tpu_profiler_output_dir=/tmp/tpu_tb_profile"

# Then view:
tensorboard --logdir /tmp/tpu_tb_profile --port 6006
```

### 8.4 Sample Benchmark Script for TPU

```bash
#!/bin/bash
# benchmark_tpu.sh — Run inference benchmarks on TPU v6e
set -euo pipefail

BASE_URL="http://localhost:8000"
MODEL="llama-3.1-70b-instruct"
OUTDIR="./results_tpu_v6e"

mkdir -p "$OUTDIR"

log() { echo -e "\n\033[1;32m[$(date '+%H:%M:%S')] $1\033[0m"; }

# Pre-flight
curl -s "$BASE_URL/health" > /dev/null 2>&1 || { echo "Server not ready"; exit 1; }

SCENARIOS=(
    "4k_prefill|--random-input-len 4096 --random-output-len 1 --num-prompts 20"
    "4k_decode_bs32|--random-input-len 4096 --random-output-len 1024 --num-prompts 32"
    "16k_prefill|--random-input-len 14000 --random-output-len 1 --num-prompts 10"
    "16k_decode_bs8|--random-input-len 14000 --random-output-len 1024 --num-prompts 8"
    "16k_decode_bs32|--random-input-len 14000 --random-output-len 1024 --num-prompts 32"
)

for entry in "${SCENARIOS[@]}"; do
    IFS='|' read -r name args <<< "$entry"
    log "Running: $name"

    python3 -m vllm.benchmarks.benchmark_serving \
        --backend openai \
        --base-url "$BASE_URL" \
        --model "$MODEL" \
        --dataset-name random \
        $args \
        --request-rate 1000 \
        --output-file "$OUTDIR/${name}.json" 2>&1 | \
        grep -E "(Input token|Output token|TTFT|TPOT|ITL|Peak)"
done

log "Results saved to $OUTDIR/"
```

---

## 9. TPU Commands Explained

### Discovering and Managing TPU Resources

#### `gcloud compute tpus tpu-vm list`
```bash
gcloud compute tpus tpu-vm list --zone=us-east5-b
```
- Lists all your TPU VMs in a zone.
- **GPU equivalent**: `gcloud compute instances list` (for GPU VMs).
- Shows: name, zone, accelerator type, state (READY, CREATING, etc.).

#### `gcloud compute tpus tpu-vm describe`
```bash
gcloud compute tpus tpu-vm describe my-tpu-v6e --zone=us-east5-b
```
- Shows detailed info about a specific TPU VM: IP addresses, runtime version, health status.
- The `networkEndpoints` field contains the internal and external IPs for SSH.

#### `gcloud compute tpus tpu-vm delete`
```bash
gcloud compute tpus tpu-vm delete my-tpu-v6e --zone=us-east5-b
```
- **Destroys the TPU VM and all local data**. Always save models/results to GCS first.
- This is how you stop billing — there's no "stop" for on-demand TPUs (you delete them).

### TPU Device Inspection (from inside the VM)

#### `ls /dev/accel*`
```bash
ls /dev/accel*
```
- **TPU equivalent of `ls /dev/nvidia*`**.
- Lists TPU chip device files. Each `/dev/accelN` corresponds to one TPU chip.
- If these files don't exist, the TPU runtime is not properly configured.

#### `jax.devices()`
```python
import jax
print(jax.devices())
# [TpuDevice(id=0, process_index=0, coords=(0,0,0), core_on_chip=0),
#  TpuDevice(id=1, process_index=0, coords=(0,0,0), core_on_chip=1),
#  ...]
```
- **TPU equivalent of `torch.cuda.device_count()` and `nvidia-smi -L`**.
- Shows all visible TPU devices with their coordinates in the mesh topology.
- `coords=(x,y,z)` shows the chip's physical position in the TPU pod.
- `core_on_chip` — each chip has multiple TensorCores.

#### `jax.device_count()` vs `jax.local_device_count()`
```python
import jax
print(f"Total devices: {jax.device_count()}")       # All chips across all hosts
print(f"Local devices: {jax.local_device_count()}")  # Chips on this host only
```
- On a single-host v6e-8: both return 8.
- On a multi-host v6e-16 (2 hosts): `device_count()` = 16, `local_device_count()` = 8.

#### TPU Memory Check
```python
import jax

for device in jax.local_devices():
    stats = device.memory_stats()
    if stats:
        used_gb = stats['bytes_in_use'] / 1e9
        total_gb = stats['bytes_limit'] / 1e9
        print(f"Chip {device.id}: {used_gb:.1f} / {total_gb:.1f} GB "
              f"({used_gb/total_gb*100:.1f}% used)")
```
- **TPU equivalent of `nvidia-smi --query-gpu=memory.used,memory.total`**.
- Shows HBM usage per chip. On v6e, `bytes_limit` should be ~32 GB per chip.

### Environment Variables

| Variable | Purpose | Example |
|----------|---------|---------|
| `TPU_CHIPS_PER_HOST_BOUNDS` | Limit visible chips | `2,2,1` (4 chips in 2x2 grid) |
| `TPU_VISIBLE_CHIPS` | Select specific chips | `0,1,2,3` |
| `XLA_FLAGS` | Pass flags to XLA compiler | `--xla_tpu_enable_data_parallel_all_reduce_opt=true` |
| `LIBTPU_INIT_ARGS` | TPU runtime configuration | `--xla_tpu_megacore_fusion_allow_ags=false` |
| `TPU_PROFILE_DURATION_MS` | Enable profiling for N ms | `10000` |
| `JAX_PLATFORMS` | Force JAX platform | `tpu` (default on TPU VMs) |
| `XLA_PYTHON_CLIENT_MEM_FRACTION` | Fraction of HBM JAX can use | `0.9` (default: ~75%) |

### XLA Compilation Cache

```bash
# XLA caches compiled programs to avoid recompilation on restart
# Default location: /tmp/xla_compilation_cache/

# Set a persistent cache directory (survives VM restart if using persistent disk):
export XLA_FLAGS="--xla_tpu_xla_cache_dir=/mnt/models/xla_cache"

# Clear compilation cache (forces recompilation):
rm -rf /tmp/xla_compilation_cache/

# Check cache size:
du -sh /tmp/xla_compilation_cache/
```

---

## 10. Troubleshooting

### 10.1 TPU Devices Not Found

**Symptom**:
```python
RuntimeError: No TPU devices found.
```
or `jax.devices()` returns CPU devices only.

**Troubleshooting**:
```bash
# Step 1: Check TPU device files
ls /dev/accel*
# If missing, the TPU runtime is not loaded

# Step 2: Check TPU runtime version
cat /etc/tpu_runtime_version

# Step 3: Check if libtpu is installed
pip show libtpu 2>/dev/null || pip show libtpu-nightly 2>/dev/null
# If not found:
pip install libtpu -f https://storage.googleapis.com/libtpu-releases/index.html

# Step 4: Check if another process is holding the TPU
# Unlike GPUs, TPU chips can only be used by ONE process at a time
sudo lsof /dev/accel* 2>/dev/null
# Kill conflicting processes if any

# Step 5: Check TPU VM health status
gcloud compute tpus tpu-vm describe my-tpu-v6e --zone=us-east5-b \
    --format="value(healthDescription)"
# Should say "HEALTHY"
```

### 10.2 XLA Compilation Errors

**Symptom**:
```
XLA compilation failed: ...
```
or the server hangs indefinitely during "compiling" phase.

**Troubleshooting**:
```bash
# Step 1: Check if it's just slow (normal on first run)
# XLA compilation for a 70B model can take 5-15 minutes. Be patient.

# Step 2: Enable verbose XLA logging
export TF_CPP_MIN_LOG_LEVEL=0
export XLA_FLAGS="--xla_dump_to=/tmp/xla_dump"

# Step 3: Check for OOM during compilation
# XLA compilation itself uses HBM. Very large models may fail here.
# Solution: Use more chips (larger TPU slice)

# Step 4: Clear cache and retry
rm -rf /tmp/xla_compilation_cache/

# Step 5: Check for incompatible model operations
# Some operations (e.g., certain custom CUDA kernels) have no XLA equivalent
# Look for errors mentioning "not implemented" or "fallback to CPU"
```

### 10.3 Out of Memory on TPU

**Symptom**:
```
jax.errors.OutOfMemoryError: Out of memory on TPU device 0.
Allocating 8.5 GiB, with 30.2 GiB already allocated on a 32.0 GiB device.
```

**Solutions** (similar concepts to GPU OOM, different flags):
```bash
# Solution 1: Use more chips
# Move from v6e-4 to v6e-8, or v6e-8 to v6e-16

# Solution 2: Allow JAX to use more of the HBM
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
# Default is ~0.75, leaving 25% unused. 0.95 uses 95%.

# Solution 3: Use INT8 quantization (halves model memory)
# vLLM:
--quantization int8
# JetStream:
--quantization "int8"

# Solution 4: Reduce context length
--max-model-len 4096  # instead of 16384

# Solution 5: Reduce batch size
--max-num-seqs 16     # instead of 64

# Solution 6: Enable offloading (model weights stay on host, loaded on demand)
# This is slower but allows larger models on fewer chips
export JAX_PLATFORMS="tpu"
# Some frameworks support host memory offloading — check documentation
```

### 10.4 Multi-Host Communication Failures

**Symptom**: Server hangs or crashes on v6e-16+ (multi-host) configurations.

**Troubleshooting**:
```bash
# Step 1: Verify all workers are running
gcloud compute tpus tpu-vm ssh my-tpu-v6e-16 --zone=us-east5-b \
    --worker=all --command="hostname && ls /dev/accel* | wc -l"
# Each worker should report 8 devices

# Step 2: Check inter-host connectivity
gcloud compute tpus tpu-vm ssh my-tpu-v6e-16 --zone=us-east5-b \
    --worker=0 --command="ping -c 3 WORKER_1_INTERNAL_IP"

# Step 3: Ensure the same command runs on ALL workers simultaneously
# Multi-host TPU requires all processes to start together.
# Use --worker=all for gcloud SSH commands.

# Step 4: Check JAX multi-host initialization
gcloud compute tpus tpu-vm ssh my-tpu-v6e-16 --zone=us-east5-b \
    --worker=all --command="python3 -c '
import jax
print(f\"Host {jax.process_index()}: {jax.local_device_count()} local, {jax.device_count()} total\")
'"
# Each worker should see local=8, total=16

# Step 5: Environment variables for multi-host
# These are usually set automatically by the TPU VM runtime, but verify:
echo $TPU_WORKER_ID           # Worker index (0, 1, ...)
echo $TPU_WORKER_HOSTNAMES    # Comma-separated list of all worker hostnames
```

### 10.5 Slow Performance / Low Throughput

**Troubleshooting**:
```bash
# Step 1: Check if XLA compilation cache is being used
# First request is always slow (compilation). Subsequent requests should be fast.
# If EVERY request is slow, the cache isn't working.
ls -la /tmp/xla_compilation_cache/

# Step 2: Check for unnecessary recompilation
# XLA recompiles when input shapes change. Use fixed/padded shapes:
export XLA_FLAGS="--xla_tpu_enable_all_experimental_optimizations=true"

# Step 3: Verify you're using BF16, not FP32
# FP32 on TPU is ~2x slower than BF16 because MXUs are optimized for BF16/INT8
--dtype bfloat16

# Step 4: Profile with TensorBoard
pip install tensorboard-plugin-profile
export XLA_FLAGS="--xla_tpu_profiler_output_dir=/tmp/tpu_profile"
# View: tensorboard --logdir /tmp/tpu_profile --port 6006

# Step 5: Check for host-side bottlenecks
top  # Check CPU utilization — tokenization/scheduling happens on CPU
```

### 10.6 Model Not Supported on TPU

**Symptom**:
```
ValueError: Model architecture 'MiMoForCausalLM' is not supported on TPU backend.
```

**What it means**: Not all model architectures are supported on TPU. Models with custom CUDA kernels or operations that don't have XLA equivalents may not work.

**Solutions**:
1. **Check framework support matrix**: vLLM TPU and JetStream each have a list of supported architectures (Llama, Gemma, Mixtral, etc.).
2. **Use a supported model variant**: Many models have TPU-optimized variants or can be converted.
3. **Fall back to PyTorch/XLA**: Some models work via PyTorch/XLA even if not explicitly supported by the serving framework.

**Models with good TPU v6e support** (as of 2025):
- Llama 2/3/3.1 family
- Gemma / Gemma 2
- Mixtral / Mistral
- Qwen2
- GPT-J / GPT-NeoX
- Phi-3

### 10.7 Common Error Messages Quick Reference

| Error Message | Likely Cause | Quick Fix |
|--------------|-------------|-----------|
| `No TPU devices found` | libtpu not installed or another process holds TPUs | `pip install libtpu`, kill other TPU processes |
| `OutOfMemoryError on TPU` | Model too large for chips | Add more chips, use INT8, reduce context |
| `XLA compilation failed` | Unsupported op or shape mismatch | Check model compatibility, clear XLA cache |
| `DEADLINE_EXCEEDED` | Multi-host communication timeout | Check network, ensure all workers are running |
| `Resource exhausted` on GCP | No available TPU capacity | Use queued resources or try different zone |
| `INTERNAL: Failed to compile` | XLA compiler bug | Update JAX/libtpu, file a bug |
| `Only one process can use TPU` | Device lock conflict | `sudo lsof /dev/accel*`, kill other processes |
| `Shapes must be equal` | Dynamic shape recompilation | Use fixed input padding, set `max_prefill_predict_length` |

---

## 11. Cost and Performance Comparison

### TPU v6e vs GPU Pricing (GCP, us-east5, on-demand, as of 2025)

| Accelerator | Config | Total HBM | Price/hr (on-demand) | Price/hr (preemptible/spot) |
|-------------|--------|-----------|---------------------|---------------------------|
| TPU v6e-1 | 1 chip | 32 GB | ~$2.97 | ~$0.89 |
| TPU v6e-4 | 4 chips | 128 GB | ~$11.88 | ~$3.56 |
| TPU v6e-8 | 8 chips | 256 GB | ~$23.76 | ~$7.13 |
| TPU v6e-16 | 16 chips | 512 GB | ~$47.52 | ~$14.26 |
| TPU v6e-32 | 32 chips | 1 TB | ~$95.04 | ~$28.51 |
| A100 80GB x8 | a2-ultragpu-8g | 640 GB | ~$40.97 | ~$12.29 |
| H100 80GB x8 | a3-highgpu-8g | 640 GB | ~$98.54 | ~$29.56 |
| H200 141GB x8 | a3-ultragpu-8g | 1,128 GB | ~$117.96 | N/A |

> **Note**: Pricing changes frequently. Check [cloud.google.com/tpu/pricing](https://cloud.google.com/tpu/pricing) and [cloud.google.com/compute/gpus-pricing](https://cloud.google.com/compute/gpus-pricing) for current rates.

### Performance Characteristics

| Workload | TPU v6e Strength | GPU (H200) Strength |
|----------|-----------------|---------------------|
| **Prefill (compute-bound)** | Good BF16 throughput | Superior FP8 throughput |
| **Decode (bandwidth-bound)** | Competitive at scale | Higher per-chip bandwidth |
| **Large batch throughput** | Scales efficiently with chip count | Higher per-GPU throughput |
| **Cost per token** | Generally lower on TPU | Lower latency per request |
| **Long context (>32K)** | Efficient with Splash Attention | Efficient with FlashAttention |

### When to Choose TPU v6e

| Choose TPU v6e when... | Choose GPU when... |
|------------------------|-------------------|
| Cost efficiency is the top priority | Lowest possible latency per request |
| You're already on GCP | You need CUDA-specific libraries |
| You're serving supported models (Llama, Gemma, etc.) | You need MoE models with FP8 (like MiMo-V2-Flash) |
| You want elastic scaling (easy to resize) | You need SGLang-specific features |
| You need very large aggregate memory (v6e-256 = 8 TB) | You need a mature ecosystem with many frameworks |
| Your workload is high-throughput batch inference | Your workload is latency-sensitive real-time chat |

---

## Quick Reference Card

### Provisioning

```bash
# Create TPU VM
gcloud compute tpus tpu-vm create my-tpu \
    --zone=us-east5-b \
    --accelerator-type=v6e-8 \
    --version=v2-alpha-tpuv6e

# SSH
gcloud compute tpus tpu-vm ssh my-tpu --zone=us-east5-b

# Delete (stops billing)
gcloud compute tpus tpu-vm delete my-tpu --zone=us-east5-b
```

### Environment Verification

```bash
ls /dev/accel*                                           # TPU device files
python3 -c "import jax; print(jax.device_count())"       # Chip count
python3 -c "import jax; print(jax.devices())"            # Device details
```

### vLLM Launch

```bash
vllm serve ~/models/llama-3.1-70b-instruct \
    --device tpu \
    --tensor-parallel-size 8 \
    --max-model-len 16384 \
    --dtype bfloat16 \
    --port 8000
```

### JetStream Launch

```bash
python3 -m jetstream.entrypoints.http.api_server \
    --port 9000 \
    --model_name llama-3.1-70b \
    --checkpoint_path ~/models/llama-3.1-70b-maxtext \
    --ici_tensor_parallelism 8
```

### Smoke Test

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3.1-70b-instruct",
    "messages": [{"role": "user", "content": "What is 2+2?"}],
    "max_tokens": 16
  }' | python3 -m json.tool
```

### Diagnostic Cheat Sheet

```bash
# 1. TPU device check
ls /dev/accel*

# 2. TPU health
gcloud compute tpus tpu-vm describe my-tpu --zone=us-east5-b --format="value(healthDescription)"

# 3. JAX sees TPUs?
python3 -c "import jax; print(f'{jax.device_count()} devices: {jax.devices()}')"

# 4. HBM memory usage
python3 -c "
import jax
for d in jax.local_devices():
    s = d.memory_stats()
    if s: print(f'Chip {d.id}: {s[\"bytes_in_use\"]/1e9:.1f}/{s[\"bytes_limit\"]/1e9:.1f} GB')
"

# 5. Processes using TPU
sudo lsof /dev/accel* 2>/dev/null

# 6. XLA compilation cache
du -sh /tmp/xla_compilation_cache/ 2>/dev/null

# 7. System resources
free -h && df -h /home

# 8. Server process running?
ps aux | grep -E "vllm|jetstream|launch_server" | grep -v grep

# 9. Server listening?
ss -tlnp | grep -E "8000|9000"
```
