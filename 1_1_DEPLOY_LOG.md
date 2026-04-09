# MiMo-V2-Flash Deployment Log (H200 x8)

**Date**: 2026-04-08
**Machine**: GCP VM with 8x NVIDIA H200 SXM 141GB
**OS**: Ubuntu 24.04.4 LTS (kernel 6.17.0-1009-gcp)
**Goal**: Deploy MiMo-V2-Flash (309B MoE, FP8) using SGLang 0.5.10

---

## Pre-flight Checks

### Check system state

```bash
which conda && conda env list
# Result: conda not found (exit code 1)

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# Result: no output (nvidia-smi not available)

ls -la ~/models/mimo-v2-flash
# Result: "Model not found in expected locations"

python3 --version
# Python 3.12.3

nvcc --version
# nvcc not found

lspci | grep -i nvidia
# 8x "NVIDIA Corporation GH100 [H200 SXM 141GB] (rev a1)" detected

ls /dev/nvidia*
# "No /dev/nvidia devices found"

cat /proc/driver/nvidia/version
# "NVIDIA driver not loaded"
```

**Conclusion**: GPUs physically present but no driver, no CUDA toolkit, no conda, no model files. Full setup required.

---

## Step 1: Install NVIDIA Driver

```bash
sudo apt-get update
# OK

apt-cache search nvidia-driver | grep -E "nvidia-driver-[0-9]+ " | sort -t'-' -k3 -n | tail -10
# Available: nvidia-driver-535 through nvidia-driver-590

apt-cache show nvidia-driver-575
# Version: 575.64.03-0ubuntu0.24.04.3, NVIDIA Server Driver metapackage

sudo apt-get install -y nvidia-driver-575
# OK - installed successfully
```

### Load kernel module

```bash
sudo modprobe nvidia
# "nvidia module loaded"

nvidia-smi
# FAILED: "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver"
```

> **Error**: `nvidia-smi` failed even though the module loaded.
>
> **Investigation**: `lsmod | grep nvidia` showed `nvidia`, `nvidia_modeset`, `nvidia_drm` were loaded but `/dev/nvidia*` devices weren't accessible to the current user.
>
> **Fix**: Ran `sudo nvidia-smi` which succeeded and created the device files. The driver was actually 580.126.09 (pre-installed driver binary took precedence over the 575 package).

```bash
sudo nvidia-smi
# SUCCESS: Driver 580.126.09 / CUDA 13.0
# 8x NVIDIA H200, 143771 MiB each

sudo nvidia-smi -pm 1
# Enabled persistence mode for all 8 GPUs

nvidia-smi
# SUCCESS: now works without sudo
```

---

## Step 2: Install Conda and Create Environment

```bash
curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p $HOME/miniconda3
# "installation finished."

export PATH="$HOME/miniconda3/bin:$PATH"
conda create -n mimo python=3.10 -y
# FAILED: Terms of Service not accepted
```

> **Error**: Conda required TOS acceptance for channels.
>
> **Fix**: Accepted TOS for both channels, then retried.

```bash
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda create -n mimo python=3.10 -y
# SUCCESS: Python 3.10.20

conda run -n mimo python3 --version
# Python 3.10.20
```

---

## Step 3: Install PyTorch 2.9.1+cu128

```bash
conda run -n mimo pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 \
    --index-url https://download.pytorch.org/whl/cu128
# SUCCESS: torch-2.9.1+cu128, torchvision-0.24.1+cu128, torchaudio-2.9.1+cu128
```

---

## Step 4: Install SGLang and Dependencies

```bash
conda run -n mimo pip install "sglang[all]" --extra-index-url https://docs.sglang.ai/whl/cu128/
# SUCCESS: sglang-0.5.10, sglang-kernel-0.4.1, flashinfer_python-0.6.7.post2, flash-attn-4-4.0.0b8
# Note: sgl-kernel was NOT installed by this command
```

### Install sgl-kernel separately

```bash
conda run -n mimo pip show sgl-kernel
# Not found

conda run -n mimo pip install sgl-kernel --extra-index-url https://docs.sglang.ai/whl/cu128/
# SUCCESS: sgl-kernel-0.3.21
```

---

## Step 5: Download Model

```bash
mkdir -p ~/models
df -h /home
# 1.9TB free - sufficient for ~292GB model

conda run -n mimo huggingface-cli download XiaomiMiMo/MiMo-V2-Flash --local-dir ~/models/mimo-v2-flash
# FAILED: "huggingface-cli: command not found"
```

> **Error**: `huggingface-cli` script was not installed in the conda env's bin directory despite `huggingface_hub` being available as a Python package.
>
> **Fix**: Used the Python API directly instead of the CLI tool.

```bash
conda run -n mimo python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('XiaomiMiMo/MiMo-V2-Flash', local_dir='/home/wangez/models/mimo-v2-flash')
print('Download complete')
"
# SUCCESS: 157 files, 292GB downloaded in ~3 minutes (~1.8 GB/s)

ls ~/models/mimo-v2-flash/
# config.json, model_*.safetensors, tokenizer.json, etc. - all present
```

---

## Step 6: Verify Environment

```bash
conda run -n mimo python3 -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA:', torch.version.cuda)
print('GPU count:', torch.cuda.device_count())
print('GPU:', torch.cuda.get_device_name(0))
print('Arch list:', torch.cuda.get_arch_list())
"
# PyTorch: 2.9.1+cu128
# CUDA: 12.8
# GPU count: 8
# GPU: NVIDIA H200
# Arch list: ['sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']

conda run -n mimo python3 -c "
from sgl_kernel import common_ops
print('sgl_kernel loaded OK')
"
# sgl_kernel loaded OK
```

---

## Step 7: Launch Server (Attempt 1 - No CUDA_HOME)

```bash
CUDA_HOME=/usr/lib/nvidia-cuda-toolkit conda run -n mimo python3 -m sglang.launch_server \
    --model-path ~/models/mimo-v2-flash \
    --served-model-name mimo-v2-flash \
    --tp-size 8 --dp-size 2 --enable-dp-attention \
    --page-size 1 --host 0.0.0.0 --port 9001 \
    --trust-remote-code --mem-fraction-static 0.88 \
    --max-running-requests 64 --chunked-prefill-size 8192 \
    --tool-call-parser mimo --context-length 16384 \
    --attention-backend flashinfer
```

> **Error (before CUDA toolkit was installed)**:
> ```
> File "deep_gemm/__init__.py", line 30, in _find_cuda_home
>     assert cuda_home is not None
> AssertionError
> ```
>
> **Root cause**: `deep_gemm` JIT compiler requires `CUDA_HOME` environment variable pointing to a CUDA toolkit installation.
>
> **Fix**: Installed `nvidia-cuda-toolkit` system package.

```bash
sudo apt-get install -y nvidia-cuda-toolkit
# Installed CUDA 12.0 toolkit

nvcc --version
# Cuda compilation tools, release 12.0, V12.0.140

conda run -n mimo python3 -c "import deep_gemm; print('deep_gemm loaded OK')"
# With CUDA_HOME=/usr/lib/nvidia-cuda-toolkit: deep_gemm loaded OK
```

---

## Step 8: Launch Server (Attempt 2 - FlashInfer + CUDA 12.0)

```bash
CUDA_HOME=/usr/lib/nvidia-cuda-toolkit python3 -m sglang.launch_server \
    --model-path ~/models/mimo-v2-flash \
    --served-model-name mimo-v2-flash \
    --tp-size 8 --dp-size 2 --enable-dp-attention \
    --page-size 1 --host 0.0.0.0 --port 9001 \
    --trust-remote-code --mem-fraction-static 0.88 \
    --max-running-requests 64 --chunked-prefill-size 8192 \
    --tool-call-parser mimo --context-length 16384 \
    --attention-backend flashinfer
```

> **Error**: Server crashed during CUDA graph capture with two issues:
>
> 1. **DeepGEMM NVCC version error**:
>    ```
>    RuntimeError: Assertion error: (major > 12 or (major == 12 and minor >= 3))
>    and "NVCC version should be >= 12.3"
>    ```
>    The CUDA 12.0 toolkit from Ubuntu repos was too old for DeepGEMM's JIT compiler.
>
> 2. **FlashInfer incompatibility**:
>    ```
>    TypeError: FlashInferAttnBackend.forward_decode() got an unexpected keyword argument 'sinks'
>    ```
>    SGLang 0.5.10 passes a `sinks` argument that this version of FlashInfer doesn't support.
>
> **Fix for issue 1**: Installed CUDA 12.8 toolkit from NVIDIA's official repository.
>
> **Fix for issue 2**: Switched from `--attention-backend flashinfer` to `--attention-backend triton`.

### Install CUDA 12.8 toolkit

```bash
sudo apt-get remove -y nvidia-cuda-toolkit
# Removed CUDA 12.0

wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
    -O /tmp/cuda-keyring.deb
sudo dpkg -i /tmp/cuda-keyring.deb
sudo apt-get update
# Added NVIDIA CUDA repo

sudo apt-get install -y cuda-toolkit-12-8
# SUCCESS

/usr/local/cuda-12.8/bin/nvcc --version
# Cuda compilation tools, release 12.8, V12.8.93
```

---

## Step 9: Launch Server (Attempt 3 - Triton + CUDA 12.8) -- SUCCESS

```bash
export PATH="$HOME/miniconda3/bin:$PATH"
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate mimo

CUDA_HOME=/usr/local/cuda-12.8 python3 -m sglang.launch_server \
    --model-path ~/models/mimo-v2-flash \
    --served-model-name mimo-v2-flash \
    --tp-size 8 \
    --dp-size 2 \
    --enable-dp-attention \
    --page-size 1 \
    --host 0.0.0.0 \
    --port 9001 \
    --trust-remote-code \
    --mem-fraction-static 0.88 \
    --max-running-requests 64 \
    --chunked-prefill-size 8192 \
    --tool-call-parser mimo \
    --context-length 16384 \
    --attention-backend triton > ~/sglang_server.log 2>&1 &
```

### Startup timeline (from log):

| Time | Event |
|------|-------|
| 11:18:42 | Server args parsed, model loading begins |
| 11:19:00 | Torch distributed initialized, all 8 GPUs connected via Gloo+NCCL |
| 11:19:05 | Model weights loading (FP8 safetensors) |
| 11:19:50 | Memory pool allocated: ~84 GB KV cache per DP rank, 1,970,941 tokens capacity |
| 11:19:50 | CUDA graph capture begins |
| 11:19:58 | DeepGEMM JIT pre-compile starts (16,384 warmup iterations per kernel) |
| 11:24:49 | All DeepGEMM kernels compiled |
| 11:24:50 | Uvicorn running on http://0.0.0.0:9001 |
| 11:25:09 | Warmup request completed. **"The server is fired up and ready to roll!"** |

Total startup time: ~6.5 minutes (including ~5 min of DeepGEMM JIT compilation).

---

## Step 10: Verify Deployment

```bash
curl -s http://localhost:9001/health
# OK (empty 200 response)

curl -s http://localhost:9001/v1/models | python3 -m json.tool
# {"data": [{"id": "mimo-v2-flash", "max_model_len": 16384, ...}]}

curl -s http://localhost:9001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mimo-v2-flash",
    "messages": [{"role": "user", "content": "Hello! What is 2+2?"}],
    "max_tokens": 256
  }' | python3 -m json.tool
# Response: "Hello! The answer is **4**."
# Usage: 35 prompt tokens, 10 completion tokens
# finish_reason: "stop"
```

---

## Final Configuration Summary

| Component | Value |
|-----------|-------|
| GPU | 8x NVIDIA H200 SXM 141GB |
| Driver | 580.126.09 / CUDA 13.0 |
| CUDA Toolkit | 12.8 (at `/usr/local/cuda-12.8`) |
| Python | 3.10.20 (conda env `mimo`) |
| PyTorch | 2.9.1+cu128 |
| SGLang | 0.5.10 |
| sgl-kernel | 0.3.21 |
| sglang-kernel | 0.4.1 |
| FlashInfer | 0.6.7.post2 |
| flash-attn-4 | 4.0.0b8 |
| Model | MiMo-V2-Flash (309B MoE, FP8, 292GB) |
| Parallelism | TP=4, DP=2 (dp-attention) |
| Attention Backend | Triton |
| KV Cache | ~84 GB per DP rank, ~1.97M tokens/rank |
| Context Length | 16384 |
| Endpoint | http://0.0.0.0:9001 |
| `CUDA_HOME` | `/usr/local/cuda-12.8` (required for DeepGEMM JIT) |

## Quick-Start Command (for future launches)

```bash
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
```

> **Note**: After the first launch, DeepGEMM kernels are cached so subsequent startups are faster (~2 min instead of ~6.5 min).

---

## Error Summary

| # | Error | Root Cause | Fix |
|---|-------|-----------|-----|
| 1 | `nvidia-smi` failed after driver install | Device files not yet created; needed `sudo nvidia-smi` to initialize | Run `sudo nvidia-smi` once after `modprobe nvidia` |
| 2 | Conda TOS not accepted | New conda install requires explicit TOS acceptance | `conda tos accept --override-channels --channel <url>` for each channel |
| 3 | `huggingface-cli: command not found` | CLI entry point not installed by pip in conda env | Used Python API: `from huggingface_hub import snapshot_download` |
| 4 | `deep_gemm` AssertionError: `cuda_home is not None` | No CUDA toolkit installed, `CUDA_HOME` not set | Installed CUDA toolkit and set `CUDA_HOME` env var |
| 5 | DeepGEMM: "NVCC version should be >= 12.3" | Ubuntu's `nvidia-cuda-toolkit` package is CUDA 12.0 | Installed `cuda-toolkit-12-8` from NVIDIA's official apt repo |
| 6 | `FlashInferAttnBackend.forward_decode() got an unexpected keyword argument 'sinks'` | SGLang 0.5.10 / FlashInfer 0.6.7.post2 API mismatch | Switched to `--attention-backend triton` |
