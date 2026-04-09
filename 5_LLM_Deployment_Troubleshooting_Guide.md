# Comprehensive LLM Deployment & Inference Troubleshooting Guide

A beginner-friendly guide covering the most commonly encountered issues when deploying and running Large Language Models (LLMs) on GPU servers.

---

## Table of Contents

1. [GPU & Driver Issues](#1-gpu--driver-issues)
2. [CUDA Toolkit & Compatibility Issues](#2-cuda-toolkit--compatibility-issues)
3. [Out of Memory (OOM) Errors](#3-out-of-memory-oom-errors)
4. [Model Loading Failures](#4-model-loading-failures)
5. [Dependency & Environment Issues](#5-dependency--environment-issues)
6. [Multi-GPU / Parallelism Issues](#6-multi-gpu--parallelism-issues)
7. [Inference Server Startup Failures](#7-inference-server-startup-failures)
8. [Slow Inference / Poor Performance](#8-slow-inference--poor-performance)
9. [Numerical Errors & Bad Outputs](#9-numerical-errors--bad-outputs)
10. [Networking & API Issues](#10-networking--api-issues)
11. [Process & System-Level Issues](#11-process--system-level-issues)
12. [Common Error Messages Quick Reference](#12-common-error-messages-quick-reference)

---

## 1. GPU & Driver Issues

### 1.1 `nvidia-smi` Not Found

**Symptom**: Running `nvidia-smi` returns `command not found`.

**What it means**: The NVIDIA driver is not installed, or its binaries are not on your system `PATH`.

**Troubleshooting steps**:
```bash
# Step 1: Check if GPUs are physically present
lspci | grep -i nvidia
# If this shows NVIDIA devices, the hardware is there but software is missing

# Step 2: Check if driver is installed but not on PATH
find / -name "nvidia-smi" 2>/dev/null
# If found, add its directory to PATH

# Step 3: Install the driver
sudo apt-get update
apt-cache search nvidia-driver | grep -E "nvidia-driver-[0-9]+ " | sort -t'-' -k3 -n | tail -5
# Pick the latest stable version (or one recommended for your GPU)
sudo apt-get install -y nvidia-driver-575  # replace 575 with your chosen version
sudo reboot  # reboot is the most reliable way to activate the driver
```

**Prevention**: Always verify GPU access immediately after provisioning a new machine.

---

### 1.2 `nvidia-smi` Fails: "Can't Communicate with NVIDIA Driver"

**Symptom**:
```
NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.
Make sure that the latest NVIDIA driver is installed and running.
```

**What it means**: The driver package is installed on disk, but the kernel module is not loaded, or the `/dev/nvidia*` device files don't exist.

**Troubleshooting steps**:
```bash
# Step 1: Try loading the kernel module manually
sudo modprobe nvidia

# Step 2: Check if it loaded
lsmod | grep nvidia
# You should see: nvidia, nvidia_modeset, nvidia_drm, nvidia_uvm

# Step 3: If lsmod shows the module but nvidia-smi still fails, try with sudo
sudo nvidia-smi
# This often creates the /dev/nvidia* device files

# Step 4: Enable persistence mode so devices stay available
sudo nvidia-smi -pm 1

# Step 5: Verify device files exist
ls /dev/nvidia*
# Should show: /dev/nvidia0, /dev/nvidia1, ..., /dev/nvidiactl, /dev/nvidia-uvm

# Step 6: Now try without sudo
nvidia-smi
```

**If the module fails to load**:
```bash
# Check for kernel version mismatch
uname -r                           # Your running kernel
dkms status                        # Check if nvidia DKMS module is built for this kernel
sudo dkms autoinstall               # Rebuild modules for current kernel
sudo modprobe nvidia                 # Try again
```

**Common root causes**:
- **Secure Boot** is enabled — it blocks unsigned kernel modules. Disable it in BIOS or sign the module.
- **Kernel was updated** but driver wasn't rebuilt for the new kernel. Reinstall the driver or run `dkms autoinstall`.
- **Driver version mismatch** — multiple driver versions installed, conflicting with each other.

---

### 1.3 GPU Shows "ERR!" or "Unknown Error" in nvidia-smi

**Symptom**: `nvidia-smi` runs but one or more GPUs show error states, or `Xid errors` appear in system logs.

**Troubleshooting steps**:
```bash
# Step 1: Check system logs for GPU errors
sudo dmesg | grep -i "nvrm\|nvidia\|xid" | tail -30

# Step 2: Check for specific Xid error codes
# Common Xid errors:
#   Xid 48: Double Bit ECC error (hardware memory fault) — GPU needs replacement
#   Xid 79: GPU fell off the bus — PCIe or power issue
#   Xid 31: GPU memory page fault — usually a software bug
#   Xid 13: Graphics engine exception — driver crash

# Step 3: Try resetting the GPU
sudo nvidia-smi -r  # Reset GPU (only works if no processes are using it)

# Step 4: If persistent, try a full power cycle
sudo reboot
```

**When to escalate**: Xid 48 (ECC errors) and Xid 79 (fell off bus) usually indicate hardware problems. Contact your cloud provider or hardware team.

---

### 1.4 Wrong Number of GPUs Visible

**Symptom**: You have 8 GPUs but `nvidia-smi` or PyTorch only sees fewer.

**Troubleshooting steps**:
```bash
# Step 1: Check how many nvidia-smi sees
nvidia-smi -L
# Lists all GPUs with their UUIDs

# Step 2: Check if CUDA_VISIBLE_DEVICES is restricting visibility
echo $CUDA_VISIBLE_DEVICES
# If set to "0,1" for example, only GPUs 0 and 1 are visible to applications
# Fix: unset it or set to all GPUs
unset CUDA_VISIBLE_DEVICES

# Step 3: Check in PyTorch
python3 -c "import torch; print(torch.cuda.device_count())"

# Step 4: Check if some GPUs are occupied by other processes
nvidia-smi  # Look at the "Processes" section at the bottom
# If other processes are using GPUs, they might not be available

# Step 5: Verify in lspci
lspci | grep -i nvidia | wc -l
# This shows physically present GPUs — if fewer than expected, hardware/BIOS issue
```

**Common causes**:
- `CUDA_VISIBLE_DEVICES` environment variable is set (most common!)
- Some GPUs have ECC errors and were disabled
- In containers/VMs, not all GPUs were passed through

---

## 2. CUDA Toolkit & Compatibility Issues

### 2.1 CUDA Version Mismatch

**Symptom**: Errors like:
```
RuntimeError: CUDA error: no kernel image is available for execution on the device
```
or
```
The detected CUDA version (12.0) mismatches the version that was used to compile PyTorch (12.8)
```

**What it means**: The software stack has version conflicts. There are THREE different "CUDA versions" that must be compatible:

| Component | What it is | How to check |
|-----------|-----------|--------------|
| **Driver CUDA** | Maximum CUDA version the driver supports | `nvidia-smi` (top right corner) |
| **Toolkit CUDA** | The compiler/libraries installed on disk | `nvcc --version` |
| **PyTorch CUDA** | The CUDA version PyTorch was compiled against | `python -c "import torch; print(torch.version.cuda)"` |

**Compatibility rules**:
- **Driver CUDA >= PyTorch CUDA**: The driver must support at least the version PyTorch was built for. (Drivers are backward compatible — CUDA 13.0 driver runs CUDA 12.8 code fine.)
- **Toolkit CUDA**: Only matters if you have libraries that JIT-compile GPU code (like DeepGEMM). The toolkit version must meet the library's minimum requirements.

**Troubleshooting**:
```bash
# Check all three versions
nvidia-smi                                                    # Driver CUDA
nvcc --version                                                # Toolkit CUDA
python3 -c "import torch; print(torch.version.cuda)"          # PyTorch CUDA

# If PyTorch CUDA > Driver CUDA, you need to either:
# Option A: Update the driver
sudo apt-get install -y nvidia-driver-575  # or newer

# Option B: Install PyTorch for an older CUDA
pip install torch --index-url https://download.pytorch.org/whl/cu121  # for CUDA 12.1
```

---

### 2.2 `nvcc` Not Found or Wrong Version

**Symptom**:
```
nvcc: command not found
```
or JIT compilation errors like:
```
RuntimeError: NVCC version should be >= 12.3
```

**Troubleshooting**:
```bash
# Step 1: Search for nvcc installations
find / -name "nvcc" 2>/dev/null
# Common locations: /usr/local/cuda-12.8/bin/nvcc, /usr/bin/nvcc

# Step 2: If not found, install CUDA toolkit
# Option A: From NVIDIA's repo (recommended, gets latest version)
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-8

# Option B: From Ubuntu repos (often outdated!)
sudo apt-get install -y nvidia-cuda-toolkit
# WARNING: This is usually CUDA 12.0 on Ubuntu 24.04 — too old for many modern libraries

# Step 3: Set CUDA_HOME so libraries can find it
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH

# Step 4: Verify
nvcc --version
```

**Important**: Always prefer NVIDIA's official CUDA toolkit repo over Ubuntu's package. Ubuntu's version is typically 1-2 major versions behind.

---

### 2.3 GPU Architecture Not Supported

**Symptom**:
```
RuntimeError: CUDA error: no kernel image is available for execution on the device
CUDA kernel errors might be asynchronously reported at some other API call
```

**What it means**: The installed PyTorch (or other library) was not compiled for your GPU's architecture.

**Troubleshooting**:
```bash
# Step 1: Find your GPU's compute capability
nvidia-smi --query-gpu=compute_cap --format=csv,noheader
# Example output: 9.0 (for H100/H200)

# Step 2: Check what PyTorch supports
python3 -c "import torch; print(torch.cuda.get_arch_list())"
# Example: ['sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90']
# Your GPU's sm_XX must be in this list

# Step 3: If not supported, install a newer PyTorch version
pip install torch --index-url https://download.pytorch.org/whl/cu128
# Newer PyTorch versions add support for newer GPU architectures
```

**GPU architecture reference**:
| Architecture | Code | GPUs |
|-------------|------|------|
| Volta | sm_70 | V100 |
| Turing | sm_75 | T4, RTX 2080 |
| Ampere | sm_80, sm_86 | A100, A10, RTX 3090 |
| Hopper | sm_90 | H100, H200 |
| Blackwell | sm_100 | B200, GB200 |

---

## 3. Out of Memory (OOM) Errors

### 3.1 CUDA Out of Memory During Model Loading

**Symptom**:
```
torch.cuda.OutOfMemoryError: CUDA out of memory.
Tried to allocate 2.00 GiB. GPU 0 has 79.15 GiB total capacity.
75.23 GiB is already allocated.
```

**What it means**: The model is too large to fit in GPU memory (VRAM).

**Understanding GPU memory for LLMs**:
```
GPU Memory Usage = Model Weights + KV Cache + Activations + Overhead

Example for a 70B parameter model:
- FP16 weights: 70B x 2 bytes = 140 GB
- FP8 weights:  70B x 1 byte  = 70 GB
- KV cache: depends on batch size and sequence length
- Activations: temporary memory during computation (~2-10 GB)
- Overhead: CUDA context, libraries (~1-3 GB per GPU)
```

**Solutions (from simplest to most complex)**:

```bash
# Solution 1: Use a quantized (smaller) model
# Instead of FP16 (2 bytes/param), use FP8 (1 byte/param) or INT4 (0.5 bytes/param)
# Look for model variants with names like: *-FP8, *-GPTQ, *-AWQ, *-GGUF

# Solution 2: Use more GPUs with tensor parallelism
python3 -m sglang.launch_server --model-path ~/models/my-model --tp-size 4
# Splits the model across 4 GPUs instead of 1

# Solution 3: Reduce memory allocated to KV cache
python3 -m sglang.launch_server --mem-fraction-static 0.80
# Use 80% for KV cache instead of the default

# Solution 4: Reduce context length
python3 -m sglang.launch_server --context-length 8192
# Shorter context = smaller KV cache

# Solution 5: Reduce batch size / concurrent requests
python3 -m sglang.launch_server --max-running-requests 16
# Fewer simultaneous requests = less KV cache memory
```

**Quick memory estimation formula**:
```
Minimum GPUs needed = Model Size in GB / (GPU VRAM * 0.85)

Example: 309B MoE model (292 GB in FP8)
  = 292 / (141 * 0.85)
  = 292 / 119.85
  = 2.4 → need at least 3 GPUs (use 4 or 8 for KV cache room)
```

---

### 3.2 OOM During Inference (Not Loading)

**Symptom**: Model loads fine, serves some requests, then crashes with OOM.

**What it means**: The KV cache grew too large as more requests came in or sequences got longer.

**Troubleshooting**:
```bash
# Step 1: Monitor GPU memory in real-time
watch -n 1 nvidia-smi
# This refreshes every 1 second — watch the memory usage columns

# Step 2: Check peak memory usage per GPU
nvidia-smi --query-gpu=memory.used,memory.total --format=csv -l 1
# -l 1 means loop every 1 second

# Step 3: Reduce the memory pressure
# Lower the static memory fraction (less KV cache space)
--mem-fraction-static 0.80    # default is often 0.85-0.90

# Reduce maximum concurrent requests
--max-running-requests 32     # fewer simultaneous conversations

# Reduce context length
--context-length 8192         # shorter max conversation length

# Enable chunked prefill (prevents one giant prompt from spiking memory)
--chunked-prefill-size 4096
```

---

### 3.3 OOM Killed by Linux (Not CUDA OOM)

**Symptom**: Process silently disappears. `dmesg` shows:
```
Out of memory: Killed process 12345 (python3)
```

**What it means**: The system ran out of **CPU RAM** (not GPU memory). Loading large models often requires significant CPU memory too — the model must first be loaded into CPU RAM before being transferred to GPU.

**Troubleshooting**:
```bash
# Step 1: Check available RAM
free -h
# If total RAM < model size, you'll hit this issue

# Step 2: Check if the OOM killer struck
sudo dmesg | grep -i "oom\|killed" | tail -10

# Step 3: Solutions
# Add swap space (slow but prevents OOM kills)
sudo fallocate -l 64G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile

# Or reduce CPU memory usage by loading weights directly to GPU
# Many frameworks support this with flags like --low-cpu-mem or --device-map auto
```

---

## 4. Model Loading Failures

### 4.1 Model Files Not Found

**Symptom**:
```
OSError: ~/models/my-model does not appear to be a valid model directory
```

**Troubleshooting**:
```bash
# Step 1: Verify files exist
ls -la ~/models/my-model/
# Must contain: config.json, tokenizer.json or tokenizer_config.json,
# and model weight files (*.safetensors or *.bin)

# Step 2: Check for incomplete downloads
ls -la ~/models/my-model/*.safetensors
# Check file sizes — if any are 0 bytes or suspiciously small, re-download

# Step 3: Verify config.json is valid JSON
python3 -c "import json; json.load(open('$HOME/models/my-model/config.json'))"
# Should print nothing if valid; error if corrupted

# Step 4: If downloading from Hugging Face, verify completeness
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('XiaomiMiMo/MiMo-V2-Flash',
                  local_dir='$HOME/models/mimo-v2-flash',
                  resume_download=True)  # resumes any incomplete files
"
```

---

### 4.2 `trust_remote_code` Error

**Symptom**:
```
ValueError: Loading this model requires you to execute the remote code in the repo.
Please set trust_remote_code=True.
```

**What it means**: The model includes custom Python code (not just weights) that must be executed. Frameworks block this by default as a security measure.

**Fix**:
```bash
# For SGLang
python3 -m sglang.launch_server --model-path ~/models/my-model --trust-remote-code

# For vLLM
python3 -m vllm.entrypoints.openai.api_server --model ~/models/my-model --trust-remote-code

# For Transformers (Python)
model = AutoModelForCausalLM.from_pretrained("model-name", trust_remote_code=True)
```

**Security note**: Only use `--trust-remote-code` with models from sources you trust. This flag allows arbitrary Python code execution.

---

### 4.3 Corrupted or Incomplete Weight Files

**Symptom**:
```
safetensors_rust.SafetensorError: Error while deserializing header: ...
```
or
```
RuntimeError: PytorchStreamReader failed reading zip archive
```

**Troubleshooting**:
```bash
# Step 1: Check file integrity with checksums
# If the model repo has a SHA256SUMS or similar file:
sha256sum ~/models/my-model/model-00001-of-00059.safetensors
# Compare with expected checksum

# Step 2: Check for incomplete downloads (look at file sizes)
ls -lh ~/models/my-model/model-*.safetensors | head -20
# All shard files should be similar sizes (except possibly the last one)
# Any 0-byte files or much-smaller files indicate incomplete downloads

# Step 3: Re-download with verification
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('XiaomiMiMo/MiMo-V2-Flash',
                  local_dir='$HOME/models/mimo-v2-flash',
                  resume_download=True,
                  force_download=False)  # only re-downloads incomplete files
"

# Step 4: Nuclear option — delete and re-download everything
rm -rf ~/models/my-model
# Then re-download from scratch
```

---

### 4.4 Unsupported Model Architecture

**Symptom**:
```
KeyError: 'MyCustomModelForCausalLM'
```
or
```
ValueError: The model architecture 'MiMoForCausalLM' is not supported.
```

**What it means**: The inference engine (SGLang, vLLM, etc.) doesn't recognize the model's architecture.

**Solutions**:
1. **Update the inference engine** — newer versions add support for new architectures
   ```bash
   pip install --upgrade sglang  # or vllm
   ```
2. **Use `--trust-remote-code`** — the model may include its own architecture implementation
3. **Check the engine's supported model list** — not all engines support all models
4. **Use a different engine** — if SGLang doesn't support it, try vLLM, TGI, or llama.cpp

---

## 5. Dependency & Environment Issues

### 5.1 Package Version Conflicts

**Symptom**:
```
ImportError: cannot import name 'xyz' from 'some_package'
```
or
```
TypeError: function() got an unexpected keyword argument 'new_param'
```

**What it means**: Libraries are at incompatible versions. This was seen in the deploy log with FlashInfer's `sinks` argument error.

**Troubleshooting**:
```bash
# Step 1: Check all installed GPU-related package versions
pip list | grep -iE "torch|sglang|sgl-kernel|flashinfer|flash-attn|vllm|triton|deepgemm"

# Step 2: Check for version requirements
pip show sglang  # Look at "Requires:" field

# Step 3: Try installing compatible versions together
pip install "sglang[all]" --extra-index-url https://docs.sglang.ai/whl/cu128/
# Using [all] ensures compatible sub-packages are installed together

# Step 4: When in doubt, create a fresh environment
conda create -n fresh_env python=3.10 -y
conda activate fresh_env
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install "sglang[all]" --extra-index-url https://docs.sglang.ai/whl/cu128/
```

**Best practice**: Always use a virtual environment (conda or venv) — never install GPU packages in the system Python.

---

### 5.2 `sgl-kernel` / `sglang-kernel` Not Found

**Symptom**:
```
ModuleNotFoundError: No module named 'sgl_kernel'
```

**What it means**: The custom CUDA kernel package for SGLang wasn't installed (sometimes `pip install sglang` doesn't pull it in automatically).

**Fix**:
```bash
# Install it explicitly with the CUDA-specific index
pip install sgl-kernel --extra-index-url https://docs.sglang.ai/whl/cu128/
# Replace cu128 with your CUDA version (cu121, cu124, etc.)

# Verify
python3 -c "from sgl_kernel import common_ops; print('OK')"
```

---

### 5.3 `flash-attn` Installation Fails

**Symptom**: Building `flash-attn` from source fails with compilation errors or takes forever (30+ minutes).

**Troubleshooting**:
```bash
# Option 1: Install pre-built wheel (fast, recommended)
pip install flash-attn --no-build-isolation
# Or from specific index
pip install flash-attn --extra-index-url https://docs.sglang.ai/whl/cu128/

# Option 2: If building from source is needed
# Ensure you have enough RAM (building needs ~16GB)
# Set max parallel jobs to avoid OOM during compilation
MAX_JOBS=4 pip install flash-attn --no-build-isolation

# Option 3: Skip flash-attn entirely and use a different attention backend
python3 -m sglang.launch_server --attention-backend triton  # use Triton instead
```

---

## 6. Multi-GPU / Parallelism Issues

### 6.1 NCCL Errors (Multi-GPU Communication)

**Symptom**:
```
RuntimeError: NCCL error: unhandled system error (or "NCCL timeout")
```
or
```
NCCL WARN: Bootstrap: Connection refused
```

**What it means**: NCCL (NVIDIA Collective Communications Library) handles GPU-to-GPU data transfer. When it fails, GPUs can't talk to each other.

**Troubleshooting**:
```bash
# Step 1: Check GPU interconnect topology
nvidia-smi topo -m
# Shows how GPUs are connected (NVLink, PCIe, etc.)
# NVLink = fast direct connection between GPUs
# PCIe = slower, goes through the CPU

# Step 2: Test basic NCCL communication
# Install nccl-tests if not available
# Then run: all_reduce_perf -b 8 -e 256M -g 8

# Step 3: Set environment variables to help debug
export NCCL_DEBUG=INFO          # Verbose NCCL logging
export NCCL_DEBUG_SUBSYS=ALL    # Log all subsystems

# Step 4: Common fixes
export NCCL_P2P_DISABLE=0       # Ensure peer-to-peer is enabled
export NCCL_IB_DISABLE=1        # Disable InfiniBand if not available
export NCCL_SOCKET_IFNAME=eth0  # Specify network interface

# Step 5: If timeout errors, increase the timeout
export NCCL_TIMEOUT=1800        # 30 minutes (in seconds)
```

**Common causes**:
- Firewall blocking inter-process communication
- Mismatched NCCL versions across nodes
- IOMMU enabled in BIOS (can block P2P GPU communication)
- Running in a container without proper GPU device passthrough

---

### 6.2 Tensor Parallelism Failures

**Symptom**:
```
RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cuda:3
```
or the server crashes during model sharding.

**Troubleshooting**:
```bash
# Step 1: Ensure tp-size divides evenly into model layers
# Most models have a number of attention heads divisible by common TP sizes (2, 4, 8)
# Check the model's config.json:
python3 -c "
import json
cfg = json.load(open('$HOME/models/my-model/config.json'))
print('num_attention_heads:', cfg.get('num_attention_heads'))
print('num_key_value_heads:', cfg.get('num_key_value_heads'))
# Both must be divisible by tp-size
"

# Step 2: Verify all GPUs are the same type
nvidia-smi -L
# Mixing different GPU types (e.g., A100 + H100) usually doesn't work for TP

# Step 3: Try a smaller tp-size
--tp-size 4   # instead of 8
```

---

### 6.3 Hang / Deadlock During Startup

**Symptom**: The server prints some initialization messages, then hangs indefinitely with no output.

**Troubleshooting**:
```bash
# Step 1: Check if it's stuck on NCCL initialization
export NCCL_DEBUG=INFO
# Restart the server — look for "NCCL INFO" messages showing connection attempts

# Step 2: Check if a GPU is stuck
nvidia-smi
# Look at "GPU Util" — if one GPU is at 100% and others are at 0%, it's stuck

# Step 3: Check for zombie processes holding GPU resources
nvidia-smi  # Check "Processes" section at bottom
# Kill any leftover processes from previous runs
kill -9 <PID>

# Step 4: If running in a container, ensure shared memory is large enough
# Docker default is only 64MB — multi-GPU needs much more
docker run --shm-size=16g ...   # Set to 16GB or more

# Step 5: Nuclear option — kill everything and start fresh
sudo fuser -k /dev/nvidia*      # Kill all processes using GPUs
# Or
pkill -f "sglang\|vllm\|python.*launch_server"
```

---

## 7. Inference Server Startup Failures

### 7.1 CUDA Graph Capture Fails

**Symptom**: Server crashes during "Capturing CUDA graphs" phase with various errors.

**What it means**: CUDA graphs pre-record sequences of GPU operations for faster execution. The capture phase is fragile and sensitive to memory/configuration issues.

**Troubleshooting**:
```bash
# Solution 1: Disable CUDA graph capture (slower but more reliable)
--disable-cuda-graph

# Solution 2: Reduce memory to leave room for graph capture
--mem-fraction-static 0.80    # lower from default 0.88-0.90

# Solution 3: Reduce the max batch size being captured
--max-running-requests 32     # fewer concurrent requests

# Solution 4: Check if the attention backend is compatible
--attention-backend triton    # try switching backends
# Options are usually: flashinfer, triton, flash_attn
```

---

### 7.2 DeepGEMM JIT Compilation Errors

**Symptom**:
```
RuntimeError: Assertion error: (major > 12 or (major == 12 and minor >= 3))
```
or other errors mentioning `deep_gemm` and `nvcc`.

**What it means**: DeepGEMM compiles custom GPU kernels at runtime (JIT = Just In Time). It needs a working `nvcc` compiler of version >= 12.3.

**Fix**:
```bash
# Step 1: Install CUDA toolkit 12.3 or newer
sudo apt-get install -y cuda-toolkit-12-8

# Step 2: Point CUDA_HOME to it
export CUDA_HOME=/usr/local/cuda-12.8

# Step 3: Verify
$CUDA_HOME/bin/nvcc --version
# Must show >= 12.3

# Step 4: Launch server with CUDA_HOME set
CUDA_HOME=/usr/local/cuda-12.8 python3 -m sglang.launch_server ...
```

**Note**: First launch takes ~5 minutes for JIT compilation. Subsequent launches use cached kernels and are much faster (~2 minutes).

---

### 7.3 Port Already in Use

**Symptom**:
```
OSError: [Errno 98] Address already in use: ('0.0.0.0', 9001)
```

**Troubleshooting**:
```bash
# Step 1: Find what's using the port
sudo lsof -i :9001
# or
sudo ss -tlnp | grep 9001

# Step 2: Kill the process using the port
kill -9 <PID>

# Step 3: Or just use a different port
--port 9002
```

---

## 8. Slow Inference / Poor Performance

### 8.1 Diagnosing Slow Token Generation

**Key metrics** to understand:
- **TTFT** (Time To First Token) — how long until the first token of the response appears. Dominated by prompt processing ("prefill") time.
- **TPOT** (Time Per Output Token) — how long between each subsequent token. This is the "decode" speed.
- **Throughput** (tokens/second) — total tokens generated per second across all requests.

**Troubleshooting**:
```bash
# Step 1: Check GPU utilization
nvidia-smi
# "GPU-Util" column should be 90-100% during inference
# If low (< 50%), the GPU is underutilized

# Step 2: Check for thermal throttling
nvidia-smi -q -d PERFORMANCE
# or
nvidia-smi --query-gpu=temperature.gpu,clocks_throttle_reasons.active --format=csv -l 1
# If temperature > 80C, the GPU may be throttling

# Step 3: Check GPU clock speeds
nvidia-smi -q -d CLOCK
# Compare current clocks with max clocks — if much lower, GPU is throttling

# Step 4: Enable persistence mode (prevents driver reload delays)
sudo nvidia-smi -pm 1

# Step 5: Set GPU clocks to maximum
sudo nvidia-smi -ac <mem_clock>,<graphics_clock>  # e.g., 2619,1980
# This locks clocks at maximum instead of letting them fluctuate
```

---

### 8.2 Common Performance Tuning Parameters

```bash
python3 -m sglang.launch_server \
    --tp-size 8 \                    # Use all GPUs for tensor parallelism
    --dp-size 2 \                    # Data parallelism for higher throughput
    --enable-dp-attention \          # Efficient attention with DP
    --chunked-prefill-size 8192 \    # Balance prefill and decode
    --max-running-requests 64 \      # Allow enough concurrent requests
    --mem-fraction-static 0.88 \     # Maximize KV cache size
    --attention-backend triton       # Choose the fastest stable backend
```

**Tuning tips**:
| Goal | What to adjust |
|------|---------------|
| Faster single-request latency | Increase `--tp-size` (more GPUs per request) |
| Higher multi-request throughput | Increase `--dp-size` (parallel request processing) |
| Handle longer conversations | Increase `--mem-fraction-static` and `--context-length` |
| Reduce TTFT for long prompts | Increase `--chunked-prefill-size` |
| Prevent memory spikes | Decrease `--max-running-requests` |

---

### 8.3 CPU Bottleneck During Inference

**Symptom**: GPU utilization is low despite many requests being processed.

**Troubleshooting**:
```bash
# Step 1: Check CPU usage
top
# or
htop
# If CPU is at 100%, it's the bottleneck (tokenization, scheduling, etc.)

# Step 2: Check if tokenization is slow
# Some tokenizers are slow in Python — ensure fast tokenizers are being used
python3 -c "
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('$HOME/models/my-model')
print('Fast tokenizer:', t.is_fast)  # Should be True
"

# Step 3: Ensure enough CPU cores
nproc
# Multi-GPU servers need many CPU cores for coordination
# Rule of thumb: at least 4 CPU cores per GPU
```

---

## 9. Numerical Errors & Bad Outputs

### 9.1 Model Outputs Gibberish or Repeating Text

**Possible causes and fixes**:

| Cause | How to identify | Fix |
|-------|----------------|-----|
| Corrupted model weights | Happens immediately on all prompts | Re-download model, verify checksums |
| Wrong tokenizer | Model outputs are consistently wrong | Ensure tokenizer matches the model (check `tokenizer_config.json`) |
| Quantization error | Quality drops compared to full-precision | Try a higher-precision quantization (INT8 instead of INT4) |
| Temperature too high | Outputs are random/wild | Set `temperature` to 0.6-0.8 in API calls |
| Context overflow | Output degrades for long conversations | Reduce input length, check `--context-length` |

---

### 9.2 NaN (Not a Number) / Inf Errors

**Symptom**:
```
RuntimeError: NaN detected in output
```
or model outputs empty/broken responses.

**Troubleshooting**:
```bash
# Step 1: Check if it's a known issue with FP8 quantization
# Some models have numerical stability issues in FP8
# Try FP16 if available

# Step 2: Verify GPU health
nvidia-smi -q -d ECC
# Check for ECC (Error Correcting Code) memory errors
# "Volatile" uncorrectable errors indicate GPU memory problems

# Step 3: Test with a simple deterministic prompt
curl http://localhost:9001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"my-model","messages":[{"role":"user","content":"Say hello"}],"temperature":0}'
# If this produces NaN, the issue is in model loading, not in specific prompts
```

---

## 10. Networking & API Issues

### 10.1 Cannot Connect to Server

**Symptom**: `curl: (7) Failed to connect to localhost port 9001: Connection refused`

**Troubleshooting**:
```bash
# Step 1: Is the server process running?
ps aux | grep sglang
# or
ps aux | grep "launch_server"

# Step 2: Is it still starting up?
tail -f ~/sglang_server.log
# Look for "The server is fired up and ready to roll!" or "Uvicorn running"
# Startup can take 2-10 minutes depending on model size and JIT compilation

# Step 3: Is it listening on the right address?
ss -tlnp | grep 9001
# Should show: LISTEN 0.0.0.0:9001

# Step 4: If server is on 127.0.0.1 instead of 0.0.0.0
# 127.0.0.1 = localhost only (can't be reached from other machines)
# 0.0.0.0 = all network interfaces (reachable from outside)
# Fix: use --host 0.0.0.0

# Step 5: Check firewall
sudo iptables -L -n | grep 9001
# or for cloud VMs, check the cloud console's security group / firewall rules
```

---

### 10.2 Health Check Endpoint

**Always verify the server is healthy before sending real requests**:
```bash
# Basic health check
curl -s http://localhost:9001/health
# Should return HTTP 200

# List available models
curl -s http://localhost:9001/v1/models | python3 -m json.tool

# Quick test request
curl -s http://localhost:9001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mimo-v2-flash",
    "messages": [{"role": "user", "content": "Hello! Reply with OK."}],
    "max_tokens": 10
  }' | python3 -m json.tool
```

---

### 10.3 Request Timeouts

**Symptom**: API requests hang or time out for long prompts.

**Troubleshooting**:
```bash
# Step 1: Check if the server is overwhelmed
# Look at GPU utilization
nvidia-smi
# If all GPUs are at 100%, the server is at capacity

# Step 2: Check server logs for queued requests
tail -f ~/sglang_server.log | grep -i "queue\|waiting\|batch"

# Step 3: Reduce concurrent load
--max-running-requests 32    # limit concurrent requests

# Step 4: Set client-side timeout appropriately
# For long-running generation requests (e.g., 4096 tokens),
# you may need timeouts of 60-120 seconds
curl --max-time 120 http://localhost:9001/v1/chat/completions ...
```

---

## 11. Process & System-Level Issues

### 11.1 Cleaning Up Stuck GPU Processes

```bash
# See what's using the GPUs
nvidia-smi
# Bottom section shows PIDs of processes using each GPU

# Kill specific processes
kill -9 <PID>

# Nuclear option: kill ALL processes on ALL GPUs
sudo fuser -k /dev/nvidia*

# Check if processes are truly gone
nvidia-smi
# Memory usage should drop to near zero
```

---

### 11.2 Server Crashes Silently

**Troubleshooting**:
```bash
# Step 1: Check if it was OOM-killed by Linux
sudo dmesg | grep -i "oom\|killed" | tail -5

# Step 2: Check server logs
tail -100 ~/sglang_server.log

# Step 3: Check system logs
journalctl -u nvidia-persistenced --since "1 hour ago"
sudo dmesg | grep -i nvidia | tail -20

# Step 4: Check for GPU errors
nvidia-smi -q -d ECC,PAGE_RETIREMENT
# ECC errors or retired pages indicate hardware failure

# Step 5: Run with more verbose logging
SGLANG_LOG_LEVEL=DEBUG python3 -m sglang.launch_server ...
```

---

### 11.3 Running Server in Background Reliably

```bash
# Method 1: nohup (simple)
nohup bash -c 'CUDA_HOME=/usr/local/cuda-12.8 python3 -m sglang.launch_server \
    --model-path ~/models/mimo-v2-flash \
    --tp-size 8 --port 9001' > ~/sglang_server.log 2>&1 &
echo $!  # Note the PID

# Method 2: tmux (recommended — you can reattach to see output)
tmux new-session -d -s sglang 'CUDA_HOME=/usr/local/cuda-12.8 python3 -m sglang.launch_server \
    --model-path ~/models/mimo-v2-flash --tp-size 8 --port 9001'
# Later, reattach with: tmux attach -t sglang

# Method 3: systemd service (production — auto-restarts on crash)
# Create /etc/systemd/system/sglang.service with appropriate config
```

---

## 12. Common Error Messages Quick Reference

| Error Message | Likely Cause | Quick Fix |
|--------------|-------------|-----------|
| `CUDA out of memory` | Model too large for GPU(s) | Increase `--tp-size`, reduce `--mem-fraction-static`, use quantized model |
| `NVIDIA-SMI has failed` | Driver not loaded | `sudo modprobe nvidia && sudo nvidia-smi` |
| `no kernel image available` | PyTorch compiled for wrong GPU arch | Update PyTorch or use matching CUDA version |
| `NCCL error` / `NCCL timeout` | Multi-GPU communication failure | Set `NCCL_DEBUG=INFO`, check topology with `nvidia-smi topo -m` |
| `NVCC version should be >= 12.3` | CUDA toolkit too old | Install `cuda-toolkit-12-8` from NVIDIA's repo |
| `trust_remote_code` | Model has custom code | Add `--trust-remote-code` flag |
| `Address already in use` | Port occupied | `kill -9 $(lsof -t -i:9001)` or use different `--port` |
| `unexpected keyword argument` | Library version mismatch | Update packages or switch backends (e.g., `--attention-backend triton`) |
| `SafetensorError` | Corrupted weight files | Re-download model weights |
| `ModuleNotFoundError: sgl_kernel` | Missing CUDA kernel package | `pip install sgl-kernel --extra-index-url ...` |
| `AssertionError: cuda_home` | CUDA_HOME not set | `export CUDA_HOME=/usr/local/cuda-12.8` |
| `Connection refused` on API call | Server not ready or crashed | Check logs, wait for startup, verify port |

---

## Diagnostic Cheat Sheet

Run these commands first whenever something goes wrong:

```bash
# 1. GPU & Driver status
nvidia-smi

# 2. GPU errors in system log
sudo dmesg | grep -i "nvidia\|nvrm\|xid" | tail -10

# 3. OOM kills
sudo dmesg | grep -i "oom\|killed" | tail -5

# 4. CUDA versions
nvidia-smi | head -3                                    # Driver CUDA
nvcc --version 2>/dev/null || echo "nvcc not found"     # Toolkit CUDA
python3 -c "import torch; print(torch.version.cuda)"   # PyTorch CUDA

# 5. GPU processes
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

# 6. GPU memory usage
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv

# 7. Server process running?
ps aux | grep -E "sglang|vllm|launch_server" | grep -v grep

# 8. Server listening?
ss -tlnp | grep -E "9001|8000|8080"

# 9. Server logs
tail -50 ~/sglang_server.log
```
