# GPU Computing Commands Explained

Here's every GPU-related command from the deployment log, explained for a complete beginner.

---

## 1. Discovering GPUs on the Machine

### `lspci | grep -i nvidia`
```
lspci | grep -i nvidia
```
- **`lspci`** — Lists all hardware devices connected to the PCI bus (the physical connectors inside the computer where GPUs, network cards, etc. plug in).
- **`|`** — A "pipe" that sends the output of one command into another.
- **`grep -i nvidia`** — Filters the list to only show lines containing "nvidia" (case-insensitive `-i`).
- **Purpose**: Confirms that GPU cards are physically installed in the machine, even before any software/driver is set up. This is a hardware-level check — it talks to the motherboard, not to the GPU driver.

### `ls /dev/nvidia*`
```
ls /dev/nvidia*
```
- In Linux, hardware devices appear as special files under `/dev/`. When the NVIDIA driver is loaded, it creates files like `/dev/nvidia0`, `/dev/nvidia1`, etc. — one per GPU.
- **Purpose**: Checks whether the driver has created device files. If these don't exist, software can't talk to the GPUs yet.

### `cat /proc/driver/nvidia/version`
```
cat /proc/driver/nvidia/version
```
- `/proc/` is a virtual filesystem that exposes kernel and driver information.
- **Purpose**: Checks if the NVIDIA kernel driver is loaded and which version it is.

---

## 2. Installing and Loading the GPU Driver

### `sudo apt-get install -y nvidia-driver-575`
```
sudo apt-get install -y nvidia-driver-575
```
- **`sudo`** — Runs the command as administrator (root).
- **`apt-get install`** — Installs a software package on Ubuntu/Debian.
- **`-y`** — Automatically answers "yes" to confirmation prompts.
- **`nvidia-driver-575`** — The NVIDIA GPU driver package, version 575. The driver is the software layer that lets the operating system communicate with the GPU hardware.
- **Without a driver, the OS can see the GPU on the PCI bus but cannot use it for anything.**

### `sudo modprobe nvidia`
```
sudo modprobe nvidia
```
- **`modprobe`** — Loads a kernel module (a piece of code that extends the Linux kernel).
- **`nvidia`** — The NVIDIA kernel module.
- **Purpose**: After installing the driver package, you need to load it into the running kernel. Think of it like: the installer puts the driver files on disk, and `modprobe` activates them. (Normally a reboot would do this automatically, but `modprobe` avoids needing to reboot.)

### `lsmod | grep nvidia`
```
lsmod | grep nvidia
```
- **`lsmod`** — Lists all currently loaded kernel modules.
- **Purpose**: Verifies that the nvidia modules (`nvidia`, `nvidia_modeset`, `nvidia_drm`) are actually loaded in memory.

---

## 3. nvidia-smi — The GPU Management Swiss Army Knife

### Basic usage
```
nvidia-smi
```
- **SMI** = System Management Interface.
- This is the **single most important GPU command**. It shows:
  - Each GPU's name, temperature, power usage
  - How much GPU memory is used vs. available
  - Which processes are running on the GPU
  - Driver version and CUDA version
- If this command fails, your GPU setup is broken.

### Query specific info
```
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
```
- **`--query-gpu=...`** — Asks for specific fields (GPU name, total memory, driver version).
- **`--format=csv,noheader`** — Outputs as clean CSV without column headers.
- **Purpose**: Machine-readable way to get GPU specs, useful in scripts.

### Enable persistence mode
```
sudo nvidia-smi -pm 1
```
- **`-pm 1`** — Enables **persistence mode**.
- **What it does**: Normally, the NVIDIA driver unloads itself when no GPU application is running, and reloads when one starts. This causes a delay (several seconds) every time you launch a GPU program. Persistence mode keeps the driver loaded at all times.
- **Why it matters**: For a server running an AI model, you want instant GPU access without startup delays.

---

## 4. CUDA Toolkit

### What is CUDA?
CUDA is NVIDIA's programming platform that lets software run computations on the GPU instead of the CPU. Deep learning frameworks like PyTorch are built on CUDA. There are two related but different things:

- **CUDA Driver** (comes with the GPU driver) — the low-level runtime
- **CUDA Toolkit** (installed separately) — includes the compiler (`nvcc`) and libraries needed to build/compile GPU code

### `nvcc --version`
```
nvcc --version
```
- **`nvcc`** = NVIDIA CUDA Compiler.
- **Purpose**: Checks which version of the CUDA Toolkit compiler is installed. Some libraries (like DeepGEMM in this log) compile GPU code on-the-fly (JIT = Just In Time), so they need `nvcc` available at runtime.

### Installing CUDA Toolkit (Ubuntu's old version)
```
sudo apt-get install -y nvidia-cuda-toolkit
```
- Installs CUDA toolkit from Ubuntu's built-in package repository. **Problem**: Ubuntu 24.04 ships CUDA 12.0, which was too old (DeepGEMM requires >= 12.3).

### Installing CUDA Toolkit 12.8 (from NVIDIA's repo)
```
wget -q https://developer.download.nvidia.com/.../cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb
sudo dpkg -i /tmp/cuda-keyring.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-8
```
- **`wget`** — Downloads a file from the internet.
- **`cuda-keyring`** — A small package that adds NVIDIA's official package repository and its cryptographic signing key to your system, so `apt-get` trusts packages from NVIDIA.
- **`dpkg -i`** — Installs a `.deb` package directly.
- **`apt-get update`** — Refreshes the list of available packages (now including NVIDIA's repo).
- **`cuda-toolkit-12-8`** — Installs CUDA 12.8 from NVIDIA's repo.

### `CUDA_HOME=/usr/local/cuda-12.8`
```
CUDA_HOME=/usr/local/cuda-12.8 python3 -m sglang.launch_server ...
```
- **`CUDA_HOME`** is an environment variable that tells GPU libraries where to find the CUDA toolkit (compiler, headers, libraries).
- Setting it before a command makes it available only for that command.
- DeepGEMM reads this to find `nvcc` for JIT-compiling optimized matrix multiplication kernels.

---

## 5. PyTorch GPU Verification

```python
import torch
print('CUDA:', torch.version.cuda)        # Which CUDA version PyTorch was built for
print('GPU count:', torch.cuda.device_count())  # How many GPUs PyTorch can see
print('GPU:', torch.cuda.get_device_name(0))    # Name of the first GPU (index 0)
print('Arch list:', torch.cuda.get_arch_list()) # Which GPU architectures are supported
```
- **`torch.cuda`** — PyTorch's module for GPU interaction.
- **`device_count()`** — Returns how many GPUs are available. Here it returns 8.
- **`get_device_name(0)`** — Gets the name of GPU #0 (zero-indexed).
- **`get_arch_list()`** — Shows supported GPU architecture codes:
  - `sm_70` = Volta (V100)
  - `sm_80` = Ampere (A100)
  - `sm_90` = Hopper (H100/H200) — the ones used here
  - `sm_100` = Blackwell (B200)
  - These codes are called "compute capability" and determine which GPUs your PyTorch can run on.

---

## 6. SGLang Server Launch Parameters (GPU-related ones)

```bash
python3 -m sglang.launch_server \
    --tp-size 8 \
    --dp-size 2 \
    --enable-dp-attention \
    --mem-fraction-static 0.88 \
    --attention-backend triton \
    ...
```

| Flag | Meaning |
|------|---------|
| `--tp-size 8` | **Tensor Parallelism** — splits the model across 8 GPUs. The 309B parameter model is too large for one GPU (141GB), so it's sharded across all 8. Each GPU holds a slice of every layer. |
| `--dp-size 2` | **Data Parallelism** — creates 2 replicas that can process different requests simultaneously. With TP=8 and DP=2, the 8 GPUs are logically split into 2 groups of 4 GPUs. Wait — actually TP=8 means all 8 GPUs work together, and DP=2 means there are 2 data-parallel workers each using all 8 GPUs with dp-attention. |
| `--enable-dp-attention` | A special mode where data parallelism is applied at the attention layer level, allowing the KV cache to be shared more efficiently. |
| `--mem-fraction-static 0.88` | Use 88% of each GPU's memory for the static KV cache (the memory that stores conversation context). The remaining 12% is for model weights, activations, and temporary buffers. |
| `--attention-backend triton` | Which library to use for the attention computation. **Triton** is an open-source GPU programming language by OpenAI. The alternative **FlashInfer** had a bug (API mismatch), so Triton was used instead. |
| `--page-size 1` | KV cache page size — how memory is allocated in chunks. Page size 1 means fine-grained allocation (less memory waste, but more overhead). |
| `--chunked-prefill-size 8192` | When processing a long prompt, break it into chunks of 8192 tokens instead of processing all at once. This prevents one long prompt from blocking the GPU for too long. |
| `--context-length 16384` | Maximum sequence length (prompt + response) = 16K tokens. |

---

## Summary: The GPU Software Stack

```
┌─────────────────────────────┐
│   Your Application (SGLang) │  ← Python, serves the AI model
├─────────────────────────────┤
│   PyTorch + CUDA Libraries  │  ← Deep learning framework
├─────────────────────────────┤
│   CUDA Toolkit (nvcc, etc.) │  ← Compiler & libraries for GPU code
├─────────────────────────────┤
│   NVIDIA Driver (kernel)    │  ← Talks to GPU hardware
├─────────────────────────────┤
│   GPU Hardware (H200 x8)    │  ← The physical cards
└─────────────────────────────┘
```

Each layer depends on the one below it. That's why the deployment log installs them bottom-up: driver → CUDA toolkit → PyTorch → SGLang.
