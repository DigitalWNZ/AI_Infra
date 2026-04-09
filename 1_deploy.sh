#!/bin/bash
# MiMo-V2-Flash Deployment Script
# Deploys the 309B MoE FP8 model on 8x H200 GPUs using SGLang 0.5.10
#
# Usage: bash deploy.sh [--skip-download] [--start-only]
#   --skip-download  Skip model download (if already downloaded)
#   --start-only     Skip all setup, just launch the server

set -euo pipefail

# ─── Configuration ──────────────────────────────────────────────────────────────
MODEL_REPO="XiaomiMiMo/MiMo-V2-Flash"
MODEL_DIR="$HOME/models/mimo-v2-flash"
CONDA_DIR="$HOME/miniconda3"
CONDA_ENV="mimo"
CUDA_TOOLKIT_VER="12-8"
CUDA_HOME="/usr/local/cuda-12.8"
SERVER_PORT=9001
SERVER_LOG="$HOME/sglang_server.log"

# ─── Parse Arguments ───────────────────────────────────────────────────────────
SKIP_DOWNLOAD=false
START_ONLY=false
for arg in "$@"; do
    case $arg in
        --skip-download) SKIP_DOWNLOAD=true ;;
        --start-only)    START_ONLY=true ;;
    esac
done

# ─── Helper Functions ──────────────────────────────────────────────────────────
log()  { echo -e "\n\033[1;32m[$(date '+%H:%M:%S')] $1\033[0m"; }
err()  { echo -e "\n\033[1;31m[ERROR] $1\033[0m" >&2; exit 1; }
warn() { echo -e "\033[1;33m[WARN] $1\033[0m"; }

wait_for_server() {
    local max_wait=600  # 10 minutes max (DeepGEMM JIT can take 5+ min)
    local elapsed=0
    log "Waiting for server to be ready (up to ${max_wait}s)..."
    while [ $elapsed -lt $max_wait ]; do
        if curl -s http://localhost:${SERVER_PORT}/health > /dev/null 2>&1; then
            return 0
        fi
        sleep 5
        elapsed=$((elapsed + 5))
        # Show progress every 30 seconds
        if [ $((elapsed % 30)) -eq 0 ]; then
            echo "  ... still waiting (${elapsed}s elapsed)"
        fi
    done
    return 1
}

# ─── Start-Only Mode ───────────────────────────────────────────────────────────
if [ "$START_ONLY" = true ]; then
    log "Start-only mode: launching server"

    source "$CONDA_DIR/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"

    # CUDA_HOME is required by DeepGEMM's JIT compiler to find nvcc
    CUDA_HOME="$CUDA_HOME" python3 -m sglang.launch_server \
        --model-path "$MODEL_DIR" \
        --served-model-name mimo-v2-flash \
        --tp-size 8 --dp-size 2 --enable-dp-attention \
        --page-size 1 --host 0.0.0.0 --port "$SERVER_PORT" \
        --trust-remote-code --mem-fraction-static 0.88 \
        --max-running-requests 64 --chunked-prefill-size 8192 \
        --tool-call-parser mimo --context-length 16384 \
        --attention-backend triton > "$SERVER_LOG" 2>&1 &

    if wait_for_server; then
        log "Server is ready at http://localhost:${SERVER_PORT}"
    else
        err "Server failed to start. Check $SERVER_LOG"
    fi
    exit 0
fi

# ═══════════════════════════════════════════════════════════════════════════════
#  Full Deployment
# ═══════════════════════════════════════════════════════════════════════════════

log "Starting MiMo-V2-Flash full deployment"

# ─── Step 1: NVIDIA Driver ─────────────────────────────────────────────────────
log "Step 1: Checking NVIDIA driver"

if nvidia-smi > /dev/null 2>&1; then
    echo "  NVIDIA driver already working"
else
    # Load module if installed but not loaded
    if sudo modprobe nvidia 2>/dev/null; then
        # modprobe loads the kernel module, but nvidia-smi may still fail if
        # /dev/nvidia* device files haven't been created yet.
        # Running nvidia-smi as root triggers device file creation.
        sudo nvidia-smi > /dev/null 2>&1 || true
    fi

    if ! nvidia-smi > /dev/null 2>&1; then
        log "Installing NVIDIA driver..."
        sudo apt-get update -qq
        # nvidia-driver-575 is the server edition, suitable for headless GPU machines.
        # It pulls in the correct kernel module for the running kernel.
        sudo apt-get install -y -qq nvidia-driver-575
        sudo modprobe nvidia
        sudo nvidia-smi > /dev/null 2>&1 \
            || err "Failed to initialize NVIDIA driver. A reboot may be required."
    fi
fi

# Enable persistence mode to avoid GPU re-initialization latency between runs
sudo nvidia-smi -pm 1 > /dev/null 2>&1

echo "  $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1) driver OK"
echo "  $(nvidia-smi --query-gpu=count --format=csv,noheader | head -1)x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

# ─── Step 2: CUDA Toolkit 12.8 ─────────────────────────────────────────────────
log "Step 2: Checking CUDA toolkit"

if [ -x "$CUDA_HOME/bin/nvcc" ]; then
    echo "  CUDA toolkit already installed at $CUDA_HOME"
else
    log "Installing CUDA toolkit 12.8..."
    # We need CUDA toolkit >= 12.3 because DeepGEMM (used by SGLang for MoE FP8
    # GEMM operations) JIT-compiles kernels at server startup and requires nvcc >= 12.3.
    # Ubuntu's default nvidia-cuda-toolkit package is 12.0, which is too old.
    # We install from NVIDIA's official repo to get 12.8.
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
        -O /tmp/cuda-keyring.deb
    sudo dpkg -i /tmp/cuda-keyring.deb
    sudo apt-get update -qq
    sudo apt-get install -y -qq cuda-toolkit-${CUDA_TOOLKIT_VER}
fi

echo "  $($CUDA_HOME/bin/nvcc --version | grep 'release' | sed 's/.*release /CUDA /' | sed 's/,.*//')"

# ─── Step 3: Conda Environment ─────────────────────────────────────────────────
log "Step 3: Setting up Conda environment"

if [ ! -d "$CONDA_DIR" ]; then
    log "Installing Miniconda..."
    curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p "$CONDA_DIR"
    rm /tmp/miniconda.sh
fi

export PATH="$CONDA_DIR/bin:$PATH"
source "$CONDA_DIR/etc/profile.d/conda.sh"

# Accept TOS non-interactively (required on fresh conda installs)
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>/dev/null || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r 2>/dev/null || true

if ! conda env list | grep -q "^${CONDA_ENV} "; then
    log "Creating conda environment '$CONDA_ENV' with Python 3.10..."
    conda create -n "$CONDA_ENV" python=3.10 -y -q
else
    echo "  Conda env '$CONDA_ENV' already exists"
fi

conda activate "$CONDA_ENV"
echo "  Python $(python3 --version 2>&1 | awk '{print $2}')"

# ─── Step 4: Install PyTorch ───────────────────────────────────────────────────
log "Step 4: Installing PyTorch"

TORCH_VER=$(python3 -c "import torch; print(torch.__version__)" 2>/dev/null || echo "none")
if [[ "$TORCH_VER" == "2.9.1"* ]]; then
    echo "  PyTorch $TORCH_VER already installed"
else
    log "Installing PyTorch 2.9.1+cu128..."
    # PyTorch version must be 2.9.x. Version 2.10.0+ causes ABI incompatibility
    # with sgl-kernel (c10_cuda_check_implementation function signature changed
    # from int to unsigned int), leading to ImportError at runtime.
    pip install -q torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 \
        --index-url https://download.pytorch.org/whl/cu128
fi

# ─── Step 5: Install SGLang ────────────────────────────────────────────────────
log "Step 5: Installing SGLang and dependencies"

SGLANG_VER=$(python3 -c "import sglang; print(sglang.__version__)" 2>/dev/null || echo "none")
if [ "$SGLANG_VER" = "0.5.10" ]; then
    echo "  SGLang $SGLANG_VER already installed"
else
    pip install -q "sglang[all]" --extra-index-url https://docs.sglang.ai/whl/cu128/
fi

# sgl-kernel is not always pulled in by sglang[all], install it explicitly.
# It provides optimized CUDA kernels for attention, sampling, etc.
if ! python3 -c "from sgl_kernel import common_ops" 2>/dev/null; then
    log "Installing sgl-kernel..."
    pip install -q sgl-kernel --extra-index-url https://docs.sglang.ai/whl/cu128/
fi

echo "  SGLang $(python3 -c 'import sglang; print(sglang.__version__)')"
echo "  sgl-kernel OK"

# ─── Step 6: Verify Environment ───────────────────────────────────────────────
log "Step 6: Verifying environment"

python3 -c "
import torch
assert torch.cuda.is_available(), 'CUDA not available'
gpu_count = torch.cuda.device_count()
assert gpu_count == 8, f'Expected 8 GPUs, found {gpu_count}'
print(f'  PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {gpu_count}x {torch.cuda.get_device_name(0)}')
"

CUDA_HOME="$CUDA_HOME" python3 -c "
from sgl_kernel import common_ops
import deep_gemm
print('  sgl-kernel and deep_gemm loaded OK')
"

# ─── Step 7: Download Model ───────────────────────────────────────────────────
log "Step 7: Model files"

if [ "$SKIP_DOWNLOAD" = true ]; then
    echo "  Skipping download (--skip-download)"
elif [ -f "$MODEL_DIR/config.json" ]; then
    echo "  Model already downloaded at $MODEL_DIR"
else
    log "Downloading $MODEL_REPO (~292GB)..."
    mkdir -p "$MODEL_DIR"
    # Use the Python API because huggingface-cli entry point is sometimes
    # not installed properly in conda environments.
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('${MODEL_REPO}', local_dir='${MODEL_DIR}')
print('Download complete')
"
fi

echo "  Model size: $(du -sh "$MODEL_DIR" 2>/dev/null | cut -f1)"

# ─── Step 8: Launch Server ─────────────────────────────────────────────────────
log "Step 8: Launching SGLang server"

# Kill any existing server on the same port
if lsof -i :${SERVER_PORT} > /dev/null 2>&1; then
    warn "Port $SERVER_PORT already in use, killing existing process..."
    fuser -k ${SERVER_PORT}/tcp 2>/dev/null || true
    sleep 3
fi

# CUDA_HOME: required by DeepGEMM JIT compiler to find nvcc for kernel compilation.
#
# Server launch parameters explained:
#   --tp-size 8 --dp-size 2 --enable-dp-attention
#       In SGLang, tp-size is the total GPU count (world_size), not per-group TP.
#       With dp-size=2, the actual tensor parallelism per group is 8/2=4.
#       This is necessary because MiMo-V2-Flash has only 4 global KV heads
#       (num_key_value_heads=4), which cannot be evenly split across 8 GPUs.
#       TP=4 allows 1 KV head per GPU.
#
#   --page-size 1
#       MoE models benefit from page_size=1 for fine-grained KV cache management.
#
#   --mem-fraction-static 0.88
#       Allocate 88% of GPU memory for static use (model weights + KV cache).
#       Leaves ~12% for activations and CUDA workspace.
#
#   --attention-backend triton
#       FlashInfer 0.6.7.post2 has an API mismatch with SGLang 0.5.10
#       (unexpected 'sinks' kwarg in forward_decode). Triton backend avoids this.
#
#   --tool-call-parser mimo
#       Use MiMo's native tool call format for function calling support.
#
#   --chunked-prefill-size 8192
#       Split long prefills into 8K-token chunks to avoid blocking decode requests
#       for too long, balancing throughput and latency.
CUDA_HOME="$CUDA_HOME" python3 -m sglang.launch_server \
    --model-path "$MODEL_DIR" \
    --served-model-name mimo-v2-flash \
    --tp-size 8 \
    --dp-size 2 \
    --enable-dp-attention \
    --page-size 1 \
    --host 0.0.0.0 \
    --port "$SERVER_PORT" \
    --trust-remote-code \
    --mem-fraction-static 0.88 \
    --max-running-requests 64 \
    --chunked-prefill-size 8192 \
    --tool-call-parser mimo \
    --context-length 16384 \
    --attention-backend triton > "$SERVER_LOG" 2>&1 &

SERVER_PID=$!
echo "  Server PID: $SERVER_PID"
echo "  Log: $SERVER_LOG"

# ─── Step 9: Wait for Server Ready ────────────────────────────────────────────
# First launch takes ~6.5 min due to DeepGEMM JIT compilation (16K warmup iterations).
# Subsequent launches are ~2 min because compiled kernels are cached.
if wait_for_server; then
    log "Server is ready!"
else
    err "Server failed to start within timeout. Check $SERVER_LOG"
fi

# ─── Step 10: Smoke Test ──────────────────────────────────────────────────────
log "Step 10: Running smoke test"

RESPONSE=$(curl -s http://localhost:${SERVER_PORT}/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "mimo-v2-flash",
        "messages": [{"role": "user", "content": "What is 2+2? Reply with just the number."}],
        "max_tokens": 16
    }')

CONTENT=$(echo "$RESPONSE" | python3 -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'])" 2>/dev/null)

if [ -n "$CONTENT" ]; then
    echo "  Model response: $CONTENT"
    log "Deployment complete! API available at http://localhost:${SERVER_PORT}"
else
    warn "Smoke test got unexpected response. Server may still be warming up."
    echo "  Raw response: $RESPONSE"
fi

echo ""
echo "  Usage example:"
echo "    curl http://localhost:${SERVER_PORT}/v1/chat/completions \\"
echo "      -H 'Content-Type: application/json' \\"
echo "      -d '{\"model\":\"mimo-v2-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"max_tokens\":256}'"
echo ""
