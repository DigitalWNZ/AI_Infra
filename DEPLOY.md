# MiMo-V2-Flash 部署指南

## 模型概述

- **模型**: MiMo-V2-Flash (309B MoE, FP8)
- **开发者**: 小米 LLM Core Team
- **模型大小**: 292GB (磁盘)
- **架构**: Mixture of Experts (MoE), 支持 tool calling

## 硬件要求

| 项目 | 最低要求 |
|------|---------|
| GPU | 8x NVIDIA RTX PRO 6000 Blackwell Server Edition (96GB) |
| GPU 架构 | SM 12.0 (Blackwell) |
| NVIDIA 驱动 | >= 580.x (CUDA >= 13.0) |
| 系统内存 | >= 128GB |
| 磁盘空间 | >= 300GB (模型文件) |

## 软件环境

| 组件 | 版本 |
|------|------|
| Python | 3.10 |
| PyTorch | 2.9.1+cu128 |
| SGLang | 0.5.10 |
| sgl-kernel | 0.3.21 |
| sglang-kernel | 0.4.1 |
| FlashInfer | 0.6.7.post2 |

> **重要**: PyTorch 版本必须为 2.9.x。2.10.0 会导致 sgl-kernel ABI 不兼容 (`c10_cuda_check_implementation` 函数签名变更: `int` vs `unsigned int`)。

---

## 部署步骤

### 第 1 步: 创建 Conda 环境

```bash
conda create -n mimo python=3.10 -y
conda activate mimo
```

### 第 2 步: 安装 PyTorch (cu128)

```bash
pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 \
    --index-url https://download.pytorch.org/whl/cu128
```

> **注意**: 不要安装 PyTorch 2.10.0+，会导致 sgl-kernel 加载失败。

### 第 3 步: 安装 SGLang 及依赖

```bash
pip install "sglang[all]" --extra-index-url https://docs.sglang.ai/whl/cu128/
```

这会自动安装:
- sglang 0.5.10
- sgl-kernel 0.3.21
- sglang-kernel 0.4.1
- flashinfer-python 0.6.7.post2
- 以及其他依赖

### 第 4 步: 下载模型

```bash
# 使用 huggingface-cli 下载
huggingface-cli download XiaomiMiMo/MiMo-V2-Flash \
    --local-dir /path/to/models/mimo-v2-flash

# 或使用 git lfs
git lfs install
git clone https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash /path/to/models/mimo-v2-flash
```

### 第 5 步: 验证环境

```bash
# 验证 GPU 检测
python3 -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA:', torch.version.cuda)
print('GPU count:', torch.cuda.device_count())
print('GPU:', torch.cuda.get_device_name(0))
print('Arch list:', torch.cuda.get_arch_list())
"

# 验证 sgl-kernel 加载
FLASHINFER_CUDA_ARCH_LIST="12.0f" python3 -c "
from sgl_kernel import common_ops
print('sgl_kernel loaded OK')
"
```

预期输出应包含 `sm_120` 在 arch list 中，且 sgl_kernel 加载成功。

### 第 6 步: 启动服务

```bash
FLASHINFER_CUDA_ARCH_LIST="12.0f" \
python3 -m sglang.launch_server \
    --model-path /path/to/models/mimo-v2-flash \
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
    --attention-backend triton
```

启动耗时约 5 分钟 (模型加载 + JIT 内核编译)。

### 第 7 步: 验证服务

```bash
# 检查健康状态
curl http://localhost:9001/health

# 检查模型列表
curl http://localhost:9001/v1/models

# 测试推理
curl http://localhost:9001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mimo-v2-flash",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 256
  }'
```

---

## 关键参数说明

| 参数 | 值 | 说明 |
|------|-----|------|
| `--tp-size 8` | 8 | SGLang 中 tp-size 代表总 GPU 数 (world size)，不是每组的 TP 数 |
| `--dp-size 2` | 2 | 将 8 个 GPU 分成 2 个数据并行组，每组实际 TP=4 |
| `--enable-dp-attention` | - | 启用 DP attention，必须与 dp-size > 1 配合使用 |
| `--attention-backend triton` | triton | 使用 Triton attention 后端，避免 FlashInfer JIT 编译问题 |
| `--mem-fraction-static 0.88` | 0.88 | 分配 88% 可用显存给 KV cache |
| `--page-size 1` | 1 | MoE 模型推荐 page size 为 1 |
| `--context-length 16384` | 16384 | 上下文长度，可根据显存调整 |
| `--chunked-prefill-size 8192` | 8192 | 分块预填充大小，平衡吞吐和延迟 |
| `--tool-call-parser mimo` | mimo | 使用 MiMo 原生 tool call 解析器 |
| `FLASHINFER_CUDA_ARCH_LIST="12.0f"` | 12.0f | 绕过 FlashInfer 的 CUDA 版本检查 (toolkit 12.8 < 要求的 12.9) |

---

## 为什么 TP=4/DP=2 而不是 TP=8?

MiMo-V2-Flash 的注意力头配置:
- `num_key_value_heads`: 4 (全局注意力)
- `swa_num_key_value_heads`: 8 (滑动窗口注意力)

TP 并行要求 KV heads 能被 TP 数整除。实际 TP=8 时，4 个全局 KV heads 无法均分到 8 个 GPU 上，会导致:
```
RuntimeError: start (12) + length (2) exceeds dimension size (12)
```

因此使用 `--tp-size 8 --dp-size 2`，实际每组 TP = 8/2 = 4，4 个 KV heads 均分到 4 个 GPU，每 GPU 1 个 head。

---

## GPU 显存分布

| GPU | 进程 | 显存占用 | 用途 |
|-----|------|---------|------|
| 0 | scheduler_DP0_TP0 | ~86 GB | DP 组 0, TP worker 0 |
| 1 | scheduler_DP0_TP1 | ~86 GB | DP 组 0, TP worker 1 |
| 2 | scheduler_DP0_TP2 | ~86 GB | DP 组 0, TP worker 2 |
| 3 | scheduler_DP0_TP3 | ~86 GB | DP 组 0, TP worker 3 |
| 4 | scheduler_DP1_TP4 | ~86 GB | DP 组 1, TP worker 0 |
| 5 | scheduler_DP1_TP5 | ~86 GB | DP 组 1, TP worker 1 |
| 6 | scheduler_DP1_TP6 | ~86 GB | DP 组 1, TP worker 2 |
| 7 | scheduler_DP1_TP7 | ~86 GB | DP 组 1, TP worker 3 |

每 GPU 约 86GB/98GB，剩余 ~12GB 用于 KV cache。

---

## 常见问题

### Q1: FlashInfer 报错 "SM 12.x requires CUDA >= 12.9"
**原因**: FlashInfer 检查的是 CUDA toolkit 版本 (12.8)，而非驱动版本 (13.0)。
**解决**: 设置环境变量 `FLASHINFER_CUDA_ARCH_LIST="12.0f"` 绕过检查。

### Q2: sgl-kernel ImportError (undefined symbol)
**原因**: sgl-kernel 与 PyTorch 版本 ABI 不兼容。常见于 PyTorch 2.10.0+。
**解决**: 降级到 PyTorch 2.9.1+cu128。

### Q3: 只有 4 个 GPU 被使用
**原因**: SGLang 的 `--tp-size` 是 world size (总 GPU 数)，不是每组的 TP。`--tp-size 4 --dp-size 2` 只会用 4 个 GPU。
**解决**: 设置 `--tp-size 8 --dp-size 2` 使用全部 8 个 GPU。

### Q4: 输出在 reasoning_content 而不是 content
**原因**: 使用了 `--reasoning-parser qwen3`，所有输出被解析为 reasoning tokens。
**解决**: 去掉 `--reasoning-parser qwen3` 参数，输出将正常出现在 `content` 字段。

### Q5: 启动时被 OOM Kill (exit code 137)
**原因**: TP=4 不加 DP 时，每 GPU 承载约 75GB 权重，剩余空间不足以分配 KV cache。
**解决**: 使用 DP=2 分散到 8 个 GPU，或降低 `--mem-fraction-static`。

---

## API 使用示例

服务启动后提供 OpenAI 兼容的 API，可直接使用 OpenAI SDK 或 curl 调用。

### Python (OpenAI SDK)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:9001/v1",
    api_key="not-needed"
)

response = client.chat.completions.create(
    model="mimo-v2-flash",
    messages=[{"role": "user", "content": "How does AI work?"}],
    max_tokens=2048,
    temperature=0.7
)

print(response.choices[0].message.content)
```

### curl

```bash
curl http://localhost:9001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mimo-v2-flash",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "How does AI work?"}
    ],
    "max_tokens": 2048,
    "temperature": 0.7
  }'
```
