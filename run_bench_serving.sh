#!/bin/bash
# 使用 sglang.bench_serving 标准工具跑 10 轮 benchmark
# 不使用 --disable-ignore-eos，确保 decode 测试生成完整 output_len

OUTDIR="$HOME/mimo_on_b40/results_bench_serving"
MODEL="mimo-v2-flash"
TOKENIZER="$HOME/models/mimo-v2-flash"
BASE_URL="http://localhost:9001"
BACKEND="sglang-oai"
RUNS=${1:-10}

mkdir -p "$OUTDIR"

COMMON="--backend $BACKEND --base-url $BASE_URL --model $MODEL --tokenizer $TOKENIZER --dataset-name random --request-rate 1000 --disable-tqdm"

for i in $(seq 1 $RUNS); do
    echo "========================================"
    echo "  Run $i/$RUNS — $(date)"
    echo "========================================"

    # 1. 4K Prefill (input=4096, output=1, num_prompts=20)
    echo "[1/5] 4K Prefill..."
    conda run -n mimo python3 -m sglang.bench_serving $COMMON \
        --random-input-len 4096 --random-output-len 1 \
        --num-prompts 20 --disable-stream \
        --output-file "$OUTDIR/run${i}_4k_prefill.json" 2>&1 | grep -E "(Input token|Output token|TTFT|TPOT|ITL|Peak)"

    # 2. 4K Decode BS=32 (input=4096, output=1024, concurrency=32)
    echo "[2/5] 4K Decode BS=32..."
    conda run -n mimo python3 -m sglang.bench_serving $COMMON \
        --random-input-len 4096 --random-output-len 1024 \
        --num-prompts 32 --max-concurrency 32 \
        --output-file "$OUTDIR/run${i}_4k_decode_bs32.json" 2>&1 | grep -E "(Input token|Output token|TTFT|TPOT|ITL|Peak)"

    # 3. 16K Prefill (input=14000, output=1, num_prompts=10)
    echo "[3/5] 16K Prefill..."
    conda run -n mimo python3 -m sglang.bench_serving $COMMON \
        --random-input-len 14000 --random-output-len 1 \
        --num-prompts 10 --disable-stream \
        --output-file "$OUTDIR/run${i}_16k_prefill.json" 2>&1 | grep -E "(Input token|Output token|TTFT|TPOT|ITL|Peak)"

    # 4. 16K Decode BS=8 (input=14000, output=1024, concurrency=8)
    echo "[4/5] 16K Decode BS=8..."
    conda run -n mimo python3 -m sglang.bench_serving $COMMON \
        --random-input-len 14000 --random-output-len 1024 \
        --num-prompts 8 --max-concurrency 8 \
        --output-file "$OUTDIR/run${i}_16k_decode_bs8.json" 2>&1 | grep -E "(Input token|Output token|TTFT|TPOT|ITL|Peak)"

    # 5. 16K Decode BS=32 (input=14000, output=1024, concurrency=32)
    echo "[5/5] 16K Decode BS=32..."
    conda run -n mimo python3 -m sglang.bench_serving $COMMON \
        --random-input-len 14000 --random-output-len 1024 \
        --num-prompts 32 --max-concurrency 32 \
        --output-file "$OUTDIR/run${i}_16k_decode_bs32.json" 2>&1 | grep -E "(Input token|Output token|TTFT|TPOT|ITL|Peak)"

    echo ""
done

echo "All $RUNS runs complete. Results in $OUTDIR"
