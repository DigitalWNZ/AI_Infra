#!/bin/bash
# Run each bench_serving scenario with concurrent KV cache sampling

MODEL="mimo-v2-flash"
TOKENIZER="$HOME/models/mimo-v2-flash"
BASE_URL="http://localhost:9001"
OUTDIR="$HOME/mimo_on_b40/results_kv"
mkdir -p "$OUTDIR"

COMMON="--backend sglang-oai --base-url $BASE_URL --model $MODEL --tokenizer $TOKENIZER --dataset-name random --request-rate 1000 --disable-tqdm"

sample_kv() {
    local outfile="$1"
    local interval="$2"
    echo "timestamp,dp_rank,num_running_reqs,num_used_tokens,max_total_num_tokens,token_usage,kv_cache_gb" > "$outfile"
    while true; do
        local ts=$(date +%s.%N)
        curl -s "$BASE_URL/v1/loads" 2>/dev/null | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    ts = '$ts'
    for load in d.get('loads', []):
        r = load.get('dp_rank', 0)
        run = load.get('num_running_reqs', 0)
        used = load.get('num_used_tokens', 0)
        cap = load.get('max_total_num_tokens', 0)
        usage = load.get('token_usage', 0)
        kv_gb = load.get('memory', {}).get('kv_cache_gb', 0)
        print(f'{ts},{r},{run},{used},{cap},{usage},{kv_gb}')
except: pass
" >> "$outfile"
        sleep "$interval"
    done
}

run_scenario() {
    local name="$1"
    shift
    echo "=== $name ==="

    # Start KV cache sampling
    sample_kv "$OUTDIR/${name}_kv.csv" 0.3 &
    local kv_pid=$!

    # Run benchmark
    conda run -n mimo python3 -m sglang.bench_serving $COMMON "$@" \
        --output-file "$OUTDIR/${name}_bench.json" 2>&1 | \
        grep -E "(Input token|Output token|TTFT|TPOT|ITL|Peak|Concurrency)"

    # Stop sampling
    kill $kv_pid 2>/dev/null
    wait $kv_pid 2>/dev/null

    # Summarize KV cache
    python3 -c "
import csv, statistics
rows = []
with open('$OUTDIR/${name}_kv.csv') as f:
    reader = csv.DictReader(f)
    for r in reader:
        try:
            rows.append({
                'dp_rank': int(r['dp_rank']),
                'running': int(r['num_running_reqs']),
                'used': int(r['num_used_tokens']),
                'cap': int(r['max_total_num_tokens']),
                'usage': float(r['token_usage']),
                'kv_gb': float(r['kv_cache_gb']),
            })
        except: pass

if not rows:
    print('  No KV cache samples collected')
else:
    # Filter out idle samples
    active = [r for r in rows if r['running'] > 0]
    all_rows = rows
    print(f'  KV Cache Summary ({len(all_rows)} samples, {len(active)} active):')
    print(f'    KV Cache Size:       {rows[0][\"kv_gb\"]:.1f} GB per DP rank')
    print(f'    Token Capacity:      {rows[0][\"cap\"]:,} per DP rank')
    if active:
        usages = [r['usage'] for r in active]
        used_tokens = [r['used'] for r in active]
        running = [r['running'] for r in active]
        print(f'    Usage (active):      avg={statistics.mean(usages)*100:.2f}%  max={max(usages)*100:.2f}%')
        print(f'    Used Tokens (active): avg={int(statistics.mean(used_tokens)):,}  max={max(used_tokens):,}')
        print(f'    Running Reqs:        avg={statistics.mean(running):.1f}  max={max(running)}')
    else:
        usages = [r['usage'] for r in all_rows]
        print(f'    Usage (all):         avg={statistics.mean(usages)*100:.2f}%  max={max(usages)*100:.2f}%')
"
    echo ""
}

echo "=============================================="
echo "  Benchmark with KV Cache Monitoring"
echo "=============================================="
echo ""

run_scenario "4k_prefill" \
    --random-input-len 4096 --random-output-len 1 \
    --num-prompts 20 --disable-stream

run_scenario "4k_decode_bs32" \
    --random-input-len 4096 --random-output-len 1024 \
    --num-prompts 32 --max-concurrency 32

run_scenario "16k_prefill" \
    --random-input-len 14000 --random-output-len 1 \
    --num-prompts 10 --disable-stream

run_scenario "16k_decode_bs8" \
    --random-input-len 14000 --random-output-len 1024 \
    --num-prompts 8 --max-concurrency 8

run_scenario "16k_decode_bs32" \
    --random-input-len 14000 --random-output-len 1024 \
    --num-prompts 32 --max-concurrency 32

echo "Done. Results in $OUTDIR"
