#!/bin/bash
# MiMo-V2-Flash Benchmark Runner
# Runs both KV-cache-monitored and multi-run benchmarks, then parses results.
#
# Usage:
#   bash run_benchmark.sh              # 5 runs (default)
#   bash run_benchmark.sh 10           # 10 runs
#   bash run_benchmark.sh 3 --kv-only  # KV monitoring run only, skip multi-run
#   bash run_benchmark.sh 5 --no-kv    # Multi-run only, skip KV monitoring

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNS="${1:-5}"
MODE="${2:-all}"  # all | --kv-only | --no-kv

MODEL="mimo-v2-flash"
TOKENIZER="$HOME/models/mimo-v2-flash"
BASE_URL="http://localhost:9001"
KV_OUTDIR="$SCRIPT_DIR/results_kv"
BENCH_OUTDIR="$SCRIPT_DIR/results_bench_serving"

COMMON="--backend sglang-oai --base-url $BASE_URL --model $MODEL --tokenizer $TOKENIZER --dataset-name random --request-rate 1000 --disable-tqdm"

# ─── Helpers ────────────────────────────────────────────────────────────────────
log()  { echo -e "\n\033[1;32m[$(date '+%H:%M:%S')] $1\033[0m"; }
err()  { echo -e "\033[1;31m[ERROR] $1\033[0m" >&2; exit 1; }

# ─── Pre-flight ─────────────────────────────────────────────────────────────────
log "Pre-flight checks"
curl -s "$BASE_URL/health" > /dev/null 2>&1 || err "Server not reachable at $BASE_URL. Start it first."
echo "  Server OK at $BASE_URL"

if [ ! -f "$TOKENIZER/tokenizer.json" ]; then
    err "Tokenizer not found at $TOKENIZER"
fi
echo "  Tokenizer OK"
echo "  Mode: $MODE | Runs: $RUNS"

# ─── Scenarios ──────────────────────────────────────────────────────────────────
# Each scenario: name, extra args
SCENARIOS=(
    "4k_prefill|--random-input-len 4096 --random-output-len 1 --num-prompts 20 --disable-stream"
    "4k_decode_bs32|--random-input-len 4096 --random-output-len 1024 --num-prompts 32 --max-concurrency 32"
    "16k_prefill|--random-input-len 14000 --random-output-len 1 --num-prompts 10 --disable-stream"
    "16k_decode_bs8|--random-input-len 14000 --random-output-len 1024 --num-prompts 8 --max-concurrency 8"
    "16k_decode_bs32|--random-input-len 14000 --random-output-len 1024 --num-prompts 32 --max-concurrency 32"
)

# ─── KV Cache Sampling Function ────────────────────────────────────────────────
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

summarize_kv() {
    local csvfile="$1"
    python3 -c "
import csv, statistics
rows = []
with open('$csvfile') as f:
    reader = csv.DictReader(f)
    for r in reader:
        try:
            rows.append({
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
    active = [r for r in rows if r['running'] > 0]
    print(f'  KV Cache Summary ({len(rows)} samples, {len(active)} active):')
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
        usages = [r['usage'] for r in rows]
        print(f'    Usage (all):         avg={statistics.mean(usages)*100:.2f}%  max={max(usages)*100:.2f}%')
"
}

# ═══════════════════════════════════════════════════════════════════════════════
#  Part 1: KV Cache Monitoring Run (single pass)
# ═══════════════════════════════════════════════════════════════════════════════
if [ "$MODE" != "--no-kv" ]; then
    log "Part 1: Benchmark with KV Cache Monitoring (single pass)"
    mkdir -p "$KV_OUTDIR"

    for entry in "${SCENARIOS[@]}"; do
        IFS='|' read -r name args <<< "$entry"
        echo ""
        log "  [$name]"

        # Start KV cache sampling in background
        sample_kv "$KV_OUTDIR/${name}_kv.csv" 0.3 &
        kv_pid=$!

        # Run benchmark
        python3 -m sglang.bench_serving $COMMON $args \
            --output-file "$KV_OUTDIR/${name}_bench.json" 2>&1 | \
            grep -E "(Input token|Output token|TTFT|TPOT|ITL|Peak|Concurrency)"

        # Stop sampling and summarize
        kill $kv_pid 2>/dev/null; wait $kv_pid 2>/dev/null || true
        summarize_kv "$KV_OUTDIR/${name}_kv.csv"
    done

    log "KV monitoring results saved to $KV_OUTDIR"
fi

# ═══════════════════════════════════════════════════════════════════════════════
#  Part 2: Multi-Run Benchmark (N iterations)
# ═══════════════════════════════════════════════════════════════════════════════
if [ "$MODE" != "--kv-only" ]; then
    log "Part 2: Multi-run benchmark ($RUNS iterations)"
    mkdir -p "$BENCH_OUTDIR"

    for i in $(seq 1 "$RUNS"); do
        echo ""
        log "Run $i/$RUNS"

        step=1
        for entry in "${SCENARIOS[@]}"; do
            IFS='|' read -r name args <<< "$entry"
            echo "  [$step/5] $name"

            python3 -m sglang.bench_serving $COMMON $args \
                --output-file "$BENCH_OUTDIR/run${i}_${name}.json" 2>&1 | \
                grep -E "(Input token|Output token|TTFT|TPOT|ITL|Peak)"

            step=$((step + 1))
        done
    done

    log "Multi-run results saved to $BENCH_OUTDIR"
fi

# ═══════════════════════════════════════════════════════════════════════════════
#  Part 3: Parse & Aggregate
# ═══════════════════════════════════════════════════════════════════════════════
if [ "$MODE" != "--kv-only" ]; then
    log "Part 3: Parsing multi-run results"
    python3 "$SCRIPT_DIR/parse_bench_serving.py"
fi

log "Benchmark complete!"
echo ""
echo "  Results:"
[ "$MODE" != "--no-kv" ]   && echo "    KV cache data:  $KV_OUTDIR/"
[ "$MODE" != "--kv-only" ] && echo "    Multi-run data: $BENCH_OUTDIR/"
[ "$MODE" != "--kv-only" ] && echo "    Aggregate:      $BENCH_OUTDIR/aggregate.json"
echo ""
