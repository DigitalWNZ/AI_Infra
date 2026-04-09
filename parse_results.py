#!/usr/bin/env python3
"""Parse 100 benchmark runs and produce aggregate statistics."""

import re
import statistics
import os
import json

RESULTS_DIR = "/home/wangez/mimo_on_b40/results"

# Metrics to extract per scenario
SCENARIOS = {
    "4K Prefill": {
        "throughput_input_toks": [],
        "ttft_avg_ms": [],
        "ttft_median_ms": [],
        "ttft_p99_ms": [],
        "token_usage_avg": [],
        "token_usage_max": [],
        "used_tokens_max": [],
    },
    "4K Decode BS=32": {
        "throughput_output_toks": [],
        "total_output_tokens": [],
        "ttft_avg_ms": [],
        "ttft_median_ms": [],
        "itl_avg_ms": [],
        "itl_median_ms": [],
        "itl_p99_ms": [],
        "token_usage_avg": [],
        "token_usage_max": [],
        "used_tokens_max": [],
    },
    "16K Prefill": {
        "throughput_input_toks": [],
        "ttft_avg_ms": [],
        "ttft_median_ms": [],
        "ttft_p99_ms": [],
        "token_usage_avg": [],
        "token_usage_max": [],
        "used_tokens_max": [],
    },
    "16K Decode BS=8": {
        "throughput_output_toks": [],
        "total_output_tokens": [],
        "ttft_avg_ms": [],
        "ttft_median_ms": [],
        "itl_avg_ms": [],
        "itl_median_ms": [],
        "itl_p99_ms": [],
        "token_usage_avg": [],
        "token_usage_max": [],
        "used_tokens_max": [],
    },
    "16K Decode BS=32": {
        "throughput_output_toks": [],
        "total_output_tokens": [],
        "ttft_avg_ms": [],
        "ttft_median_ms": [],
        "itl_avg_ms": [],
        "itl_median_ms": [],
        "itl_p99_ms": [],
        "token_usage_avg": [],
        "token_usage_max": [],
        "used_tokens_max": [],
    },
}

# Parse each run file
for i in range(1, 10001):
    path = os.path.join(RESULTS_DIR, f"run_{i}.txt")
    if not os.path.exists(path):
        continue
    with open(path) as f:
        content = f.read()

    # Split by scenario headers
    sections = re.split(r"={60}\n  (.+?)\n={60}", content)
    # sections: [preamble, title1, body1, title2, body2, ...]
    for j in range(1, len(sections) - 1, 2):
        title = sections[j].strip()
        body = sections[j + 1]
        if title not in SCENARIOS:
            continue
        for metric in SCENARIOS[title]:
            match = re.search(rf"{metric}\s*:\s*([\d.]+)", body)
            if match:
                SCENARIOS[title][metric].append(float(match.group(1)))

# Print aggregate stats
H200_BASELINE = {
    "4K Prefill":       {"throughput": 49438.36, "ttft_ms": 293.73},
    "4K Decode BS=32":  {"throughput": 1978,     "itl_ms": 16.18},
    "16K Prefill":      {"throughput": 49767.03, "ttft_ms": 566.96},
    "16K Decode BS=8":  {"throughput": None,     "itl_ms": None},
    "16K Decode BS=32": {"throughput": 2057.06,  "itl_ms": 15.56},
}

def pct(vals, p):
    s = sorted(vals)
    idx = int(len(s) * p / 100)
    idx = min(idx, len(s) - 1)
    return s[idx]

# Count actual runs
num_runs = sum(1 for s in next(iter(SCENARIOS.values())).values() if s)
num_runs = len(next(v for v in next(iter(SCENARIOS.values())).values() if v))

print("=" * 100)
print(f"  MiMo-V2-Flash Benchmark — Aggregated Results over {num_runs} runs")
print(f"  Hardware: 8x NVIDIA RTX PRO 6000 Blackwell Server Edition (96GB)")
print("=" * 100)

for scenario, metrics in SCENARIOS.items():
    print(f"\n{'─' * 100}")
    print(f"  {scenario}")
    print(f"{'─' * 100}")
    print(f"  {'Metric':<30} {'N':>5} {'Mean':>12} {'Median':>12} {'StdDev':>12} {'Min':>12} {'Max':>12} {'P5':>12} {'P95':>12}")
    print(f"  {'-'*30} {'-'*5} {'-'*12} {'-'*12} {'-'*12} {'-'*12} {'-'*12} {'-'*12} {'-'*12}")

    for metric, vals in metrics.items():
        if not vals:
            continue
        n = len(vals)
        avg = statistics.mean(vals)
        med = statistics.median(vals)
        sd = statistics.stdev(vals) if n > 1 else 0
        mn = min(vals)
        mx = max(vals)
        p5 = pct(vals, 5)
        p95 = pct(vals, 95)
        print(f"  {metric:<30} {n:>5} {avg:>12.2f} {med:>12.2f} {sd:>12.2f} {mn:>12.2f} {mx:>12.2f} {p5:>12.2f} {p95:>12.2f}")

# Summary comparison table
print(f"\n\n{'=' * 100}")
print(f"  Summary Comparison: RTX PRO 6000 B40 x8  vs  H200 x8  (100-run averages)")
print(f"{'=' * 100}")
print(f"  {'Scenario':<22} {'Metric':<20} {'Mean':>12} {'Median':>12} {'StdDev':>10} {'H200x8':>12} {'Ratio':>8}")
print(f"  {'-'*22} {'-'*20} {'-'*12} {'-'*12} {'-'*10} {'-'*12} {'-'*8}")

comparison_rows = [
    ("4K Prefill", "throughput_input_toks", "Throughput (tok/s)", 49438.36),
    ("4K Prefill", "ttft_median_ms", "TTFT median (ms)", 293.73),
    ("4K Decode BS=32", "throughput_output_toks", "Throughput (tok/s)", 1978),
    ("4K Decode BS=32", "itl_median_ms", "ITL median (ms)", 16.18),
    ("16K Prefill", "throughput_input_toks", "Throughput (tok/s)", 49767.03),
    ("16K Prefill", "ttft_median_ms", "TTFT median (ms)", 566.96),
    ("16K Decode BS=8", "throughput_output_toks", "Throughput (tok/s)", None),
    ("16K Decode BS=8", "itl_median_ms", "ITL median (ms)", None),
    ("16K Decode BS=32", "throughput_output_toks", "Throughput (tok/s)", 2057.06),
    ("16K Decode BS=32", "itl_median_ms", "ITL median (ms)", 15.56),
]

for scenario, metric_key, label, h200_val in comparison_rows:
    vals = SCENARIOS[scenario][metric_key]
    if not vals:
        continue
    avg = statistics.mean(vals)
    med = statistics.median(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0
    if h200_val and h200_val > 0:
        if "throughput" in metric_key.lower():
            ratio = avg / h200_val
        else:
            ratio = h200_val / avg  # lower latency = better
        h200_str = f"{h200_val:,.2f}"
        ratio_str = f"{ratio:.2f}x"
    else:
        h200_str = "N/A"
        ratio_str = "N/A"
    print(f"  {scenario:<22} {label:<20} {avg:>12.2f} {med:>12.2f} {sd:>10.2f} {h200_str:>12} {ratio_str:>8}")

print(f"\n  Ratio > 1.0x = this VM is better; < 1.0x = H200 is better")
print(f"  Throughput: higher=better (ratio=ours/H200). Latency: lower=better (ratio=H200/ours).")
print("=" * 100)

# KV Cache summary
print(f"\n\n{'=' * 100}")
print(f"  KV Cache Utilization Summary ({num_runs}-run averages)")
print(f"{'=' * 100}")
print(f"  {'Scenario':<22} {'Avg Usage %':>12} {'Max Usage %':>12} {'Max Used Tokens':>16} {'KV Cache Cap.':>14}")
print(f"  {'-'*22} {'-'*12} {'-'*12} {'-'*16} {'-'*14}")
for scenario, metrics in SCENARIOS.items():
    usage_avg = metrics.get("token_usage_avg", [])
    usage_max = metrics.get("token_usage_max", [])
    used_max = metrics.get("used_tokens_max", [])
    if not usage_avg:
        continue
    avg_u = statistics.mean(usage_avg) * 100
    max_u = statistics.mean(usage_max) * 100
    max_t = int(statistics.mean(used_max)) if used_max else 0
    cap = 1063527  # from server info
    print(f"  {scenario:<22} {avg_u:>11.2f}% {max_u:>11.2f}% {max_t:>16,} {cap:>14,}")
print("=" * 100)

# Also dump raw data to JSON for further analysis
raw = {}
for scenario, metrics in SCENARIOS.items():
    raw[scenario] = {k: v for k, v in metrics.items() if v}
with open(os.path.join(RESULTS_DIR, "aggregate.json"), "w") as f:
    json.dump(raw, f, indent=2)
print(f"\n  Raw data saved to {RESULTS_DIR}/aggregate.json")
