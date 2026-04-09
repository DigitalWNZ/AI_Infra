#!/usr/bin/env python3
"""Parse sglang.bench_serving JSON results and produce aggregate statistics."""

import json
import os
import statistics
import glob

RESULTS_DIR = os.path.expanduser("~/mimo_on_b40/results_bench_serving")

SCENARIOS = {
    "4k_prefill":      "4K Prefill",
    "4k_decode_bs32":  "4K Decode BS=32",
    "16k_prefill":     "16K Prefill",
    "16k_decode_bs8":  "16K Decode BS=8",
    "16k_decode_bs32": "16K Decode BS=32",
}

METRICS = [
    ("input_throughput", "Input Throughput (tok/s)"),
    ("output_throughput", "Output Throughput (tok/s)"),
    ("peak_output_throughput", "Peak Output Throughput (tok/s)"),
    ("median_ttft_ms", "Median TTFT (ms)"),
    ("p99_ttft_ms", "P99 TTFT (ms)"),
    ("median_itl_ms", "Median ITL (ms)"),
    ("p99_itl_ms", "P99 ITL (ms)"),
    ("median_tpot_ms", "Median TPOT (ms)"),
    ("mean_e2e_latency_ms", "Mean E2E Latency (ms)"),
]

H200_BASELINE = {
    "4K Prefill":      {"input_throughput": 49438.36, "median_ttft_ms": 293.73},
    "4K Decode BS=32": {"output_throughput": 1978, "median_itl_ms": 16.18, "median_tpot_ms": 16.18},
    "16K Prefill":     {"input_throughput": 49767.03, "median_ttft_ms": 566.96},
    "16K Decode BS=32":{"output_throughput": 2057.06, "median_itl_ms": 15.56, "median_tpot_ms": 15.56},
}

# Collect data
data = {}
for key, label in SCENARIOS.items():
    data[label] = {}
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, f"run*_{key}.json")))
    for fpath in files:
        with open(fpath) as f:
            result = json.load(f)
        for metric_key, _ in METRICS:
            val = result.get(metric_key)
            if val is not None:
                data[label].setdefault(metric_key, []).append(val)

num_runs = 0
for label in data:
    for vals in data[label].values():
        num_runs = max(num_runs, len(vals))

# Print detailed stats
print("=" * 110)
print(f"  MiMo-V2-Flash Benchmark (sglang.bench_serving) — {num_runs} runs")
print(f"  Hardware: 8x NVIDIA RTX PRO 6000 Blackwell SE (96GB)")
print("=" * 110)

for label in SCENARIOS.values():
    metrics = data.get(label, {})
    if not metrics:
        continue
    print(f"\n{'─' * 110}")
    print(f"  {label}")
    print(f"{'─' * 110}")
    print(f"  {'Metric':<35} {'N':>4} {'Mean':>12} {'Median':>12} {'StdDev':>10} {'Min':>12} {'Max':>12}")
    print(f"  {'-'*35} {'-'*4} {'-'*12} {'-'*12} {'-'*10} {'-'*12} {'-'*12}")
    for metric_key, metric_label in METRICS:
        vals = metrics.get(metric_key, [])
        if not vals:
            continue
        n = len(vals)
        avg = statistics.mean(vals)
        med = statistics.median(vals)
        sd = statistics.stdev(vals) if n > 1 else 0
        print(f"  {metric_label:<35} {n:>4} {avg:>12.2f} {med:>12.2f} {sd:>10.2f} {min(vals):>12.2f} {max(vals):>12.2f}")

# Summary comparison
print(f"\n\n{'=' * 110}")
print(f"  Summary: RTX PRO 6000 B40 x8  vs  H200 x8  ({num_runs}-run averages)")
print(f"{'=' * 110}")
print(f"  {'Scenario':<22} {'Metric':<28} {'Mean':>12} {'StdDev':>10} {'H200x8':>12} {'Ratio':>8}")
print(f"  {'-'*22} {'-'*28} {'-'*12} {'-'*10} {'-'*12} {'-'*8}")

comparison = [
    ("4K Prefill",      "input_throughput",  "Input Throughput (tok/s)"),
    ("4K Prefill",      "median_ttft_ms",    "Median TTFT (ms)"),
    ("4K Decode BS=32", "output_throughput",  "Output Throughput (tok/s)"),
    ("4K Decode BS=32", "median_itl_ms",     "Median ITL (ms)"),
    ("4K Decode BS=32", "median_tpot_ms",    "Median TPOT (ms)"),
    ("16K Prefill",     "input_throughput",   "Input Throughput (tok/s)"),
    ("16K Prefill",     "median_ttft_ms",     "Median TTFT (ms)"),
    ("16K Decode BS=8", "output_throughput",  "Output Throughput (tok/s)"),
    ("16K Decode BS=8", "median_itl_ms",      "Median ITL (ms)"),
    ("16K Decode BS=32","output_throughput",  "Output Throughput (tok/s)"),
    ("16K Decode BS=32","median_itl_ms",      "Median ITL (ms)"),
    ("16K Decode BS=32","median_tpot_ms",     "Median TPOT (ms)"),
]

for scenario, metric_key, label in comparison:
    vals = data.get(scenario, {}).get(metric_key, [])
    if not vals:
        continue
    avg = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0
    h200_val = H200_BASELINE.get(scenario, {}).get(metric_key)
    if h200_val:
        if "throughput" in metric_key:
            ratio = avg / h200_val
        else:
            ratio = h200_val / avg  # lower latency = better
        h200_str = f"{h200_val:,.2f}"
        ratio_str = f"{ratio:.2f}x"
    else:
        h200_str = "N/A"
        ratio_str = "N/A"
    print(f"  {scenario:<22} {label:<28} {avg:>12.2f} {sd:>10.2f} {h200_str:>12} {ratio_str:>8}")

print(f"\n  Ratio > 1.0 = B40 better | Throughput: higher=better | Latency: lower=better")
print("=" * 110)

# Save aggregate
agg = {}
for label, metrics in data.items():
    agg[label] = {k: v for k, v in metrics.items() if v}
with open(os.path.join(RESULTS_DIR, "aggregate.json"), "w") as f:
    json.dump(agg, f, indent=2)
print(f"\n  Raw data: {RESULTS_DIR}/aggregate.json")
