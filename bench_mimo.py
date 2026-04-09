#!/usr/bin/env python3
"""
MiMo-V2-Flash Benchmark Script
===============================
测试维度与 H200x8 报告对齐：
  1. 4K Prefill  — 纯输入吞吐 (input tok/s), TTFT
  2. 4K Decode   — 输出吞吐 (output tok/s), TTFT, ITL, BS=32
  3. 16K Prefill — 纯输入吞吐 (input tok/s), TTFT
  4. 16K Decode  — 输出吞吐 (output tok/s), TTFT, ITL, BS=8 / BS=32

H200x8 参考数据：
  4K Prefill:     TTFT=293.73ms,  吞吐=49,438 tok/s
  4K Decode BS32: TPOT=16.18ms,   吞吐=1,978 tok/s
  16K Prefill:    TTFT=566.96ms,  吞吐=49,767 tok/s
  16K Decode BS32:TPOT=15.56ms,   吞吐=2,057 tok/s

用法:
  python3 bench_mimo.py [--api-base http://localhost:9001] [--model mimo-v2-flash]
"""

import argparse
import asyncio
import json
import time
import statistics
from dataclasses import dataclass, field
from typing import List, Optional

import aiohttp

# ── H200x8 参考基线 ──────────────────────────────────────────────
H200_BASELINE = {
    "4K Prefill":      {"ttft_ms": 293.73, "throughput": 49438.36, "unit": "input tok/s"},
    "4K Decode BS=32": {"tpot_ms": 16.18,  "throughput": 1978,     "unit": "output tok/s"},
    "16K Prefill":     {"ttft_ms": 566.96, "throughput": 49767.03, "unit": "input tok/s"},
    "16K Decode BS=32":{"tpot_ms": 15.56,  "throughput": 2057.06,  "unit": "output tok/s"},
}


@dataclass
class RequestResult:
    ttft_ms: float = 0.0          # Time to First Token
    total_time_ms: float = 0.0    # 总耗时
    prompt_tokens: int = 0
    completion_tokens: int = 0
    itl_values_ms: List[float] = field(default_factory=list)  # Inter-Token Latencies


@dataclass
class KVCacheSnapshot:
    timestamp: float = 0.0
    dp_rank: int = 0
    num_used_tokens: int = 0
    max_total_num_tokens: int = 0
    token_usage: float = 0.0       # 0.0 ~ 1.0
    kv_cache_gb: float = 0.0
    num_running_reqs: int = 0
    cache_hit_rate: float = 0.0


async def sample_kv_cache(
    session: aiohttp.ClientSession,
    api_base: str,
    interval: float,
    stop_event: asyncio.Event,
) -> List[KVCacheSnapshot]:
    """在后台定期采样 KV Cache 利用率。"""
    snapshots: List[KVCacheSnapshot] = []
    url = f"{api_base}/v1/loads"
    while not stop_event.is_set():
        try:
            async with session.get(url) as resp:
                data = await resp.json()
            for load in data.get("loads", []):
                snap = KVCacheSnapshot(
                    timestamp=time.perf_counter(),
                    dp_rank=load.get("dp_rank", 0),
                    num_used_tokens=load.get("num_used_tokens", 0),
                    max_total_num_tokens=load.get("max_total_num_tokens", 0),
                    token_usage=load.get("token_usage", 0.0),
                    kv_cache_gb=load.get("memory", {}).get("kv_cache_gb", 0.0),
                    num_running_reqs=load.get("num_running_reqs", 0),
                    cache_hit_rate=load.get("cache_hit_rate", 0.0),
                )
                snapshots.append(snap)
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass
    return snapshots


def summarize_kv_cache(snapshots: List[KVCacheSnapshot]) -> dict:
    """汇总 KV Cache 采样数据。"""
    if not snapshots:
        return {}
    usages = [s.token_usage for s in snapshots]
    used_tokens = [s.num_used_tokens for s in snapshots]
    running_reqs = [s.num_running_reqs for s in snapshots]
    return {
        "kv_samples": len(snapshots),
        "kv_cache_gb": snapshots[0].kv_cache_gb,
        "max_total_tokens": snapshots[0].max_total_num_tokens,
        "token_usage_avg": round(statistics.mean(usages), 4),
        "token_usage_max": round(max(usages), 4),
        "token_usage_min": round(min(usages), 4),
        "used_tokens_avg": round(statistics.mean(used_tokens)),
        "used_tokens_max": max(used_tokens),
        "running_reqs_avg": round(statistics.mean(running_reqs), 1),
        "running_reqs_max": max(running_reqs),
    }


def build_prompt(token_count: int) -> str:
    """构建大约 token_count 个 token 的 prompt。
    英文中大约 1 token ≈ 4 字符 / 0.75 个单词。
    用重复短句填充，保证 token 数量接近目标。
    """
    # 每个单元约 10 tokens
    unit = "The quick brown fox jumps over the lazy dog. "
    repeats = max(1, token_count // 10)
    return unit * repeats


async def send_request_streaming(
    session: aiohttp.ClientSession,
    api_base: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> RequestResult:
    """发送 streaming 请求，测量 TTFT 和 ITL。"""
    result = RequestResult()
    url = f"{api_base}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
    }

    t_start = time.perf_counter()
    first_token_time = None
    last_token_time = None
    token_count = 0
    final_usage = None

    async with session.post(url, json=payload) as resp:
        async for line in resp.content:
            line = line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
                # 尝试从最后一个 chunk 获取 usage
                usage = chunk.get("usage")
                if usage and usage.get("completion_tokens"):
                    final_usage = usage
                delta = chunk["choices"][0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    now = time.perf_counter()
                    if first_token_time is None:
                        first_token_time = now
                        result.ttft_ms = (first_token_time - t_start) * 1000
                    else:
                        itl = (now - last_token_time) * 1000
                        result.itl_values_ms.append(itl)
                    last_token_time = now
                    token_count += 1
            except (json.JSONDecodeError, KeyError, IndexError):
                continue

    t_end = time.perf_counter()
    result.total_time_ms = (t_end - t_start) * 1000
    # 优先使用服务器返回的 usage.completion_tokens，更准确
    if final_usage and final_usage.get("completion_tokens"):
        result.completion_tokens = final_usage["completion_tokens"]
    else:
        result.completion_tokens = token_count

    return result


async def send_request_non_streaming(
    session: aiohttp.ClientSession,
    api_base: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> RequestResult:
    """发送非 streaming 请求，测量 TTFT (= 总时间)。"""
    result = RequestResult()
    url = f"{api_base}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }

    t_start = time.perf_counter()
    async with session.post(url, json=payload) as resp:
        body = await resp.json()
    t_end = time.perf_counter()

    result.total_time_ms = (t_end - t_start) * 1000
    result.ttft_ms = result.total_time_ms
    usage = body.get("usage", {})
    result.prompt_tokens = usage.get("prompt_tokens", 0)
    result.completion_tokens = usage.get("completion_tokens", 0)

    return result


# ── Prefill 测试 ────────────────────────────────────────────────
async def bench_prefill(
    api_base: str, model: str, input_len: int, num_requests: int = 10
) -> dict:
    """测试 prefill 吞吐: 发送大 prompt, max_tokens=1, 测量 TTFT。"""
    prompt = build_prompt(input_len)
    connector = aiohttp.TCPConnector(limit=num_requests + 2)
    async with aiohttp.ClientSession(connector=connector) as session:
        # 预热
        await send_request_non_streaming(session, api_base, model, prompt, max_tokens=1)

        # 启动 KV Cache 采样
        stop_event = asyncio.Event()
        kv_task = asyncio.create_task(
            sample_kv_cache(session, api_base, interval=0.05, stop_event=stop_event)
        )

        # 并发发送
        t_start = time.perf_counter()
        tasks = [
            send_request_non_streaming(session, api_base, model, prompt, max_tokens=1)
            for _ in range(num_requests)
        ]
        results = await asyncio.gather(*tasks)
        t_total = time.perf_counter() - t_start

        # 停止采样
        stop_event.set()
        kv_snapshots = await kv_task

    ttft_values = [r.ttft_ms for r in results]
    prompt_tokens_list = [r.prompt_tokens for r in results]
    total_input_tokens = sum(prompt_tokens_list)
    throughput = total_input_tokens / t_total  # input tok/s

    result = {
        "total_requests": num_requests,
        "avg_prompt_tokens": statistics.mean(prompt_tokens_list),
        "total_input_tokens": total_input_tokens,
        "total_time_s": round(t_total, 2),
        "throughput_input_toks": round(throughput, 2),
        "ttft_avg_ms": round(statistics.mean(ttft_values), 2),
        "ttft_median_ms": round(statistics.median(ttft_values), 2),
        "ttft_p99_ms": round(sorted(ttft_values)[int(len(ttft_values) * 0.99)], 2),
    }
    kv_summary = summarize_kv_cache(kv_snapshots)
    if kv_summary:
        result["kv_cache"] = kv_summary
    return result


# ── Decode 测试 ─────────────────────────────────────────────────
async def bench_decode(
    api_base: str,
    model: str,
    input_len: int,
    output_len: int,
    batch_size: int,
) -> dict:
    """测试 decode 吞吐: 并发 batch_size 个请求, 测量输出吞吐和 ITL。"""
    prompt = build_prompt(input_len)
    connector = aiohttp.TCPConnector(limit=batch_size + 2)
    async with aiohttp.ClientSession(connector=connector) as session:
        # 预热
        await send_request_streaming(session, api_base, model, prompt, max_tokens=16)

        # 启动 KV Cache 采样
        stop_event = asyncio.Event()
        kv_task = asyncio.create_task(
            sample_kv_cache(session, api_base, interval=0.5, stop_event=stop_event)
        )

        # 并发发送
        t_start = time.perf_counter()
        tasks = [
            send_request_streaming(session, api_base, model, prompt, max_tokens=output_len)
            for _ in range(batch_size)
        ]
        results = await asyncio.gather(*tasks)
        t_total = time.perf_counter() - t_start

        # 停止采样
        stop_event.set()
        kv_snapshots = await kv_task

    ttft_values = [r.ttft_ms for r in results]
    total_output_tokens = sum(r.completion_tokens for r in results)
    throughput = total_output_tokens / t_total  # output tok/s

    # ITL 统计 (所有请求的 ITL 合并)
    all_itl = []
    for r in results:
        all_itl.extend(r.itl_values_ms)

    itl_stats = {}
    if all_itl:
        all_itl_sorted = sorted(all_itl)
        itl_stats = {
            "itl_avg_ms": round(statistics.mean(all_itl), 2),
            "itl_median_ms": round(statistics.median(all_itl), 2),
            "itl_p99_ms": round(all_itl_sorted[int(len(all_itl_sorted) * 0.99)], 2),
        }

    result = {
        "batch_size": batch_size,
        "total_output_tokens": total_output_tokens,
        "total_time_s": round(t_total, 2),
        "throughput_output_toks": round(throughput, 2),
        "ttft_avg_ms": round(statistics.mean(ttft_values), 2),
        "ttft_median_ms": round(statistics.median(ttft_values), 2),
        **itl_stats,
    }
    kv_summary = summarize_kv_cache(kv_snapshots)
    if kv_summary:
        result["kv_cache"] = kv_summary
    return result


def print_comparison(scenario: str, metric: str, our_value: float, unit: str):
    """打印与 H200 基线的对比。"""
    baseline = H200_BASELINE.get(scenario)
    if not baseline:
        return
    h200_val = baseline.get("throughput") if "throughput" in metric else baseline.get("ttft_ms") or baseline.get("tpot_ms")
    if h200_val and h200_val > 0:
        ratio = our_value / h200_val
        print(f"    vs H200x8: {h200_val:,.2f} {unit} → {ratio:.2f}x")


def print_section(title: str, data: dict, scenario: str):
    """格式化输出一个测试段。"""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    for k, v in data.items():
        if k == "kv_cache":
            print(f"  {'── KV Cache ──':30s}")
            for kk, vv in v.items():
                if "usage" in kk:
                    print(f"    {kk:28s}: {vv:.4f} ({vv*100:.2f}%)")
                else:
                    print(f"    {kk:28s}: {vv}")
        else:
            print(f"  {k:30s}: {v}")

    # 吞吐对比
    tp_key = "throughput_input_toks" if "Prefill" in scenario else "throughput_output_toks"
    if tp_key in data:
        unit = "input tok/s" if "Prefill" in scenario else "output tok/s"
        print_comparison(scenario, "throughput", data[tp_key], unit)


async def main():
    parser = argparse.ArgumentParser(description="MiMo-V2-Flash Benchmark")
    parser.add_argument("--api-base", default="http://localhost:9001", help="API base URL")
    parser.add_argument("--model", default="mimo-v2-flash", help="Model name")
    parser.add_argument("--prefill-requests", type=int, default=10, help="Number of concurrent requests for prefill test")
    parser.add_argument("--output-len", type=int, default=1024, help="Output length for decode tests")
    args = parser.parse_args()

    api_base = args.api_base
    model = args.model

    print("=" * 60)
    print("  MiMo-V2-Flash Benchmark")
    print(f"  API: {api_base}")
    print(f"  Model: {model}")
    print("=" * 60)

    # ── Test 1: 4K Prefill ──
    print("\n[1/5] Running 4K Prefill benchmark...")
    r1 = await bench_prefill(api_base, model, input_len=4000, num_requests=args.prefill_requests)
    print_section("4K Prefill", r1, "4K Prefill")

    # ── Test 2: 4K Decode BS=32 ──
    print("\n[2/5] Running 4K Decode BS=32 benchmark...")
    r2 = await bench_decode(api_base, model, input_len=4000, output_len=args.output_len, batch_size=32)
    print_section("4K Decode BS=32", r2, "4K Decode BS=32")

    # ── Test 3: 16K Prefill ──
    # 使用 14K 输入以留出输出空间 (context_length=16384)
    print("\n[3/5] Running 16K Prefill benchmark...")
    r3 = await bench_prefill(api_base, model, input_len=14000, num_requests=args.prefill_requests)
    print_section("16K Prefill", r3, "16K Prefill")

    # ── Test 4: 16K Decode BS=8 ──
    print("\n[4/5] Running 16K Decode BS=8 benchmark...")
    r4 = await bench_decode(api_base, model, input_len=14000, output_len=args.output_len, batch_size=8)
    print_section("16K Decode BS=8", r4, "16K Decode BS=8")

    # ── Test 5: 16K Decode BS=32 ──
    print("\n[5/5] Running 16K Decode BS=32 benchmark...")
    r5 = await bench_decode(api_base, model, input_len=14000, output_len=args.output_len, batch_size=32)
    print_section("16K Decode BS=32", r5, "16K Decode BS=32")

    # ── 汇总对比 ──
    print("\n")
    print("=" * 80)
    print("  Summary: RTX PRO 6000 Blackwell x8  vs  H200 x8")
    print("=" * 80)
    print(f"  {'Scenario':<22} {'Metric':<14} {'This VM':>14} {'H200x8':>14} {'Ratio':>10}")
    print(f"  {'-'*22} {'-'*14} {'-'*14} {'-'*14} {'-'*10}")

    rows = [
        ("4K Prefill",      "Throughput",  f"{r1['throughput_input_toks']:,.0f}",  "49,438",  r1['throughput_input_toks'] / 49438.36),
        ("4K Prefill",      "TTFT (ms)",   f"{r1['ttft_median_ms']:,.2f}",         "293.73",  293.73 / r1['ttft_median_ms'] if r1['ttft_median_ms'] > 0 else 0),
        ("4K Decode BS=32", "Throughput",  f"{r2['throughput_output_toks']:,.0f}", "1,978",   r2['throughput_output_toks'] / 1978),
        ("4K Decode BS=32", "ITL (ms)",    f"{r2.get('itl_median_ms', 'N/A')}",   "16.18",   16.18 / r2['itl_median_ms'] if r2.get('itl_median_ms', 0) > 0 else 0),
        ("16K Prefill",     "Throughput",  f"{r3['throughput_input_toks']:,.0f}",  "49,767",  r3['throughput_input_toks'] / 49767.03),
        ("16K Prefill",     "TTFT (ms)",   f"{r3['ttft_median_ms']:,.2f}",         "566.96",  566.96 / r3['ttft_median_ms'] if r3['ttft_median_ms'] > 0 else 0),
        ("16K Decode BS=32","Throughput",  f"{r5['throughput_output_toks']:,.0f}", "2,057",   r5['throughput_output_toks'] / 2057.06),
        ("16K Decode BS=32","ITL (ms)",    f"{r5.get('itl_median_ms', 'N/A')}",   "15.56",   15.56 / r5['itl_median_ms'] if r5.get('itl_median_ms', 0) > 0 else 0),
    ]

    for scenario, metric, ours, h200, ratio in rows:
        ratio_str = f"{ratio:.2f}x"
        # 吞吐越高越好, 延迟越低越好
        if "Throughput" in metric:
            indicator = "+" if ratio >= 1 else "-"
        else:
            indicator = "+" if ratio >= 1 else "-"
        print(f"  {scenario:<22} {metric:<14} {ours:>14} {h200:>14} {ratio_str:>8} {indicator}")

    print(f"\n  Note: Ratio > 1.0x = this VM is better; < 1.0x = H200 is better")
    print(f"  (For throughput: higher is better; for latency: ratio shows H200/this)")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(main())
