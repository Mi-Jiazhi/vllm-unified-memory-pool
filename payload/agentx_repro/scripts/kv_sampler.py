#!/usr/bin/env python3
"""Sample KV-cache and GPU state from both halves of the disaggregated pair.

Why this script exists: EvalScope collects no server-side memory information at
all, and vLLM's /metrics endpoint publishes the KV cache *occupancy ratio*
(`vllm:kv_cache_usage_perc`, a 0-1 fraction) but never a byte count. To report
absolute KV memory we combine two sources:

  absolute KV bytes in use  =  pool bytes per GPU  x  occupancy ratio

The pool size is a startup-time constant printed once per worker
("Available KV cache memory: N GiB"), so it is read from the service log by the
summarising step, not from here. This sampler records the ratio over time, plus
nvidia-smi totals so the ratio can be cross-checked against reality.

Every record carries both a wall-clock stamp and a monotonic stamp. The
monotonic clock is the one that lines up with the timings EvalScope reports,
because its perf counter and this clock share the same origin on Linux.
"""

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

# Only these series are kept; everything else in /metrics is noise for this run.
WANTED_PREFIXES = (
    'vllm:kv_cache_usage_perc',
    'vllm:prefix_cache_queries',
    'vllm:prefix_cache_hits',
    'vllm:external_prefix_cache_queries',
    'vllm:external_prefix_cache_hits',
    'vllm:num_requests_running',
    'vllm:num_requests_waiting',
    'vllm:gpu_cache_usage_perc',
    'vllm:nixl_',
    # Preemption evidence. Earlier runs reported "n/a" for preemptions purely
    # because these series were never scraped, not because none happened.
    # num_preemptions_total counts evictions; waiting_by_reason{reason="capacity"}
    # separates "queued because the pool is full" from ordinary queueing.
    'vllm:num_preemptions',
    'vllm:request_num_preemptions',
    'vllm:num_requests_waiting_by_reason',
    # Mooncake store traffic (lookup / load / export); histogram buckets skipped.
    'vllm:mooncake_store_operation_time_seconds_sum',
    'vllm:mooncake_store_operation_time_seconds_count',
    'vllm:mooncake_store_operation_total',
    'vllm:mooncake_store_operation_keys_total',
    'vllm:mooncake_store_operation_bytes_total',
    'vllm:mooncake_store_operation_failed_keys_total',
)

# Build an opener that ignores the outbound HTTP proxy: the loopback addresses
# below must never be sent to star-proxy, otherwise every scrape fails.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def scrape(port: int, timeout: float) -> dict[str, float]:
    """Return the wanted counters from one instance's /metrics endpoint."""
    try:
        with OPENER.open(f'http://127.0.0.1:{port}/metrics', timeout=timeout) as resp:
            body = resp.read().decode('utf-8', 'replace')
    except (urllib.error.URLError, TimeoutError, OSError):
        return {}

    out: dict[str, float] = {}
    for line in body.splitlines():
        if line.startswith('#') or not line.startswith(WANTED_PREFIXES):
            continue
        name, _, value = line.rpartition(' ')
        try:
            out[name.strip()] = float(value)
        except ValueError:
            continue
    return out


def gpu_state() -> list[dict[str, float]]:
    """Return per-GPU memory and utilisation as reported by the driver."""
    try:
        raw = subprocess.run(
            [
                'nvidia-smi',
                '--query-gpu=index,memory.used,memory.total,utilization.gpu',
                '--format=csv,noheader,nounits',
            ],
            capture_output=True,
            text=True,
            timeout=8,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []

    gpus = []
    for line in raw.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) != 4:
            continue
        gpus.append(
            {
                'index': int(parts[0]),
                'mem_used_mib': float(parts[1]),
                'mem_total_mib': float(parts[2]),
                'util_pct': float(parts[3]),
            }
        )
    return gpus


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--prefill-port', type=int, default=8100)
    parser.add_argument('--decode-port', type=int, default=8200)
    parser.add_argument('--interval', type=float, default=1.0)
    parser.add_argument('--duration', type=float, default=7200.0)
    parser.add_argument('--scrape-timeout', type=float, default=3.0)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    deadline = time.monotonic() + args.duration
    with open(args.output, 'w', buffering=1) as sink:
        while time.monotonic() < deadline:
            tick = time.monotonic()
            record: dict[str, Any] = {
                'wall': time.time(),
                'mono': tick,
                'prefill': scrape(args.prefill_port, args.scrape_timeout),
                'decode': scrape(args.decode_port, args.scrape_timeout),
                'gpus': gpu_state(),
            }
            sink.write(json.dumps(record, ensure_ascii=False) + '\n')

            # Keep a steady cadence even when a scrape was slow.
            sleep_for = args.interval - (time.monotonic() - tick)
            if sleep_for > 0:
                time.sleep(sleep_for)


if __name__ == '__main__':
    main()
