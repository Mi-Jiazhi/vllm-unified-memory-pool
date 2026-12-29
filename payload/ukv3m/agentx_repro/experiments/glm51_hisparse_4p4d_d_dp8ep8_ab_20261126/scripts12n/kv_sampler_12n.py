#!/usr/bin/env python3
"""1 Hz sampler of every P / D instance's /metrics and every host's GPUs.

Multi-instance form of scripts4n/kv_sampler.py. Each record holds
``inst`` (instance name -> wanted series), ``prefill`` / ``decode`` (the series
summed over that role's instances; ratios such as kv_cache_usage_perc are sums,
divide by the instance count) and ``gpus`` (host IP -> per-GPU rows).
"""

import argparse
import json
import shlex
import time
from typing import Any

import kv_sampler
from kv_sampler import RemoteGpus, gpu_state, scrape

# Per-request phase histograms (sum / count only): where requests wait, P or D.
kv_sampler.WANTED_PREFIXES += tuple(
    f'vllm:{name}_seconds_{part}'
    for name in ('request_queue_time', 'request_prefill_time', 'request_decode_time',
                 'request_inference_time', 'time_to_first_token', 'e2e_request_latency')
    for part in ('sum', 'count')
) + (
    # source="local_compute" on D is local recompute (main only; absent elsewhere).
    'vllm:prompt_tokens_by_source',
    'vllm:generation_tokens',
    # Speculative decoding: drafts (verify steps), draft / accepted tokens, per position.
    'vllm:spec_decode',
    # HiSparse D: hot-buffer hits / misses and host -> GPU bytes (sampled every
    # 2000 worker steps), host pool usage, page transfers in flight.
    'vllm:hisparse_cache_', 'vllm:hisparse_host_to_device_bytes', 'vllm:hisparse_host_cache_usage_perc',
    'vllm:hisparse_pending_page_transfers',
)


def _sum(series: list[dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for one in series:
        for key, value in one.items():
            out[key] = out.get(key, 0.0) + value
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--instance', action='append', required=True,
                        help='NAME=ROLE@HOST:PORT, ROLE prefill|decode (repeatable)')
    parser.add_argument('--local-ip', required=True)
    parser.add_argument('--remote-gpu-ssh', action='append', default=[],
                        help='IP=ssh command prefix of another host (repeatable)')
    parser.add_argument('--interval', type=float, default=1.0)
    parser.add_argument('--duration', type=float, default=7200.0)
    parser.add_argument('--scrape-timeout', type=float, default=3.0)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    instances = []
    for spec in args.instance:
        name, rest = spec.split('=', 1)
        role, address = rest.split('@', 1)
        host, port = address.rsplit(':', 1)
        instances.append((name, role, host, int(port)))
    remotes = {}
    for spec in args.remote_gpu_ssh:
        ip, ssh = spec.split('=', 1)
        remotes[ip] = RemoteGpus(shlex.split(ssh))
    deadline = time.monotonic() + args.duration
    with open(args.output, 'w', buffering=1) as sink:
        while time.monotonic() < deadline:
            tick = time.monotonic()
            inst = {name: scrape(host, port, args.scrape_timeout) for name, _, host, port in instances}
            record: dict[str, Any] = {'wall': time.time(), 'mono': tick, 'inst': inst}
            for role in ('prefill', 'decode'):
                scraped = [inst[name] for name, r, _, _ in instances if r == role]
                # An instance that missed this scrape would understate the sum.
                record[role] = _sum(scraped) if all(scraped) else {}
            record['gpus'] = {args.local_ip: gpu_state(), **{ip: r.poll() for ip, r in remotes.items()}}
            sink.write(json.dumps(record, ensure_ascii=False) + '\n')
            sleep_for = args.interval - (time.monotonic() - tick)
            if sleep_for > 0:
                time.sleep(sleep_for)


if __name__ == '__main__':
    main()
