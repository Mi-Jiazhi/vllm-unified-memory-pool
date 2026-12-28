#!/usr/bin/env python3
"""kv_sampler_12n.py plus the speculative-decoding counters and the
server-side per-token latency histograms (sum / count)."""

import kv_sampler

kv_sampler.WANTED_PREFIXES += (
    'vllm:spec_decode',
    'vllm:prompt_tokens_total',
    'vllm:inter_token_latency_seconds_sum',
    'vllm:inter_token_latency_seconds_count',
    'vllm:request_time_per_output_token_seconds_sum',
    'vllm:request_time_per_output_token_seconds_count',
)

import kv_sampler_12n  # noqa: E402

if __name__ == '__main__':
    kv_sampler_12n.main()
