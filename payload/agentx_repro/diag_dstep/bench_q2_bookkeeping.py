#!/usr/bin/env python3
"""Diagnostics only: scheduler-side cost of admitting and freeing one request.

Mirrors the D scheduler's per-layer PartialResidencyManager work for an
AgentX-like batch: LIVE requests of PAGES logical pages each are resident in
one manager, then one more request is admitted and one is freed. The real
scheduler repeats this for every C4A layer group (30 on DeepSeek V4 Pro).

Usage: PYTHONPATH=<tree> python bench_q2_bookkeeping.py [--pages 1600]
       [--live 16] [--ratio 0.4] [--reps 5]
"""

import argparse
import statistics
import time

import torch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import PartialResidencyManager
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.unified_kv.policy import UnifiedKVGroupPolicy


def make_manager(num_blocks, ratio):
    spec = MLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.float32)
    pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=False, hash_block_size=spec.block_size)
    policy = UnifiedKVGroupPolicy(
        group_id=0, layer_names=('l',), enabled_layer_names=('l',), warm_policy='recent',
        local_page_ratio=ratio, dry_run=True)
    return PartialResidencyManager(
        spec, unified_kv_policy=policy, block_pool=pool.get_or_create_namespace(0),
        enable_caching=False, kv_cache_group_id=0, scheduler_block_size=spec.block_size)


def admit(manager, request_id, pages):
    tokens = pages * manager.block_size
    manager.add_local_computed_blocks(request_id, [], num_local_computed_tokens=0,
                                      num_external_computed_tokens=tokens)
    manager.allocate_external_computed_blocks(request_id, num_local_computed_tokens=0,
                                              num_external_computed_tokens=tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pages', type=int, default=1600)
    ap.add_argument('--live', type=int, default=16)
    ap.add_argument('--ratio', type=float, default=0.4)
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--groups', type=int, default=30)
    args = ap.parse_args()
    manager = make_manager(int(args.pages * (args.live + 2) * args.ratio) + 1024, args.ratio)
    for i in range(args.live):
        admit(manager, f'live{i}', args.pages)
    t_admit, t_free = [], []
    for r in range(args.reps):
        start = time.perf_counter()
        admit(manager, f'new{r}', args.pages)
        t_admit.append(time.perf_counter() - start)
        start = time.perf_counter()
        manager.free(f'new{r}')
        t_free.append(time.perf_counter() - start)
    a, f = statistics.median(t_admit) * 1e3, statistics.median(t_free) * 1e3
    print(f'pages={args.pages} live={args.live} ratio={args.ratio}: per manager admit {a:.2f} ms, '
          f'free {f:.2f} ms; x{args.groups} groups -> admit {a * args.groups:.0f} ms, free {f * args.groups:.0f} ms')


if __name__ == '__main__':
    main()
