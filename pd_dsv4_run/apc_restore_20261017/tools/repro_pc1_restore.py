"""Reproduce the producer prefix-cache collapse under Unified KV conservation.

Drives the real scheduler-side KV cache manager of a DeepSeek-V4-shaped
producer (producer role, conserve pool, producer APC, C4A bundle allocator)
through one P/D request lifetime, then re-sends the identical prompt:

    prefill -> warm-handoff release -> decode writeback swaps -> free -> lookup

Decode swaps are replayed from a recorded CSA top-k trace with the worker LRU
model of ``lru_replay.py`` (``--init truth``). Every committed swap publishes
the producer block the writeback overwrote, i.e. ``block_rows[incoming_row]``
in ``unified_kv_peer_fetch.cu``, and the ids reach the KV cache manager
through the real ``Scheduler._apply_unified_kv_swapped_block_evictions``.

usage: repro_producer_prefix_hit.py [--trace trace_b1.npz] [--request 0]
"""

import argparse
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.update(
    UNIFIED_KV="1",
    UNIFIED_KV_ROLE="producer",
    UNIFIED_KV_PEER_FETCH="1",
    UNIFIED_KV_CONSERVE_POOL="1",
    UNIFIED_KV_PRODUCER_APC="1",
    UNIFIED_KV_CSA_STORAGE_PAGE_SIZE="16",
)

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "csa-topk-record-20261010"))
import lru_replay  # noqa: E402

from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.block_pool import BlockPoolNamespace  # noqa: E402
from vllm.v1.core.kv_cache_manager import KVCacheManager  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    get_group_id,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
from vllm.v1.kv_cache_interface import (  # noqa: E402
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.request import Request  # noqa: E402
from vllm.v1.unified_kv.config import (  # noqa: E402
    get_unified_kv_config,
    reset_unified_kv_config_cache,
)
from vllm.v1.unified_kv.policy import UnifiedKVPolicyMap  # noqa: E402

PAGE_TOKENS = 64  # C4A logical page: 16 compressed tokens x ratio 4
SCHED_BLOCK = 256  # LCM of the group block sizes (256, 64, 4)
HASH_BLOCK = 4
C4A_GROUPS = list(range(1, 22))
SINK = 10


def kv_cache_config(c4a_layer_ids, num_blocks):
    def mla(block_size, ratio):
        return MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=584,
            dtype=torch.uint8,
            cache_dtype_str="fp8_ds_mla",
            compress_ratio=ratio,
            model_version="deepseek_v4",
        )

    def swa(block_size, window):
        return SlidingWindowMLASpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=584,
            dtype=torch.uint8,
            sliding_window=window,
            cache_dtype_str="fp8_ds_mla",
            model_version="deepseek_v4",
        )

    hca_layers = [f"model.layers.{i}.attn.hca" for i in range(1, 43, 2)]
    groups = [KVCacheGroupSpec(hca_layers, mla(256, 128))]
    groups += [
        KVCacheGroupSpec([f"model.layers.{i}.attn.c4a"], mla(64, 4))
        for i in c4a_layer_ids
    ]
    groups += [
        KVCacheGroupSpec([f"model.layers.{i}.attn.swa_cache"], swa(64, 128))
        for i in range(10)
    ]
    groups += [
        KVCacheGroupSpec([f"model.layers.{i}.attn.swa_state"], swa(4, 8))
        for i in range(10)
    ]
    return KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups)


def build_manager(c4a_layer_ids, num_blocks):
    reset_unified_kv_config_cache()
    cfg = get_unified_kv_config()
    kv_cfg = kv_cache_config(c4a_layer_ids, num_blocks)
    policy = UnifiedKVPolicyMap.from_kv_cache_config(cfg, kv_cfg)
    return KVCacheManager(
        kv_cfg,
        max_model_len=131072,
        scheduler_block_size=SCHED_BLOCK,
        hash_block_size=HASH_BLOCK,
        max_num_batched_tokens=65536,
        enable_caching=True,
        unified_kv_policy_map=policy,
    )


def make_request(request_id, tokens):
    return Request(
        request_id=request_id,
        prompt_token_ids=list(tokens),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(HASH_BLOCK, sha256),
    )


def replay_swaps(d, r, steps, cap, sink):
    """Worker-LRU replay; returns warm sets and per-step committed swaps."""
    lru_replay.PAGE = 16
    topk, prompt, seq = d["topk"], d["prompt_len"], d["seq_len"]
    remote = d["remote"]
    ratio_c = int(d["compress_ratio"])
    _, S, L, _ = topk.shape
    pp = math.ceil(math.ceil(int(prompt[r]) / ratio_c) / 16)
    budget = max(1, min(pp, math.ceil(pp * 0.4)))
    nss, warm = [], []
    for layer in range(L):
        first = topk[r, 0, layer]
        valid = first >= 0
        pages0 = first[valid] // 16
        rem0 = remote[r, 0, layer][valid]
        ws = {int(p) for p in set(pages0[~rem0].tolist()) if p < pp}
        known_non = {int(p) for p in set(pages0[rem0].tolist())}
        for p in lru_replay.warm_set(first, pp, budget):
            if len(ws) >= budget:
                break
            if p not in known_non:
                ws.add(p)
        for p in range(pp - 1, -1, -1):
            if len(ws) >= budget:
                break
            if p not in known_non:
                ws.add(p)
        warm.append(set(ws))
        nss.append(lru_replay.Ns(pp, ws, int(seq[r, 0]), sink))
    per_step = []
    for s in range(min(steps, S)):
        swaps = []
        for layer in range(L):
            ns = nss[layer]
            toks = topk[r, s, layer]
            uniq = sorted(set((toks[toks >= 0] // 16).tolist()))
            miss = [p for p in uniq if not ns.resident(p)]
            ns.touch(uniq, int(seq[r, s]))
            for used, (victim, incoming) in enumerate(
                ns.plan(miss, uniq, int(seq[r, s]))
            ):
                if cap and used >= cap:
                    break
                ns.commit(victim, incoming, int(seq[r, s]))
                swaps.append((layer, victim, incoming))
        per_step.append(swaps)
    return pp, warm, per_step


class SwapRing:
    """Stand-in for the connector's take_unified_kv_swapped_blocks()."""

    def __init__(self):
        self.pending: set[int] = set()

    def take_unified_kv_swapped_blocks(self):
        ids, self.pending = self.pending, set()
        return ids, False


def evict_exact_layer(pool, block_id, group_id):
    """Prototype: drop only the overwritten layer's key on its owning pool."""
    block = pool.blocks[block_id]
    keys = []
    if block.block_hash is not None:
        keys.append(block.block_hash)
    keys.extend(pool.cached_block_hashes_by_block.get(block_id, ()))
    for key in keys:
        if get_group_id(key) != group_id:
            continue
        pool.cached_block_hash_to_block.pop(key, block_id)
        if block.block_hash == key:
            rest = pool.cached_block_hashes_by_block.pop(block_id, set())
            block.reset_hash()
            pool.cached_block_count -= 1
            for other in rest:
                pool._insert_block_hash(other, block, num_tokens=None)
        else:
            pool.cached_block_hashes_by_block[block_id].discard(key)


def run(scenario, d, r, steps, cap, sink, num_blocks):
    init_none_hash(sha256)
    layer_ids = [int(x) for x in d["layer_ids"]]
    mgr = build_manager(layer_ids, num_blocks)
    pool = mgr.block_pool
    prompt_len = int(d["prompt_len"][r])
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, 100_000, size=prompt_len).tolist()

    # Prefill on P.
    req = make_request("p-cold", tokens)
    hit_blocks, hit = mgr.get_computed_blocks(req)
    assert hit == 0
    assert mgr.allocate_slots(req, prompt_len, hit, hit_blocks) is not None
    req.num_computed_tokens = prompt_len
    managers = mgr.coordinator.single_type_managers
    c4a_pools = [managers[g].block_pool for g in C4A_GROUPS]
    rows = [
        [b.block_id for b in managers[g].req_to_blocks[req.request_id]]
        for g in C4A_GROUPS
    ]
    hashes = req.block_hashes

    def page_key(layer, page):
        return make_block_hash_with_group_id(
            hashes[(page + 1) * PAGE_TOKENS // HASH_BLOCK - 1], C4A_GROUPS[layer]
        )

    pp, warm, per_step = replay_swaps(d, r, steps, cap, sink)
    assert pp == len(rows[0]), (pp, len(rows[0]))
    full_pages = prompt_len // PAGE_TOKENS

    # What SimpleCPUOffloadScheduler sees: root_pool.blocks[id].block_hash.
    offload_view = sum(
        pool.blocks[rows[0][p]].block_hash is not None
        and get_group_id(pool.blocks[rows[0][p]].block_hash) in C4A_GROUPS
        for p in range(full_pages)
    )
    stats = dict(
        c4a_layout=(
            "namespace" if isinstance(c4a_pools[0], BlockPoolNamespace) else "bundle"
        ),
        c4a_pages=pp,
        offload_view_c4a_hashed=f"{offload_view}/{full_pages}",
        warm_pages_per_layer=round(float(np.mean([len(w) for w in warm])), 1),
        warm_in_all_layers=len(set.intersection(*warm)),
    )

    def held_c4a_blocks():
        return len(
            {
                (id(c4a_pools[i]), b)
                for i, row in enumerate(rows)
                for b in row
                if c4a_pools[i].blocks[b].ref_cnt > 0
            }
        )

    c4a_held_before = held_c4a_blocks()
    stats["c4a_physical_blocks"] = c4a_held_before

    # Warm-handoff release (scheduler: _apply_unified_kv_warm_releases).
    if scenario["release"]:
        free_before = pool.get_num_free_blocks()
        release = {}
        if scenario["release"] != "non_c4a":
            release = {g: sorted(warm[i]) for i, g in enumerate(C4A_GROUPS)}
        release[0] = list(range(len(managers[0].req_to_blocks[req.request_id])))
        for g in range(22, len(managers)):
            blocks = managers[g].req_to_blocks[req.request_id]
            release[g] = [i for i, b in enumerate(blocks) if not b.is_null]
        mgr.release_unified_kv_pages(req.request_id, release)
        mgr.release_producer_prefill_recycled_blocks(req.request_id)
        stats["blocks_returned_by_release"] = pool.get_num_free_blocks() - free_before
        stats["c4a_blocks_freed_by_release"] = c4a_held_before - held_c4a_blocks()

    # Decode: each committed swap overwrites the producer block that currently
    # holds the incoming page's bytes (block_rows[incoming_row]); the victim's
    # row then points at that block.
    loc = [
        {p: (None if p in warm[i] else rows[i][p]) for p in range(pp)}
        for i in range(len(C4A_GROUPS))
    ]
    ring = SwapRing()
    shim = SimpleNamespace(connector=ring, kv_cache_manager=mgr)
    first_swapped_page = None
    num_swaps = 0
    dirty: set[tuple[int, int]] = set()
    for swaps in per_step:
        for layer, victim, incoming in swaps:
            dest = loc[layer][incoming]
            assert dest is not None
            loc[layer][victim] = dest
            loc[layer][incoming] = None
            num_swaps += 1
            dirty.add((layer, rows[layer].index(dest)))
            if first_swapped_page is None or incoming < first_swapped_page:
                first_swapped_page = incoming
            mode = scenario["evict"]
            if mode == "current":
                ring.pending.add((C4A_GROUPS[layer], dest))
            elif mode == "exact_layer":
                evict_exact_layer(c4a_pools[layer], dest, C4A_GROUPS[layer])
        if scenario["evict"] == "current":
            Scheduler._apply_unified_kv_swapped_block_evictions(shim)

    def missing_keys():
        return {
            (i, p)
            for i in range(len(C4A_GROUPS))
            for p in range(full_pages)
            if not c4a_pools[i].cached_block_hash_to_block.contain(
                page_key(i, p), rows[i][p]
            )
        }

    lost = missing_keys()
    stats.update(
        swaps=num_swaps,
        first_swapped_page=first_swapped_page,
        dirty_slots=len(dirty),
        dirty_pages=len({p for _, p in dirty}),
        keys_lost=len(lost),
        keys_lost_on_intact_slots=len(lost - dirty),
    )

    # A same-prefix request arriving while D is still decoding the first one.
    live_hashes = make_request("p-live", tokens).block_hashes
    _, stats["hit_while_live"] = mgr.coordinator.find_longest_cache_hit(
        live_hashes, prompt_len - 1
    )
    all_pools = (pool, *pool.namespace_pools.values())
    for p in all_pools:
        p.require_free_cache_hits = False
    _, stats["hit_while_live_if_shared_allowed"] = (
        mgr.coordinator.find_longest_cache_hit(live_hashes, prompt_len - 1)
    )
    for p in all_pools:
        p.require_free_cache_hits = True

    if scenario.get("repair"):
        # Prototype: before P frees, every dirty (layer, page) slot is
        # restored to its home bytes, and every key the eviction dropped is
        # re-registered (intact slots only lost their key, not their bytes).
        # Bytes: every dirty (layer, page) slot is back home (the restore copy).
        stats["slots_copied_by_repair"] = len(dirty)
        stats["keys_reregistered"] = mgr.restore_block_keys(req, C4A_GROUPS)

    # D finishes -> P frees its lease; then the same prompt arrives again.
    mgr.free(req)
    again = make_request("p-gpu", tokens)
    _, hit = mgr.get_computed_blocks(again)
    _, per_group = mgr.coordinator.find_longest_cache_hit_per_group(
        again.block_hashes, prompt_len - 1
    )
    stats["hit"] = hit
    stats["hit_group0"] = per_group[0]
    stats["hit_c4a_min"] = min(per_group[g] for g in C4A_GROUPS)
    stats["hit_c4a_max"] = max(per_group[g] for g in C4A_GROUPS)
    stats["hit_swa_min"] = min(per_group[22:])
    return stats


SCENARIOS_ALL = {
    "baseline (no release, no writeback)": dict(release=False, evict="none"),
    "warm release only": dict(release=True, evict="none"),
    "writeback only (current eviction)": dict(release=False, evict="current"),
    "release + writeback (current code)": dict(release=True, evict="current"),
    "release + writeback, exact-layer eviction": dict(
        release=True, evict="exact_layer"
    ),
    "fix A: ownership-only writeback, C4A lease kept": dict(
        release="non_c4a", evict="none"
    ),
    "fix B: current writeback + repair at D finish": dict(
        release=True, evict="current", repair=True
    ),
    "fix B': exact-layer eviction + repair at D finish": dict(
        release=True, evict="exact_layer", repair=True
    ),
}


SCENARIOS = {
    "release + writeback, PC1 eviction (real scheduler path)": dict(
        release=True, evict="current"
    ),
    "release + writeback, PC1 eviction + restore at D finish": dict(
        release=True, evict="current", repair=True
    ),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--trace",
        default=str(HERE.parent / "csa-topk-record-20261010" / "trace_b1.npz"),
    )
    ap.add_argument("--request", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cap", type=int, default=32)
    ap.add_argument("--sink", type=int, default=SINK)
    ap.add_argument("--num-blocks", type=int, default=65536)
    ap.add_argument("--only", default="", help="substring filter on scenario names")
    ap.add_argument(
        "--layout",
        choices=["bundle", "namespace"],
        default="bundle",
        help="producer C4A allocator: shared bundle (default) or per-layer pools",
    )
    args = ap.parse_args()
    bundle = "1" if args.layout == "bundle" else "0"
    os.environ["UNIFIED_KV_PRODUCER_BUNDLE_ALLOC"] = bundle
    os.environ["UNIFIED_KV_PRODUCER_REGION_SPLIT"] = bundle
    d = np.load(args.trace)
    print(
        f"layout={args.layout} trace={Path(args.trace).name} request={args.request} "
        f"prompt_len={int(d['prompt_len'][args.request])} steps={args.steps} "
        f"cap={args.cap} sink={args.sink}"
    )
    for name, scenario in SCENARIOS.items():
        if args.only not in name:
            continue
        stats = run(
            scenario, d, args.request, args.steps, args.cap, args.sink, args.num_blocks
        )
        print(f"\n[{name}]")
        for key, value in stats.items():
            print(f"  {key:28s} {value}")


if __name__ == "__main__":
    main()
