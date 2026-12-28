"""Offline microbenchmark for K4's store side: tail_mask + resolve_export_masks
of one ~100k-token handoff export in P's 48-group layout (retention 4096,
2 tail segments). Old = the original bodies, copied here."""

import random
import sys
import time

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.coordinator import (  # noqa: E501
    MooncakeStoreCoordinator,
    _unwrap_spec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.scheduler import (
    resolve_export_masks,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)

NUM_PROMPT = 100_000


def old_resolve(wanted_masks, strict_masks, block_ids):
    page_masks = []
    dropped = 0
    missing = {}
    for group_id, (wanted, strict, ids) in enumerate(
        zip(wanted_masks, strict_masks, block_ids, strict=True)
    ):
        resolved = [block_id != 0 for block_id in ids]
        selected = wanted if wanted is not None else [True] * len(resolved)
        required = strict if strict is not None else [True] * len(resolved)
        lost = sum(s and not r for s, r in zip(required, resolved, strict=True))
        if lost:
            missing[group_id] = lost
        dropped += sum(
            w and not s and not r
            for w, s, r in zip(selected, required, resolved, strict=True)
        )
        page_masks.append(None if wanted is None and all(resolved) else resolved)
    return not missing, tuple(page_masks), dropped, missing


def old_tail_mask(coord, aligned_token_len, num_prompt_tokens, last_segments):
    masks = list(coord.store_mask(aligned_token_len, num_prompt_tokens=num_prompt_tokens))
    replay = coord.replay_mask(aligned_token_len, num_prompt_tokens)
    keep_from = max(0, num_prompt_tokens - last_segments * coord.retention_interval)
    out = []
    for g_idx, (mask, replay_mask) in enumerate(zip(masks, replay)):
        if mask is None:
            out.append(None)
            continue
        spec = _unwrap_spec(coord.kv_cache_groups[g_idx].kv_cache_spec)
        first_kept = keep_from // spec.block_size
        out.append(
            [r or (m and i >= first_kept) for i, (m, r) in enumerate(zip(mask, replay_mask))]
        )
    return tuple(out)


def spec(block_size, window=None):
    if window is None:
        return FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=8, dtype=None)
    return SlidingWindowSpec(
        block_size=block_size, num_kv_heads=1, head_size=8, dtype=None, sliding_window=window
    )


def main():
    specs = (
        [spec(256)]
        + [spec(64)] * 30
        + [spec(64, 128)] * 8
        + [spec(8, 128)] * 4
        + [spec(4, 8)] * 5
    )
    groups = [KVCacheGroupSpec([f"g{i}"], s) for i, s in enumerate(specs)]
    coord = MooncakeStoreCoordinator(
        groups, scheduler_block_size=256, hash_block_size=4, retention_interval=4096
    )
    aligned = NUM_PROMPT // 256 * 256
    t0 = time.perf_counter()
    old_masks = old_tail_mask(coord, aligned, NUM_PROMPT, 2)
    old_tail_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    new_masks = coord.tail_mask(aligned, NUM_PROMPT, 2)
    new_tail_s = time.perf_counter() - t0
    assert old_masks == new_masks
    t0 = time.perf_counter()
    coord.store_mask(aligned, num_prompt_tokens=NUM_PROMPT)
    coord.replay_mask(aligned, NUM_PROMPT)
    masks_s = time.perf_counter() - t0
    strict = coord.replay_mask(aligned, NUM_PROMPT)
    rng = random.Random(0)
    ids = []
    for g, (s, mask) in enumerate(zip(specs, new_masks)):
        n = aligned // s.block_size
        ids.append(
            [
                (rng.randint(1, 9999) if (mask is None or (mask[i] and rng.random() < 0.5)) else 0)
                for i in range(n)
            ]
        )
    best = {"old": 1e9, "new": 1e9}
    for _ in range(5):
        for name, fn in (("old", old_resolve), ("new", resolve_export_masks)):
            t0 = time.perf_counter()
            out = fn(new_masks, strict, ids)
            best[name] = min(best[name], time.perf_counter() - t0)
            if name == "old":
                ref = out
            else:
                assert out == ref
    print(
        f"K4 store: tail_mask old {old_tail_s * 1e3:.1f} ms -> new {new_tail_s * 1e3:.1f} ms "
        f"(of which store_mask+replay_mask {masks_s * 1e3:.1f} ms); "
        f"resolve_export_masks old {best['old'] * 1e3:.1f} ms -> new {best['new'] * 1e3:.1f} ms; "
        "results identical"
    )


if __name__ == "__main__":
    sys.exit(main())
