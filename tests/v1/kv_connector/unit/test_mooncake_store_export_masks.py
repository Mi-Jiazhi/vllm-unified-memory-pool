# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Export mask helpers against their per-page originals (copied here)."""

import random

import pytest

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

pytestmark = pytest.mark.cpu_test


def _resolve_export_masks_reference(wanted_masks, strict_masks, block_ids):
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


@pytest.mark.parametrize("seed", range(40))
def test_resolve_export_masks_matches_per_page_original(seed):
    rng = random.Random(seed)
    wanted_masks, strict_masks, block_ids = [], [], []
    for _ in range(rng.randint(1, 6)):
        num_pages = rng.choice([0, 1, 5, 40, 300])
        wanted = (
            None
            if rng.random() < 0.3
            else [rng.random() < 0.6 for _ in range(num_pages)]
        )
        strict = (
            None
            if rng.random() < 0.3
            else [rng.random() < 0.4 for _ in range(num_pages)]
        )
        resolve = rng.choice([0.0, 0.5, 0.95, 1.0])
        selected = wanted if wanted is not None else [True] * num_pages
        block_ids.append(
            [
                rng.randint(1, 999) if selected[i] and rng.random() < resolve else 0
                for i in range(num_pages)
            ]
        )
        wanted_masks.append(wanted)
        strict_masks.append(strict)

    expected = _resolve_export_masks_reference(wanted_masks, strict_masks, block_ids)
    assert resolve_export_masks(wanted_masks, strict_masks, block_ids) == expected


@pytest.mark.parametrize("which", ["wanted", "strict"])
def test_resolve_export_masks_rejects_mismatched_lengths(which):
    masks = {"wanted": [[True] * 3], "strict": [[True] * 3]}
    masks[which] = [[True] * 2]
    args = (masks["wanted"], masks["strict"], [[1, 0, 2]])
    with pytest.raises(ValueError):
        _resolve_export_masks_reference(*args)
    with pytest.raises(ValueError):
        resolve_export_masks(*args)


def _tail_mask_reference(coord, aligned_token_len, num_prompt_tokens, last_segments):
    masks = list(
        coord.store_mask(aligned_token_len, num_prompt_tokens=num_prompt_tokens)
    )
    if (
        last_segments < 0
        or coord.retention_interval is None
        or coord.retention_interval == 0
    ):
        return tuple(masks)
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
            [
                r or (m and i >= first_kept)
                for i, (m, r) in enumerate(zip(mask, replay_mask))
            ]
        )
    return tuple(out)


def _spec(block_size, sliding_window=None):
    if sliding_window is None:
        return FullAttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=8, dtype=None
        )
    return SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=8,
        dtype=None,
        sliding_window=sliding_window,
    )


@pytest.mark.parametrize("retention_interval", [None, 0, 1024, 4096])
@pytest.mark.parametrize("last_segments", [-1, 0, 1, 2, 5])
def test_tail_mask_matches_per_page_original(retention_interval, last_segments):
    """P's group kinds: a 256-token full group, 64-token bundle and window
    groups, and 8 / 4-token compressor state windows."""
    groups = [
        KVCacheGroupSpec([f"g{i}"], spec)
        for i, spec in enumerate(
            [
                _spec(256),
                _spec(64),
                _spec(64, sliding_window=128),
                _spec(8, sliding_window=128),
                _spec(4, sliding_window=8),
            ]
        )
    ]
    coord = MooncakeStoreCoordinator(
        groups,
        scheduler_block_size=256,
        hash_block_size=4,
        retention_interval=retention_interval,
    )
    rng = random.Random(retention_interval or 0)
    for _ in range(12):
        num_prompt_tokens = rng.randint(1, 30_000)
        aligned = rng.randint(1, num_prompt_tokens // 256 + 1) * 256
        expected = _tail_mask_reference(
            coord, aligned, num_prompt_tokens, last_segments
        )
        assert coord.tail_mask(aligned, num_prompt_tokens, last_segments) == expected
