# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Producer C4A permutation: shared plan, warm-set finalization, slot swap."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.unified_kv import config as ukv_config
from vllm.v1.unified_kv.c4a_permutation import (
    C4APermutationMismatch,
    C4APermuteSpec,
    PackedSlotRegion,
    build_producer_layer_geometry,
    build_slot_swap_offsets,
    finalize_warm_pages,
    move_packed_slots,
    plan_c4a_permutation,
    swap_packed_slots,
)
from vllm.v1.unified_kv.config import (
    UnifiedKVConfig,
    get_unified_kv_config,
    producer_c4a_permutation_disabled_reason,
    use_producer_c4a_permutation,
)
from vllm.v1.unified_kv.policy import UnifiedKVLayerPolicy
from vllm.v1.unified_kv.warm_metadata import (
    UnifiedKVWarmPageCandidate,
    UnifiedKVWarmPageWorkerMetadata,
)
from vllm.v1.unified_kv.warm_pages import (
    aggregate_ranked_page_scores,
    ranked_page_score_array,
    select_warm_pages,
)

pytestmark = pytest.mark.cpu_test


def _apply(plan, layer, layout):
    """Return ``layout`` (position -> page) after the layer's transpositions."""
    result = list(layout)
    for a, b in zip(plan.swap_a[layer].tolist(), plan.swap_b[layer].tolist()):
        result[a], result[b] = result[b], result[a]
    return result


def test_plan_matches_the_documented_example():
    plan = plan_c4a_permutation({"L": [1, 4]}, num_pages=6, first_private_page=0)

    assert plan.swap_a["L"].tolist() == [1]
    assert plan.swap_b["L"].tolist() == [5]
    assert _apply(plan, "L", range(6)) == [0, 5, 2, 3, 4, 1]
    assert plan.freed_from == 4


@pytest.mark.parametrize("seed", range(20))
def test_plan_groups_cold_pages_first_and_never_touches_hits(seed):
    rng = np.random.default_rng(seed)
    num_pages = int(rng.integers(1, 120))
    first_private = int(rng.integers(0, num_pages + 1))
    warm_by_layer = {
        f"layer{layer}": sorted(
            rng.choice(
                num_pages, size=int(rng.integers(0, num_pages + 1)), replace=False
            ).tolist()
        )
        for layer in range(int(rng.integers(1, 6)))
    }

    plan = plan_c4a_permutation(warm_by_layer, num_pages, first_private)

    max_cold = 0
    for layer, warm in warm_by_layer.items():
        warm_set = set(warm)
        moved = plan.swap_a[layer].tolist() + plan.swap_b[layer].tolist()
        assert len(moved) == len(set(moved)), "transpositions must be disjoint"
        assert all(first_private <= position < num_pages for position in moved)
        layout = _apply(plan, layer, range(num_pages))
        assert layout[:first_private] == list(range(first_private))
        private = layout[first_private:]
        cold = sum(page not in warm_set for page in private)
        assert all(page not in warm_set for page in private[:cold])
        assert all(page in warm_set for page in private[cold:])
        # Only warm pages that sat among the cold positions move.
        assert len(plan.swap_a[layer]) == sum(
            page in warm_set for page in range(first_private, first_private + cold)
        )
        max_cold = max(max_cold, cold)
    assert plan.freed_from == first_private + max_cold
    for layer, warm in warm_by_layer.items():
        layout = _apply(plan, layer, range(num_pages))
        assert all(page in set(warm) for page in layout[plan.freed_from :])


def test_plan_edge_cases():
    empty = plan_c4a_permutation({"L": []}, num_pages=5, first_private_page=0)
    assert empty.swap_a["L"].size == 0 and empty.freed_from == 5
    full = plan_c4a_permutation({"L": range(5)}, num_pages=5, first_private_page=0)
    assert full.swap_a["L"].size == 0 and full.freed_from == 0
    all_hit = plan_c4a_permutation({"L": [1, 3]}, num_pages=4, first_private_page=4)
    assert all_hit.swap_a["L"].size == 0 and all_hit.freed_from == 4
    with pytest.raises(ValueError, match="sorted, unique"):
        plan_c4a_permutation({"L": [2, 1]}, num_pages=4, first_private_page=0)
    with pytest.raises(ValueError, match="sorted, unique"):
        plan_c4a_permutation({"L": [4]}, num_pages=4, first_private_page=0)
    with pytest.raises(ValueError, match="private range"):
        plan_c4a_permutation({"L": []}, num_pages=4, first_private_page=5)


def test_digest_is_stable_and_covers_every_input():
    warm = {"a": [0, 3, 5], "b": [1, 2]}
    block_ids = (11, 12, 13, 14, 15, 16)

    def digest(warm_pages=warm, ids=block_ids, first=0):
        plan = plan_c4a_permutation(warm_pages, 6, first)
        return plan.digest(ids[first:])

    assert digest() == digest()
    assert digest() != digest(ids=(11, 12, 13, 14, 16, 15))
    assert digest() != digest(warm_pages={"a": [0, 3, 4], "b": [1, 2]})
    assert digest() != digest(warm_pages={"a": [0, 3, 5], "c": [1, 2]})
    assert digest() != digest(first=1)


def test_ranked_page_score_array_is_bitwise_identical():
    rng = np.random.default_rng(0)
    for _ in range(200):
        num_pages = int(rng.integers(0, 300))
        indices = rng.integers(-2, num_pages * 16 + 40, size=int(rng.integers(0, 600)))
        expected = aggregate_ranked_page_scores(
            indices.tolist(), storage_page_size=16, num_pages=num_pages
        )
        actual = ranked_page_score_array(
            indices, storage_page_size=16, num_pages=num_pages
        )
        assert actual.tolist() == expected


def _legacy_warm_pages(topk, policy, num_pages, *, tail_partial):
    """The pre-refactor scheduler path: select, then the partial tail rule."""
    scores = aggregate_ranked_page_scores(
        topk.tolist(), storage_page_size=16, num_pages=num_pages
    )
    pages = select_warm_pages(
        num_pages,
        policy=policy.warm_policy,
        page_budget=policy.local_page_budget,
        page_ratio=policy.local_page_ratio,
        stride=policy.stride,
        scores=scores,
    )
    if tail_partial and num_pages - 1 not in pages:
        if pages:
            pages.remove(min(pages, key=lambda page: (scores[page], -page)))
        pages.append(num_pages - 1)
        pages.sort()
    return pages


@pytest.mark.parametrize("warm_policy", ["score_topk", "recent", "stride", "mixed"])
def test_finalize_matches_the_legacy_handoff_selection(warm_policy):
    """Batched and per-layer finalization both equal the old scheduler path."""
    rng = np.random.default_rng(7)
    policies = ("score_topk", "recent", "stride")
    for trial in range(60):
        num_tokens = int(rng.integers(1, 64 * 90))
        topk_by_layer, policy_by_layer, pages_by_layer, block_size_by_layer = (
            {},
            {},
            {},
            {},
        )
        for layer in range(int(rng.integers(1, 6))):
            # Every third layer has a different geometry, so it forms its own
            # batch next to the shared one.
            block_size = 64 if layer % 3 else 128
            num_pages = -(-num_tokens // block_size)
            topk = rng.integers(-1, num_pages * 16 + 5, size=int(rng.integers(1, 600)))
            if trial % 3 == 0:
                topk = np.tile(topk[: max(1, topk.size // 4)], 4)
            name = f"L{layer}"
            topk_by_layer[name] = torch.from_numpy(topk)
            policy_by_layer[name] = UnifiedKVLayerPolicy(
                layer_name=name,
                enabled=True,
                warm_policy=(
                    policies[layer % 3] if warm_policy == "mixed" else warm_policy
                ),
                local_page_ratio=None if trial % 4 == 0 else 0.4,
                local_page_budget=trial % 20,
                stride=1 + trial % 4,
            )
            pages_by_layer[name] = num_pages
            block_size_by_layer[name] = block_size
        expected = {
            name: _legacy_warm_pages(
                topk_by_layer[name],
                policy_by_layer[name],
                pages_by_layer[name],
                tail_partial=num_tokens % block_size_by_layer[name] != 0,
            )
            for name in policy_by_layer
        }
        actual = finalize_warm_pages(
            topk_by_layer,
            policy_by_layer,
            pages_by_layer,
            dict.fromkeys(policy_by_layer, 16),
            num_prompt_tokens=num_tokens,
            block_size_by_layer=block_size_by_layer,
        )
        assert {name: pages.tolist() for name, pages in actual.items()} == expected
        assert list(actual) == list(policy_by_layer)


def _packed_case(num_layers=3, num_blocks=40, slot=24, frame=96):
    regions = {
        f"layer{index}": PackedSlotRegion(
            layer_offset_bytes=8 + index * slot,
            slot_bytes=slot,
            frame_stride_bytes=frame,
        )
        for index in range(num_layers)
    }
    return regions, num_blocks * frame


@pytest.mark.parametrize("first_private", [0, 3])
def test_slot_swap_keeps_every_logical_page_content(first_private):
    regions, nbytes = _packed_case()
    rng = np.random.default_rng(first_private)
    num_pages = 17
    block_ids = tuple(
        int(b) for b in rng.permutation(np.arange(1, 40))[: num_pages - first_private]
    )
    spec = C4APermuteSpec(
        request_id="r",
        epoch=1,
        num_prompt_tokens=num_pages * 64,
        first_private_page=first_private,
        num_pages=num_pages,
        block_ids=block_ids,
    )
    warm = {
        name: sorted(rng.choice(num_pages, size=7, replace=False).tolist())
        for name in regions
    }
    plan = plan_c4a_permutation(warm, num_pages, first_private)
    storage = torch.from_numpy(rng.integers(0, 256, nbytes, dtype=np.uint8))
    before = storage.clone()

    offsets_a, offsets_b, slot = build_slot_swap_offsets(plan, spec, regions)
    swap_packed_slots(storage, offsets_a, offsets_b, slot)

    def page_bytes(buffer, layer, block):
        region = regions[layer]
        start = block * region.frame_stride_bytes + region.layer_offset_bytes
        return buffer[start : start + region.slot_bytes]

    for layer in regions:
        layout = _apply(plan, layer, range(num_pages))
        for position in range(first_private, num_pages):
            page = layout[position]
            block = block_ids[position - first_private]
            source = block_ids[page - first_private]
            assert torch.equal(
                page_bytes(storage, layer, block), page_bytes(before, layer, source)
            )
    touched = np.zeros(nbytes, dtype=bool)
    for offset in np.concatenate([offsets_a, offsets_b]):
        touched[offset : offset + slot] = True
    untouched = torch.from_numpy(~touched)
    assert torch.equal(storage[untouched], before[untouched])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_triton_slot_swap_matches_the_torch_reference():
    regions = {
        f"layer{index}": PackedSlotRegion(
            layer_offset_bytes=index * 9792,
            slot_bytes=9792,
            frame_stride_bytes=216000,
        )
        for index in range(21)
    }
    rng = np.random.default_rng(3)
    num_pages = 96
    block_ids = tuple(int(b) for b in rng.permutation(np.arange(1, 128))[:num_pages])
    spec = C4APermuteSpec(
        request_id="r",
        epoch=1,
        num_prompt_tokens=num_pages * 64,
        first_private_page=0,
        num_pages=num_pages,
        block_ids=block_ids,
    )
    warm = {
        name: sorted(rng.choice(num_pages, size=39, replace=False).tolist())
        for name in regions
    }
    plan = plan_c4a_permutation(warm, num_pages, 0)
    offsets_a, offsets_b, slot = build_slot_swap_offsets(plan, spec, regions)
    host = torch.from_numpy(rng.integers(0, 256, 128 * 216000, dtype=np.uint8))
    device = host.cuda()

    swap_packed_slots(host, offsets_a, offsets_b, slot)
    swap_packed_slots(device, offsets_a, offsets_b, slot)
    torch.cuda.synchronize()

    assert torch.equal(device.cpu(), host)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="needs CUDA"
            ),
        ),
    ],
)
def test_slot_move_reads_every_source_before_writing(device):
    slot, frame, num_blocks = 8640, 216000, 64
    rng = np.random.default_rng(5)
    host = torch.from_numpy(rng.integers(0, 256, num_blocks * frame, dtype=np.uint8))
    storage = host.clone().to(device)
    blocks = rng.permutation(np.arange(1, num_blocks))[:30]
    offsets = 1728 * 20 + blocks * frame
    # A 3-cycle, a swap, and moves out of slots that are not destinations.
    sources = np.concatenate([offsets[[0, 1, 2, 3, 4]], offsets[10:20]])
    destinations = np.concatenate([offsets[[1, 2, 0, 4, 3]], offsets[20:30]])

    move_packed_slots(storage, sources, destinations, slot)

    expected = host.clone()
    for source, destination in zip(sources, destinations):
        expected[destination : destination + slot] = host[source : source + slot]
    assert torch.equal(storage.cpu(), expected)


def test_config_switch_and_predicate():
    def parse(**env):
        base = {
            "UNIFIED_KV": "1",
            "UNIFIED_KV_ROLE": "producer",
            "UNIFIED_KV_PEER_FETCH": "1",
            "UNIFIED_KV_CSA_STORAGE_PAGE_SIZE": "16",
        }
        base.update(env)
        return get_unified_kv_config(base)

    assert not parse().producer_c4a_permute
    on = parse(UNIFIED_KV_PRODUCER_C4A_PERMUTE="1")
    assert use_producer_c4a_permutation(on)
    assert producer_c4a_permutation_disabled_reason(on) is None
    no_bundle = parse(
        UNIFIED_KV_PRODUCER_C4A_PERMUTE="1", UNIFIED_KV_PRODUCER_BUNDLE_ALLOC="0"
    )
    assert "bundle" in producer_c4a_permutation_disabled_reason(no_bundle)
    no_conserve = parse(
        UNIFIED_KV_PRODUCER_C4A_PERMUTE="1", UNIFIED_KV_CONSERVE_POOL="0"
    )
    assert not use_producer_c4a_permutation(no_conserve)
    with pytest.raises(ValueError, match="requires UNIFIED_KV=1"):
        get_unified_kv_config({"UNIFIED_KV_PRODUCER_C4A_PERMUTE": "1"})


# --- Worker and scheduler agreement -----------------------------------------

NUM_LAYERS = 4
TP = 2
LAYERS = [f"model.layers.{2 * index}.attn" for index in range(NUM_LAYERS)]


def _producer_config():
    return UnifiedKVConfig(
        enabled=True,
        role="producer",
        conserve_pool=True,
        peer_fetch_enabled=True,
        csa_storage_page_size=16,
        warm_policy="score_topk",
        resident_page_ratio=0.4,
        producer_c4a_permute=True,
    )


def _kv_cache_config(local_layers=None, layer_pp_ranks=None):
    """The scheduler's config, or one worker's (only ``local_layers``)."""
    spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        compress_ratio=4,
        model_version="deepseek_v4",
    )
    return KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                [layer] if local_layers is None or layer in local_layers else [],
                spec,
            )
            for layer in LAYERS
        ],
        layer_pp_ranks=dict(layer_pp_ranks or {}),
    )


def _stage_layers(pp_size):
    """Contiguous layers per stage, as pipeline parallelism splits them."""
    per_stage = NUM_LAYERS // pp_size
    return {
        stage: LAYERS[stage * per_stage : (stage + 1) * per_stage]
        for stage in range(pp_size)
    }


def _scheduler_stub(kv_cache_config, pp_size=1):
    scheduler = object.__new__(NixlBaseConnectorScheduler)
    scheduler.kv_cache_config = kv_cache_config
    scheduler.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=TP, pipeline_parallel_size=pp_size
        )
    )
    scheduler._c4a_permute_enabled = True
    scheduler._next_c4a_permute_epoch = 1
    scheduler._c4a_permute_specs = {}
    scheduler._c4a_permute_unsent = {}
    scheduler._c4a_permute_digests = {}
    scheduler._c4a_permute_conflicts = set()
    scheduler._unified_kv_warm_candidates = {}
    scheduler._last_worker_meta = None
    scheduler._pending_unified_kv_warm_releases = {}
    scheduler._unified_kv_warm_release_ranks = {}
    scheduler._pending_unified_kv_swapped_blocks = set()
    scheduler._unified_kv_swapped_ring_overflowed = False
    return scheduler


def _worker_stub(rank, geometry, storage, regions, gathered=None, stage=(0, 1)):
    """A worker whose TP all-gather returns ``gathered`` (every rank's input)."""
    worker = object.__new__(NixlBaseConnectorWorker)
    worker.tp_rank = rank
    worker.world_size = TP
    worker.pp_rank, worker.pp_size = stage
    worker._c4a_permute_state = (geometry, storage, regions)
    if gathered is not None:
        worker._gather_unified_kv_c4a_topk = lambda local: gathered
    return worker


@pytest.fixture
def agreement(monkeypatch):
    config = _producer_config()
    monkeypatch.setattr(ukv_config, "get_unified_kv_config", lambda: config)
    kv_cache_config = _kv_cache_config()
    geometry = build_producer_layer_geometry(config, kv_cache_config)
    assert geometry.partial_layers == set(LAYERS)
    regions = {
        layer: PackedSlotRegion(
            layer_offset_bytes=index * 32, slot_bytes=32, frame_stride_bytes=160
        )
        for index, layer in enumerate(LAYERS)
    }
    return SimpleNamespace(
        config=config,
        kv_cache_config=kv_cache_config,
        geometry=geometry,
        regions=regions,
    )


def _round(
    agreement,
    *,
    num_tokens=1500,
    first_private=2,
    topk_override=None,
    pp_size=1,
    negotiator=None,
    early=None,
):
    """One final chunk: queue the spec, let every (pp, tp) worker apply it."""
    rng = np.random.default_rng(num_tokens)
    num_pages = -(-num_tokens // 64)
    stages = _stage_layers(pp_size)
    layer_pp_ranks = (
        {layer: stage for stage, layers in stages.items() for layer in layers}
        if pp_size > 1
        else {}
    )
    scheduler = _scheduler_stub(
        _kv_cache_config(layer_pp_ranks=layer_pp_ranks), pp_size
    )
    if early is not None:
        scheduler.early_peer_fetch_install_mode = "1"
        scheduler._early_peer_fetch_installs = {"req": early}
    block_ids = tuple(range(1, 1 + num_pages - first_private))
    spec = scheduler.queue_unified_kv_c4a_permute(
        "req",
        num_prompt_tokens=num_tokens,
        first_private_page=first_private,
        num_pages=num_pages,
        block_ids=block_ids,
    )
    meta = NixlConnectorMetadata()
    meta.unified_kv_c4a_permutes = scheduler._c4a_permute_unsent
    scheduler._c4a_permute_unsent = {}
    topk = {layer: rng.integers(-1, num_pages * 16, size=64) for layer in LAYERS}
    storage = torch.from_numpy(rng.integers(0, 256, 64 * 160, dtype=np.uint8))
    before = storage.clone()
    storages = [storage] + [storage.clone() for _ in range(pp_size * TP - 1)]
    aggregated = None
    for stage, stage_layers in stages.items():
        # A worker's config lists only its stage's layers.
        geometry = build_producer_layer_geometry(
            agreement.config,
            _kv_cache_config(stage_layers if pp_size > 1 else None, layer_pp_ranks),
        )
        regions = {layer: agreement.regions[layer] for layer in stage_layers}
        candidates_by_rank = []
        for rank in range(TP):
            rank_topk = topk_override(rank, topk) if topk_override else topk
            candidates_by_rank.append(
                {
                    "req": {
                        layer: UnifiedKVWarmPageCandidate(
                            request_id="req",
                            layer_name=layer,
                            compressed_topk_indices=torch.from_numpy(rank_topk[layer]),
                            storage_page_size=16,
                            prompt_logical_pages=num_pages,
                        )
                        for layer in stage_layers
                    }
                }
            )
        gathered = [
            {
                "req": {
                    layer: c.compressed_topk_indices.tolist()
                    for layer, c in r["req"].items()
                }
            }
            for r in candidates_by_rank
        ]
        for rank, candidates in enumerate(candidates_by_rank):
            worker_rank = stage * TP + rank
            rank_meta = UnifiedKVWarmPageWorkerMetadata.from_candidates(
                candidates, worker_ranks=(worker_rank,), expected_workers=pp_size * TP
            )
            worker = _worker_stub(
                rank,
                geometry,
                storages[worker_rank],
                regions,
                gathered,
                stage=(stage, pp_size),
            )
            if negotiator is not None:
                worker._peer_fetch_negotiator = negotiator
            reports = worker._apply_unified_kv_c4a_permutations(
                meta.unified_kv_c4a_permutes, rank_meta.candidates
            )
            rank_meta = UnifiedKVWarmPageWorkerMetadata.from_candidates(
                candidates,
                worker_ranks=(worker_rank,),
                expected_workers=pp_size * TP,
                c4a_permutations=reports,
            )
            aggregated = (
                rank_meta if aggregated is None else aggregated.aggregate(rank_meta)
            )
    scheduler.update_connector_worker_meta(aggregated)
    request = SimpleNamespace(request_id="req", num_prompt_tokens=num_tokens)
    return SimpleNamespace(
        scheduler=scheduler,
        request=request,
        spec=spec,
        storages=storages,
        before=before,
        num_pages=num_pages,
        stages=stages,
    )


def _assert_moved(agreement, result, plan):
    """Each worker's storage holds the plan's layout for its own stage only."""
    spec = result.spec
    for worker_rank, storage in enumerate(result.storages):
        local = result.stages[worker_rank // TP]
        for layer, region in agreement.regions.items():
            layout = (
                _apply(plan, layer, range(result.num_pages))
                if layer in local
                else list(range(result.num_pages))
            )
            for position in range(spec.first_private_page, spec.num_pages):
                block = spec.block_ids[position - spec.first_private_page]
                source = spec.block_ids[layout[position] - spec.first_private_page]
                assert torch.equal(
                    _slot(storage, region, block), _slot(result.before, region, source)
                )


def _slot(buffer, region, block):
    start = block * region.frame_stride_bytes + region.layer_offset_bytes
    return buffer[start : start + region.slot_bytes]


@pytest.mark.parametrize("ranks_diverge", [False, True])
def test_scheduler_plan_matches_what_every_rank_moved(agreement, ranks_diverge):
    """Every rank plans from the gathered top-k, even when the ranks differ."""

    def skew(rank, topk):
        if rank == 0:
            return topk
        return {layer: values[::-1].copy() for layer, values in topk.items()}

    result = _round(agreement, topk_override=skew if ranks_diverge else None)
    plan = result.scheduler.plan_unified_kv_producer_layout(result.request)

    assert plan is not None
    assert plan.num_swapped_slots > 0
    _assert_moved(agreement, result, plan)
    # The handoff the request publishes uses the same warm set.
    assert result.scheduler._unified_kv_warm_candidates["req"]
    assert result.scheduler.plan_unified_kv_producer_layout(result.request) is None


def test_scheduler_fails_closed_when_a_rank_moved_something_else(agreement):
    result = _round(agreement)
    result.scheduler._c4a_permute_specs["req"] = result.spec
    result.scheduler._c4a_permute_digests["req"] = {0: 1, 1: 2}
    with pytest.raises(C4APermutationMismatch, match="different layout"):
        result.scheduler.plan_unified_kv_producer_layout(result.request)


def test_scheduler_fails_closed_on_missing_rank(agreement):
    result = _round(agreement)
    result.scheduler._c4a_permute_specs["req"] = result.spec
    result.scheduler._c4a_permute_digests["req"] = {0: 1}
    with pytest.raises(C4APermutationMismatch, match="ranks \\[0\\] of 2"):
        result.scheduler.plan_unified_kv_producer_layout(result.request)


def test_stale_digest_drops_its_candidates(agreement):
    scheduler = _scheduler_stub(agreement.kv_cache_config)
    spec = scheduler.queue_unified_kv_c4a_permute(
        "req", num_prompt_tokens=64, first_private_page=0, num_pages=1, block_ids=(5,)
    )
    assert scheduler.discard_unified_kv_c4a_permute("req") == spec
    candidates = {
        "req": {
            LAYERS[0]: UnifiedKVWarmPageCandidate(
                request_id="req",
                layer_name=LAYERS[0],
                compressed_topk_indices=torch.tensor([0]),
                storage_page_size=16,
                prompt_logical_pages=1,
            )
        }
    }
    scheduler.update_connector_worker_meta(
        UnifiedKVWarmPageWorkerMetadata.from_candidates(
            candidates, c4a_permutations=(("req", spec.epoch, 0, 123),)
        )
    )
    assert "req" not in scheduler._unified_kv_warm_candidates
    assert (
        scheduler.plan_unified_kv_producer_layout(
            SimpleNamespace(request_id="req", num_prompt_tokens=64)
        )
        is None
    )


def test_worker_reports_nothing_without_candidates(agreement):
    storage = torch.zeros(64 * 160, dtype=torch.uint8)
    worker = _worker_stub(0, agreement.geometry, storage, agreement.regions, [{}] * TP)
    spec = C4APermuteSpec(
        request_id="req",
        epoch=1,
        num_prompt_tokens=640,
        first_private_page=0,
        num_pages=10,
        block_ids=tuple(range(1, 11)),
    )
    assert worker._apply_unified_kv_c4a_permutations({"req": spec}, {}) == ()


# --- Pipeline parallelism ----------------------------------------------------


def test_stage_plan_matches_the_global_plan_on_its_layers():
    rng = np.random.default_rng(3)
    warm = {
        layer: sorted(rng.choice(40, size=16, replace=False).tolist())
        for layer in LAYERS
    }
    full = plan_c4a_permutation(warm, 40, 3)
    block_ids = tuple(range(37))
    for layers in _stage_layers(2).values():
        stage = plan_c4a_permutation({layer: warm[layer] for layer in layers}, 40, 3)
        for layer in layers:
            assert np.array_equal(stage.swap_a[layer], full.swap_a[layer])
            assert np.array_equal(stage.swap_b[layer], full.swap_b[layer])
        assert stage.digest(block_ids) == full.digest(block_ids, layers)
        assert stage.digest(block_ids) != full.digest(block_ids)
    assert full.digest(block_ids, LAYERS) == full.digest(block_ids)


@pytest.mark.parametrize("ranks_diverge", [False, True])
def test_each_stage_moves_only_its_layers(agreement, ranks_diverge):
    def skew(rank, topk):
        return topk if rank == 0 else {k: v[::-1].copy() for k, v in topk.items()}

    result = _round(agreement, pp_size=2, topk_override=skew if ranks_diverge else None)
    assert set(result.scheduler._c4a_permute_digests["req"]) == set(range(2 * TP))
    plan = result.scheduler.plan_unified_kv_producer_layout(result.request)

    assert plan is not None and set(plan.swap_a) == set(LAYERS)
    assert plan.num_swapped_slots > 0
    _assert_moved(agreement, result, plan)


def test_pipeline_scheduler_fails_closed_per_stage(agreement):
    result = _round(agreement, pp_size=2)
    digests = result.scheduler._c4a_permute_digests["req"]
    # A stage-1 rank reporting stage 0's layout.
    result.scheduler._c4a_permute_specs["req"] = result.spec
    result.scheduler._c4a_permute_digests["req"] = {**digests, TP: digests[0]}
    with pytest.raises(C4APermutationMismatch, match=f"ranks \\[{TP}\\]"):
        result.scheduler.plan_unified_kv_producer_layout(result.request)
    # Every TP rank of the first stage alone is not enough.
    result.scheduler._c4a_permute_specs["req"] = result.spec
    result.scheduler._c4a_permute_digests["req"] = {
        rank: digests[rank] for rank in range(TP)
    }
    with pytest.raises(C4APermutationMismatch, match=f"of {2 * TP}"):
        result.scheduler.plan_unified_kv_producer_layout(result.request)


def test_pipeline_parallelism_keeps_the_permutation_on(monkeypatch):
    from vllm.v1.unified_kv.c4a_permutation import producer_c4a_permutation_active

    config = _producer_config()
    monkeypatch.setattr(ukv_config, "get_unified_kv_config", lambda: config)

    def vllm_config(pp=1, dcp=1):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=pp,
                decode_context_parallel_size=dcp,
                prefill_context_parallel_size=1,
            ),
            speculative_config=None,
        )

    assert producer_c4a_permutation_active(vllm_config(pp=2))
    assert not producer_c4a_permutation_active(vllm_config(pp=2, dcp=2))


# The target's layers are 0..NUM_TARGET_LAYERS - 1; MTP numbers its own on.
NUM_TARGET_LAYERS = 2 * NUM_LAYERS - 1
TARGET_WINDOW = f"model.layers.{NUM_TARGET_LAYERS - 2}.attn.swa_cache"


def _mtp_kv_cache_config(drafter_is_c4a, local_layers=None):
    """``_kv_cache_config`` plus a window group and the MTP drafter's layer.

    DeepSeek V4's drafter has only a sliding-window cache, which shares a
    window group with a target layer; a C4A drafter gets a C4A group.
    """
    window = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        sliding_window=128,
        model_version="deepseek_v4",
    )
    if drafter_is_c4a:
        drafter = f"model.layers.{NUM_TARGET_LAYERS}.attn"
        c4a = _kv_cache_config().kv_cache_groups[0].kv_cache_spec
        extra = [([TARGET_WINDOW], window), ([drafter], c4a)]
    else:
        drafter = f"model.layers.{NUM_TARGET_LAYERS}.attn.swa_cache"
        extra = [([TARGET_WINDOW, drafter], window)]
    config = _kv_cache_config(local_layers)
    config.kv_cache_groups += [
        KVCacheGroupSpec(
            [name for name in names if local_layers is None or name in local_layers],
            spec,
        )
        for names, spec in extra
    ]
    return config, drafter


@pytest.mark.parametrize("drafter_is_c4a", [False, True])
def test_mtp_keeps_the_permutation_on_unless_a_drafter_layer_is_c4a(
    monkeypatch, drafter_is_c4a
):
    from vllm.v1.unified_kv.c4a_permutation import producer_c4a_permutation_active

    config = _producer_config()
    monkeypatch.setattr(ukv_config, "get_unified_kv_config", lambda: config)

    def vllm_config(method="mtp"):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=2,
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
            ),
            speculative_config=SimpleNamespace(method=method),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(num_hidden_layers=NUM_TARGET_LAYERS)
            ),
        )

    scheduler_config, drafter = _mtp_kv_cache_config(drafter_is_c4a)
    geometry = build_producer_layer_geometry(config, scheduler_config)
    assert (drafter in geometry.partial_layers) == drafter_is_c4a
    scheduler_on = producer_c4a_permutation_active(vllm_config(), scheduler_config)
    assert scheduler_on != drafter_is_c4a
    # The drafter runs on the last stage; a worker must never refuse what
    # its scheduler accepts, or the scheduler waits for a missing digest.
    stages = _stage_layers(2)
    stages[1] += [TARGET_WINDOW, drafter]
    for stage, local_layers in stages.items():
        worker_config, _ = _mtp_kv_cache_config(drafter_is_c4a, set(local_layers))
        worker_on = producer_c4a_permutation_active(vllm_config(), worker_config)
        assert worker_on == (stage == 0 or not drafter_is_c4a)
        assert worker_on or not scheduler_on
    # Other drafters need not name their layers like MTP.
    assert not producer_c4a_permutation_active(vllm_config("eagle3"), scheduler_config)
    assert not producer_c4a_permutation_active(vllm_config(), None)


class _RowNegotiator:
    """Records page-table regroupings; refuses them when ``accept`` is off."""

    def __init__(self, accept=True):
        self.accept = accept
        self.calls = []

    def permute_page_table_rows(self, prefill_request_id, swaps_by_group):
        self.calls.append((prefill_request_id, swaps_by_group))
        return self.accept


def _early_rows(first_private, block_ids):
    hits = tuple(100 + page for page in range(first_private))
    return tuple(hits + block_ids for _ in LAYERS)


@pytest.mark.parametrize("pp_size", [1, 2])
def test_early_installed_rows_follow_the_permutation(agreement, pp_size):
    from vllm.v1.unified_kv.early_install import (
        EarlyInstall,
        compare_early_rows,
        permute_rows,
    )

    num_pages = -(-1500 // 64)
    rows = _early_rows(2, tuple(range(1, 1 + num_pages - 2)))
    negotiator = _RowNegotiator()
    result = _round(
        agreement,
        pp_size=pp_size,
        negotiator=negotiator,
        early=EarlyInstall(7, rows, False),
    )
    assert result.spec.prefill_request_id == 7
    plan = result.scheduler.plan_unified_kv_producer_layout(result.request)

    swaps = plan.swaps_by_group({layer: index for index, layer in enumerate(LAYERS)})
    # Every worker regrouped exactly its own groups' rows.
    assert len(negotiator.calls) == pp_size * TP
    for worker_rank, (prefill_request_id, local) in enumerate(negotiator.calls):
        stage_groups = {
            LAYERS.index(layer) for layer in result.stages[worker_rank // TP]
        }
        assert prefill_request_id == 7 and set(local) == stage_groups
    # The scheduler mirrors it, so the handoff rows match the early ones.
    early = result.scheduler._early_peer_fetch_installs["req"]
    handoff = permute_rows(rows, swaps)
    assert early.rows == handoff != rows
    assert compare_early_rows(early.rows, handoff, set(range(len(LAYERS)))) == "same"


def test_unregrouped_rows_fail_the_request_closed(agreement):
    from vllm.v1.unified_kv.early_install import EarlyInstall

    num_pages = -(-1500 // 64)
    rows = _early_rows(2, tuple(range(1, 1 + num_pages - 2)))
    result = _round(
        agreement,
        pp_size=2,
        negotiator=_RowNegotiator(accept=False),
        early=EarlyInstall(7, rows, False),
    )
    assert not result.scheduler._c4a_permute_digests.get("req")
    with pytest.raises(C4APermutationMismatch, match="digests from ranks"):
        result.scheduler.plan_unified_kv_producer_layout(result.request)
    assert result.scheduler._early_peer_fetch_installs["req"].rows == rows
