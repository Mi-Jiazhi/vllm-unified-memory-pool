# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only archive contract, boundary selection, and source tracking tests."""

from dataclasses import FrozenInstanceError, replace

import msgspec
import pytest

from vllm.v1.unified_kv.archive import (
    UKV_ARCHIVE_ACCEPT,
    UKV_ARCHIVE_ACK,
    UKV_ARCHIVE_CANCEL,
    UKV_ARCHIVE_DONE,
    UKV_ARCHIVE_DRAINED,
    UKV_ARCHIVE_OFFER,
    UKV_ARCHIVE_REJECT,
    ArchiveGroupSpec,
    ArchivePage,
    ArchivePlan,
    ArchiveSourceMirror,
    plan_archive_pages,
)

pytestmark = pytest.mark.cpu_test


def _plan():
    return ArchivePlan(
        archive_id="archive:0",
        producer_request_id="producer-request",
        consumer_request_id="consumer-request",
        prefill_request_id=7,
        request_generation=1,
        consumer_generation=2,
        handoff_epoch=3,
        producer_engine_id="producer-engine",
        consumer_engine_id="consumer-engine",
        tp_size=2,
        tp_rank=1,
        num_tokens=8,
        num_prompt_tokens=4,
        token_ids=tuple(range(8)),
        block_hashes=(b"hash0", b"hash1"),
        hash_block_size=4,
        hash_fingerprint="sha256_cbor:4:seed0",
        pages=(
            ArchivePage("full", 0, "producer", 11),
            ArchivePage("full", 1, "decode", 22),
        ),
    )


def _mirror(conserve_pool=True, generation=1):
    return ArchiveSourceMirror(
        request_generation=generation,
        handoff_epoch=3,
        producer_pages_by_layer={"a": (11, 12, 13, 14), "b": (21, 22, 23, 24)},
        conserve_pool=conserve_pool,
    )


def test_archive_mirror_preserves_first_invalidation_reason():
    mirror = _mirror()
    mirror.complete_swap("a", 1, 0, 10, request_generation=1)
    assert not mirror.valid
    assert "swap_owner" in mirror.invalid_reason
    assert "blocks=12,11" in mirror.invalid_reason
    first = mirror.invalid_reason
    mirror.invalidate("later_failure")
    assert mirror.invalid_reason == first


def test_archive_planner_reports_first_required_gap():
    diagnostics = {}
    assert plan_archive_pages(
        groups=(ArchiveGroupSpec(0, ("a",), 4),),
        decode_block_ids_by_group=((1, -1, 3),),
        producer_block_ids_by_layer={"a": (11, -1)},
        computed_tokens=12,
        hash_tokens=12,
        min_tokens=4,
        producer_computed_tokens=8,
        diagnostics=diagnostics,
    ) == (0, ())
    assert diagnostics["first_gap"] == {
        "boundary": 12,
        "layer": "a",
        "group": 0,
        "page": 1,
        "block_size": 4,
        "decode_block": -1,
        "producer_block": -1,
        "producer_limit": 8,
    }


def test_archive_plan_msgpack_roundtrip():
    plan = _plan()
    payload = msgspec.msgpack.decode(msgspec.msgpack.encode(plan.to_wire()))
    assert ArchivePlan.from_wire(payload) == plan
    assert type(payload["block_hashes"][0]) is bytes
    payload["token_ids"][0] = 99
    assert plan.token_ids[0] == 0
    with pytest.raises(FrozenInstanceError):
        plan.tp_rank = 0
    with pytest.raises(FrozenInstanceError):
        plan.pages[0].block_id = 9
    with pytest.raises(FrozenInstanceError):
        ArchiveGroupSpec(0, ("full",), 4).block_size = 8


def test_archive_notification_prefixes_are_distinct():
    prefixes = (
        UKV_ARCHIVE_OFFER,
        UKV_ARCHIVE_ACCEPT,
        UKV_ARCHIVE_REJECT,
        UKV_ARCHIVE_DONE,
        UKV_ARCHIVE_ACK,
        UKV_ARCHIVE_CANCEL,
        UKV_ARCHIVE_DRAINED,
    )
    assert len(set(prefixes)) == 7
    assert all(prefix.startswith(b"UKV_ARCHIVE_") for prefix in prefixes)
    assert all(prefix.endswith(b":") for prefix in prefixes)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("archive_id", ""),
        ("producer_request_id", None),
        ("consumer_request_id", 1),
        ("producer_engine_id", b"producer"),
        ("consumer_engine_id", ""),
        ("prefill_request_id", 0),
        ("prefill_request_id", "7"),
        ("request_generation", -1),
        ("request_generation", True),
        ("consumer_generation", -1),
        ("handoff_epoch", -1),
        ("handoff_epoch", 3.0),
        ("tp_size", 0),
        ("tp_rank", -1),
        ("tp_rank", 2),
        ("num_tokens", 0),
        ("num_tokens", 7),
        ("num_tokens", "8"),
        ("num_prompt_tokens", -1),
        ("num_prompt_tokens", 9),
        ("token_ids", [0] * 7),
        ("token_ids", [True] * 8),
        ("token_ids", [-1] * 8),
        ("token_ids", "01234567"),
        ("block_hashes", [b"hash0"]),
        ("block_hashes", [b"hash0", b"hash1", b"extra"]),
        ("block_hashes", [b"hash0", "not-bytes"]),
        ("block_hashes", [b"hash0", [1, 2, 3]]),
        ("block_hashes", [b"hash0", b""]),
        ("block_hashes", b"not-an-array"),
        ("hash_block_size", 0),
        ("hash_block_size", True),
        ("hash_fingerprint", ""),
        ("pages", []),
        ("pages", {}),
        ("pages", [None]),
    ],
)
def test_archive_plan_rejects_malformed_wire_fields(field, value):
    payload = _plan().to_wire()
    payload[field] = value
    with pytest.raises(ValueError):
        ArchivePlan.from_wire(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("layer_name", ""),
        ("logical_page", -1),
        ("logical_page", True),
        ("source", "gap"),
        ("source", None),
        ("block_id", 0),
        ("block_id", -1),
        ("block_id", None),
        ("block_id", True),
        ("block_id", "11"),
    ],
)
def test_archive_plan_rejects_malformed_wire_pages(field, value):
    payload = _plan().to_wire()
    payload["pages"][0][field] = value
    with pytest.raises(ValueError):
        ArchivePlan.from_wire(payload)


def test_archive_plan_rejects_duplicate_page_even_with_different_source():
    payload = _plan().to_wire()
    payload["pages"].append(
        {"layer_name": "full", "logical_page": 0, "source": "decode", "block_id": 2}
    )
    with pytest.raises(ValueError, match="duplicate"):
        ArchivePlan.from_wire(payload)


@pytest.mark.parametrize("kind", ["missing", "extra", "page_missing", "page_extra"])
def test_archive_plan_requires_exact_wire_fields(kind):
    payload = _plan().to_wire()
    if kind == "missing":
        del payload["consumer_generation"]
    elif kind == "extra":
        payload["unknown"] = 1
    elif kind == "page_missing":
        del payload["pages"][0]["source"]
    else:
        payload["pages"][0]["group_id"] = 0
    with pytest.raises(ValueError, match="fields"):
        ArchivePlan.from_wire(payload)


@pytest.mark.parametrize("payload", [None, [], "bad"])
def test_archive_plan_rejects_non_mapping(payload):
    with pytest.raises(ValueError):
        ArchivePlan.from_wire(payload)


def test_archive_plan_validates_before_sending():
    plan = replace(_plan(), token_ids=list(range(8)))
    with pytest.raises(ValueError, match="token_ids"):
        plan.to_wire()
    plan = replace(_plan(), pages=(ArchivePage("full", 0, "decode", 0),))
    with pytest.raises(ValueError, match="block_id"):
        plan.validate()
    replace(
        _plan(), request_generation=0, consumer_generation=0, handoff_epoch=0
    ).validate()


@pytest.mark.parametrize(
    ("computed", "hash_tokens", "expected"), [(35, 35, 24), (48, 35, 24)]
)
def test_archive_planner_uses_lcm_after_hash_truncation(
    computed, hash_tokens, expected
):
    tokens, pages = plan_archive_pages(
        groups=(ArchiveGroupSpec(0, ("a",), 6), ArchiveGroupSpec(1, ("b",), 8)),
        decode_block_ids_by_group=((1, 2, 3, 4, 5, 6, 7, 8), (10, 11, 12, 13, 14, 15)),
        producer_block_ids_by_layer={},
        computed_tokens=computed,
        hash_tokens=hash_tokens,
        scheduler_block_size=4,
    )
    assert tokens == expected
    assert [(page.layer_name, page.logical_page) for page in pages] == [
        ("a", 0),
        ("a", 1),
        ("a", 2),
        ("a", 3),
        ("b", 0),
        ("b", 1),
        ("b", 2),
    ]


def test_archive_planner_includes_scheduler_alignment():
    tokens, pages = plan_archive_pages(
        groups=(ArchiveGroupSpec(0, ("compressed",), 8),),
        decode_block_ids_by_group=((1, 2, 3, 4, 5),),
        producer_block_ids_by_layer={},
        computed_tokens=40,
        hash_tokens=40,
        scheduler_block_size=12,
    )
    assert tokens == 24
    assert len(pages) == 3


def test_archive_planner_combines_full_decode_and_per_layer_producer_sources():
    tokens, pages = plan_archive_pages(
        groups=(ArchiveGroupSpec(0, ("a", "b"), 4),),
        decode_block_ids_by_group=((-1, 2, 3),),
        producer_block_ids_by_layer={"a": (11, 12), "b": (21, 22)},
        computed_tokens=12,
        hash_tokens=12,
        producer_computed_tokens=8,
    )
    assert tokens == 12
    assert pages == (
        ArchivePage("a", 0, "producer", 11),
        ArchivePage("a", 1, "decode", 2),
        ArchivePage("a", 2, "decode", 3),
        ArchivePage("b", 0, "producer", 21),
        ArchivePage("b", 1, "decode", 2),
        ArchivePage("b", 2, "decode", 3),
    )


def test_archive_planner_full_gap_requires_every_layer():
    tokens, pages = plan_archive_pages(
        groups=(ArchiveGroupSpec(0, ("a", "b"), 4),),
        decode_block_ids_by_group=((1, 0, 3),),
        producer_block_ids_by_layer={"a": (11, 12), "b": (21, 0)},
        computed_tokens=12,
        hash_tokens=12,
        producer_computed_tokens=8,
    )
    assert tokens == 4
    assert pages == (ArchivePage("a", 0, "decode", 1), ArchivePage("b", 0, "decode", 1))


@pytest.mark.parametrize(("producer_limit", "expected"), [(None, 0), (7, 4), (8, 8)])
def test_archive_planner_does_not_trust_partial_producer_tail(producer_limit, expected):
    tokens, pages = plan_archive_pages(
        groups=(ArchiveGroupSpec(0, ("a",), 4),),
        decode_block_ids_by_group=((-1, -1),),
        producer_block_ids_by_layer={"a": (11, 12)},
        computed_tokens=8,
        hash_tokens=8,
        producer_computed_tokens=producer_limit,
    )
    assert tokens == expected
    assert len(pages) == expected // 4


@pytest.mark.parametrize("missing_head", [0, -1])
def test_archive_planner_swa_dropped_head_is_not_a_gap(missing_head):
    tokens, pages = plan_archive_pages(
        groups=(ArchiveGroupSpec(0, ("swa",), 4, sliding_window=6),),
        decode_block_ids_by_group=((missing_head, missing_head, 3, 4),),
        producer_block_ids_by_layer={},
        computed_tokens=16,
        hash_tokens=16,
    )
    assert tokens == 16
    assert pages == (
        ArchivePage("swa", 2, "decode", 3),
        ArchivePage("swa", 3, "decode", 4),
    )


def test_archive_planner_swa_required_tail_gap_fails_closed():
    assert plan_archive_pages(
        groups=(ArchiveGroupSpec(0, ("swa",), 4, sliding_window=6),),
        decode_block_ids_by_group=((0, 0, 0, 4),),
        producer_block_ids_by_layer={},
        computed_tokens=16,
        hash_tokens=16,
    ) == (0, ())


def test_archive_planner_swa_falls_back_to_recoverable_boundary():
    tokens, pages = plan_archive_pages(
        groups=(ArchiveGroupSpec(0, ("swa",), 4, sliding_window=6),),
        decode_block_ids_by_group=((0, 2, 3, 0),),
        producer_block_ids_by_layer={},
        computed_tokens=16,
        hash_tokens=16,
    )
    assert tokens == 12
    assert pages == (
        ArchivePage("swa", 1, "decode", 2),
        ArchivePage("swa", 2, "decode", 3),
    )


@pytest.mark.parametrize("window", [1, 2, 4, 5, 9, 33])
@pytest.mark.parametrize("use_eagle", [False, True])
def test_archive_swa_tail_matches_native_hit_count(window, use_eagle):
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    tokens, pages = plan_archive_pages(
        groups=(ArchiveGroupSpec(0, ("swa",), 4, sliding_window=window),),
        decode_block_ids_by_group=((1, 2, 3, 4, 5),),
        producer_block_ids_by_layer={},
        computed_tokens=20,
        hash_tokens=20,
        scheduler_block_size=16,
        use_eagle=use_eagle,
    )
    assert tokens == 16
    end = 4 + int(use_eagle)
    need = max(1, SlidingWindowManager._contiguous_blocks_for_hit(window, 4, use_eagle))
    assert [page.logical_page for page in pages] == list(range(max(0, end - need), end))


@pytest.mark.parametrize(("computed", "hash_tokens"), [(19, 20), (20, 19)])
def test_archive_planner_eagle_lookahead_must_have_kv_and_hash(computed, hash_tokens):
    tokens, pages = plan_archive_pages(
        groups=(ArchiveGroupSpec(0, ("swa",), 4, sliding_window=6),),
        decode_block_ids_by_group=((0, 2, 3, 4, 5),),
        producer_block_ids_by_layer={},
        computed_tokens=computed,
        hash_tokens=hash_tokens,
        use_eagle=True,
    )
    assert tokens == 12
    assert [page.logical_page for page in pages] == [1, 2, 3]


def test_archive_planner_full_and_swa_share_the_same_recoverable_boundary():
    tokens, pages = plan_archive_pages(
        groups=(
            ArchiveGroupSpec(0, ("full",), 8),
            ArchiveGroupSpec(1, ("swa",), 4, sliding_window=6),
        ),
        decode_block_ids_by_group=((1, 2, 3), (0, 0, 3, 4, 5, 0)),
        producer_block_ids_by_layer={},
        computed_tokens=24,
        hash_tokens=24,
    )
    assert tokens == 16
    assert pages == (
        ArchivePage("full", 0, "decode", 1),
        ArchivePage("full", 1, "decode", 2),
        ArchivePage("swa", 2, "decode", 3),
        ArchivePage("swa", 3, "decode", 4),
    )


@pytest.mark.parametrize(("computed", "expected"), [(15, 8), (16, 16), (17, 16)])
def test_archive_planner_excludes_uncomputed_sample_and_partial_block(
    computed, expected
):
    tokens, pages = plan_archive_pages(
        groups=(ArchiveGroupSpec(0, ("full",), 8),),
        decode_block_ids_by_group=((1, 2, 3),),
        producer_block_ids_by_layer={},
        computed_tokens=computed,
        hash_tokens=24,
    )
    assert tokens == expected
    assert len(pages) == expected // 8


def test_archive_planner_uses_group_id_not_spec_position():
    tokens, pages = plan_archive_pages(
        groups=(ArchiveGroupSpec(2, ("c",), 8), ArchiveGroupSpec(0, ("a",), 4)),
        decode_block_ids_by_group=((1, 2), (), (9,)),
        producer_block_ids_by_layer={},
        computed_tokens=8,
        hash_tokens=8,
    )
    assert tokens == 8
    assert pages == (
        ArchivePage("c", 0, "decode", 9),
        ArchivePage("a", 0, "decode", 1),
        ArchivePage("a", 1, "decode", 2),
    )


def test_archive_planner_only_accepts_boundaries_strictly_above_minimum():
    assert plan_archive_pages(
        groups=(ArchiveGroupSpec(0, ("full",), 4),),
        decode_block_ids_by_group=((1, 2, 0),),
        producer_block_ids_by_layer={},
        computed_tokens=12,
        hash_tokens=12,
        min_tokens=8,
    ) == (0, ())


def test_archive_planner_empty_groups_and_zero_tokens():
    assert plan_archive_pages(
        groups=(),
        decode_block_ids_by_group=(),
        producer_block_ids_by_layer={},
        computed_tokens=0,
        hash_tokens=0,
    ) == (0, ())
    assert plan_archive_pages(
        groups=(ArchiveGroupSpec(0, ("full",), 4),),
        decode_block_ids_by_group=((),),
        producer_block_ids_by_layer={},
        computed_tokens=0,
        hash_tokens=0,
    ) == (0, ())


@pytest.mark.parametrize(
    "overrides",
    [
        {"groups": []},
        {"groups": (None,)},
        {"groups": (ArchiveGroupSpec(1, ("a",), 4),)},
        {"groups": (ArchiveGroupSpec(-1, ("a",), 4),)},
        {"groups": (ArchiveGroupSpec(0, (), 4),)},
        {"groups": (ArchiveGroupSpec(0, ("",), 4),)},
        {"groups": (ArchiveGroupSpec(0, ("a", "a"), 4),)},
        {"groups": (ArchiveGroupSpec(0, ("a",), 0),)},
        {"groups": (ArchiveGroupSpec(0, ("a",), True),)},
        {"groups": (ArchiveGroupSpec(0, ("a",), 4, 0),)},
        {"groups": (ArchiveGroupSpec(0, ("a",), 4), ArchiveGroupSpec(0, ("b",), 4))},
        {
            "groups": (ArchiveGroupSpec(0, ("a",), 4), ArchiveGroupSpec(1, ("a",), 4)),
            "decode_block_ids_by_group": ((1,), (2,)),
        },
        {"decode_block_ids_by_group": ((True,),)},
        {"decode_block_ids_by_group": ([1],)},
        {"producer_block_ids_by_layer": {"a": [11]}},
        {"producer_block_ids_by_layer": {"unknown": (11,)}},
        {"scheduler_block_size": 0},
        {"computed_tokens": -1},
        {"hash_tokens": True},
        {"min_tokens": -1},
        {"use_eagle": 1},
        {"producer_computed_tokens": -1},
    ],
)
def test_archive_planner_rejects_invalid_shapes_and_specs(overrides):
    kwargs = dict(
        groups=(ArchiveGroupSpec(0, ("a",), 4),),
        decode_block_ids_by_group=((1,),),
        producer_block_ids_by_layer={},
        computed_tokens=4,
        hash_tokens=4,
    )
    kwargs.update(overrides)
    with pytest.raises(ValueError):
        plan_archive_pages(**kwargs)


def test_archive_mirror_tracks_chained_swaps_per_layer():
    mirror = _mirror()
    mirror.mark_decode_owned("a", (0,), request_generation=1, handoff_epoch=3)
    mirror.complete_swap("a", 1, 0, 10, request_generation=1)
    assert mirror.snapshot()["a"] == (12, -1, 13, 14)
    mirror.complete_swap("a", 2, 1, 11, request_generation=1)
    assert mirror.snapshot()["a"] == (12, 13, -1, 14)
    mirror.complete_swap("a", 0, 2, 12, request_generation=1)
    assert mirror.snapshot() == {"a": (-1, 13, 12, 14), "b": (21, 22, 23, 24)}
    assert mirror.valid


def test_archive_mirror_duplicate_completion_does_not_swap_twice():
    mirror = _mirror()
    mirror.mark_decode_owned("a", (0,), request_generation=1, handoff_epoch=3)
    mirror.complete_swap("a", 1, 0, 10, request_generation=1)
    mirror.complete_swap("a", 2, 1, 11, request_generation=1)
    expected = mirror.snapshot()
    mirror.complete_swap("a", 1, 0, 10, request_generation=1)
    mirror.complete_swap("a", 2, 1, 11, request_generation=1)
    assert mirror.snapshot() == expected
    assert mirror.valid


def test_archive_mirror_same_sequence_can_cover_disjoint_swaps():
    mirror = _mirror()
    mirror.mark_decode_owned("a", (0, 2), request_generation=1, handoff_epoch=3)
    mirror.complete_swap("a", 1, 0, 10, request_generation=1)
    mirror.complete_swap("a", 3, 2, 10, request_generation=1)
    mirror.mark_decode_owned("b", (0,), request_generation=1, handoff_epoch=3)
    mirror.complete_swap("b", 1, 0, 10, request_generation=1)
    assert mirror.snapshot() == {"a": (12, -1, 14, -1), "b": (22, -1, 23, 24)}


@pytest.mark.parametrize("sequence", [9, 10])
def test_archive_mirror_conflicting_or_old_sequence_invalidates(sequence):
    mirror = _mirror()
    mirror.mark_decode_owned("a", (0,), request_generation=1, handoff_epoch=3)
    mirror.complete_swap("a", 1, 0, 10, request_generation=1)
    mirror.complete_swap("a", 2, 1, sequence, request_generation=1)
    assert not mirror.valid
    assert mirror.snapshot() == {}


def test_archive_mirror_same_pair_at_a_new_sequence_is_not_deduplicated():
    mirror = _mirror()
    mirror.mark_decode_owned("a", (0,), request_generation=1, handoff_epoch=3)
    mirror.complete_swap("a", 1, 0, 10, request_generation=1)
    mirror.complete_swap("a", 0, 1, 11, request_generation=1)
    mirror.complete_swap("a", 1, 0, 12, request_generation=1)
    assert mirror.snapshot()["a"] == (12, -1, 13, 14)


@pytest.mark.parametrize(
    ("layer", "incoming", "victim", "sequence"),
    [
        ("unknown", 1, 0, 10),
        ("a", 0, 0, 10),
        ("a", -1, 0, 10),
        ("a", 4, 0, 10),
        ("a", 1, 4, 10),
        ("a", 1, 0, -1),
        ("a", 1, 0, True),
        ("a", True, 0, 10),
        ("a", 0, 1, 10),
        ("a", 1, 2, 10),
    ],
)
def test_archive_mirror_bad_swap_fails_closed(layer, incoming, victim, sequence):
    mirror = _mirror()
    mirror.mark_decode_owned("a", (0,), request_generation=1, handoff_epoch=3)
    mirror.complete_swap(layer, incoming, victim, sequence, request_generation=1)
    assert not mirror.valid
    assert mirror.snapshot() == {}
    mirror.complete_swap("a", 1, 0, 11, request_generation=1)
    assert not mirror.valid


def test_archive_mirror_missing_completion_is_not_reconstructed():
    mirror = _mirror()
    mirror.mark_decode_owned("a", (0,), request_generation=1, handoff_epoch=3)
    # If 1 -> 0 was not delivered, page 1 still incorrectly appears P-owned.
    mirror.complete_swap("a", 2, 1, 11, request_generation=1)
    assert not mirror.valid
    assert mirror.snapshot() == {}


@pytest.mark.parametrize("event", ["swap", "warm"])
def test_archive_mirror_generation_mismatch_does_not_change_other_mirror(event):
    old = _mirror(generation=1)
    current = _mirror(generation=2)
    expected = current.snapshot()
    if event == "swap":
        old.complete_swap("a", 1, 0, 10, request_generation=2)
    else:
        old.mark_decode_owned("a", (0,), request_generation=2, handoff_epoch=3)
    assert not old.valid
    assert current.valid
    assert current.snapshot() == expected


def test_archive_mirror_warm_epoch_mismatch_fails_closed():
    mirror = _mirror()
    mirror.mark_decode_owned("a", (0,), request_generation=1, handoff_epoch=4)
    assert not mirror.valid


def test_archive_mirror_warm_repeats_do_not_erase_written_back_source():
    mirror = _mirror()
    mirror.mark_decode_owned("a", (0, 0), request_generation=1, handoff_epoch=3)
    mirror.mark_decode_owned("a", (0,), request_generation=1, handoff_epoch=3)
    mirror.complete_swap("a", 1, 0, 10, request_generation=1)
    mirror.mark_decode_owned("a", (0, 0, 2, 2), request_generation=1, handoff_epoch=3)
    assert mirror.snapshot()["a"] == (12, -1, -1, 14)
    assert mirror.valid


def test_archive_mirror_late_unseen_warm_event_fails_closed():
    mirror = _mirror()
    mirror.mark_decode_owned("a", (0,), request_generation=1, handoff_epoch=3)
    mirror.complete_swap("a", 1, 0, 10, request_generation=1)
    mirror.mark_decode_owned("a", (1,), request_generation=1, handoff_epoch=3)
    assert not mirror.valid


@pytest.mark.parametrize("pages", [(4,), (-1,), (True,), [0], (0, 4)])
def test_archive_mirror_bad_warm_pages_fail_closed(pages):
    mirror = _mirror()
    mirror.mark_decode_owned("a", pages, request_generation=1, handoff_epoch=3)
    assert not mirror.valid
    assert mirror.snapshot() == {}


def test_archive_mirror_non_conservation_preserves_static_sources():
    mirror = _mirror(conserve_pool=False)
    expected = mirror.snapshot()
    mirror.complete_swap("a", 1, 0, 10, request_generation=1)
    assert mirror.valid
    assert mirror.snapshot() == expected
    mirror.mark_decode_owned("a", (0,), request_generation=1, handoff_epoch=3)
    assert mirror.snapshot()["a"] == (-1, 12, 13, 14)


def test_archive_mirror_snapshots_do_not_alias_internal_rows():
    mirror = _mirror()
    snapshot = mirror.snapshot()
    mirror.mark_decode_owned("a", (0,), request_generation=1, handoff_epoch=3)
    assert snapshot["a"] == (11, 12, 13, 14)
    snapshot["a"] = (99,)
    assert mirror.snapshot()["a"] == (-1, 12, 13, 14)


@pytest.mark.parametrize(
    "rows", [{"a": (1, 1)}, {"a": (True,)}, {"a": (-2,)}, {"": (1,)}]
)
def test_archive_mirror_bad_initial_sources_fail_closed(rows):
    mirror = ArchiveSourceMirror(
        request_generation=1,
        handoff_epoch=3,
        producer_pages_by_layer=rows,
        conserve_pool=True,
    )
    assert not mirror.valid
    assert mirror.snapshot() == {}


def test_archive_mirror_null_is_not_decode_owned():
    mirror = ArchiveSourceMirror(
        request_generation=1,
        handoff_epoch=3,
        producer_pages_by_layer={"a": (0, 11)},
        conserve_pool=True,
    )
    assert mirror.valid
    mirror.mark_decode_owned("a", (0,), request_generation=1, handoff_epoch=3)
    assert mirror.valid
    assert mirror.snapshot() == {"a": (0, 11)}
    mirror.complete_swap("a", 1, 0, 10, request_generation=1)
    assert not mirror.valid


def test_restore_plan_carries_no_tokens_and_may_be_empty():
    plan = replace(
        _plan(),
        kind="restore",
        num_tokens=4,
        token_ids=(),
        block_hashes=(),
        hash_block_size=1,
        pages=(),
    )
    assert (
        ArchivePlan.from_wire(
            msgspec.msgpack.decode(msgspec.msgpack.encode(plan.to_wire()))
        )
        == plan
    )
    for change in (
        dict(token_ids=tuple(range(4))),
        dict(num_tokens=8),
        dict(kind="unknown"),
    ):
        with pytest.raises(ValueError):
            replace(plan, **change).validate()
    with pytest.raises(ValueError, match="non-empty"):
        replace(_plan(), pages=()).validate()


def test_restore_plan_may_carry_a_generated_tail():
    plan = replace(
        _plan(),
        kind="restore",
        num_prompt_tokens=4,
        num_tokens=8,
        token_ids=(4, 5, 6, 7),
        block_hashes=(),
        group_layers=(("layer.0", "layer.1"),),
    )
    wire = msgspec.msgpack.decode(msgspec.msgpack.encode(plan.to_wire()))
    assert ArchivePlan.from_wire(wire) == plan
    assert plan.representatives() == {"layer.0": "layer.0", "layer.1": "layer.0"}
    # Only the tokens past the prompt, and no hashes: the producer hashes them.
    with pytest.raises(ValueError, match="past the prompt"):
        replace(plan, token_ids=tuple(range(8))).validate()
    with pytest.raises(ValueError, match="no hashes"):
        replace(plan, block_hashes=(b"h0", b"h1")).validate()
    with pytest.raises(ValueError, match="one layer group"):
        replace(plan, group_layers=(("layer.0",), ("layer.0", "layer.1"))).validate()
