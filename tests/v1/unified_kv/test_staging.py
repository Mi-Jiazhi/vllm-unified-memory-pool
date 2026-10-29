# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU tests for the Unified KV transient staging arena.

Covers the test list in docs/design/unified-kv-staging-workspace.md section 12.
"""

from dataclasses import replace

import pytest
import torch

from vllm.v1.unified_kv.staging import (
    NO_STAGING_SLOT,
    RetainedCapacityError,
    StagingArena,
    StagingOverflowError,
    WorkerStagingWorkspace,
    chunk_requests_to_capacity,
    compute_staging_geometry,
    staging_rows_bound,
    worker_workspace_layout,
)
from vllm.v1.unified_kv.staging_provider import (
    step_miss_page_bound,
    step_staging_rows_bound,
)

pytestmark = pytest.mark.cpu_test

# Regression configuration: storage page 16 -> 9792 padded bytes, topk 512.
PAGE_BYTES_16 = 9792
INDEX_TOPK = 512
DEFAULT_CAP = 512 * 1024 * 1024


def _geometry(
    *,
    max_model_len=32768,
    storage_block_size=16,
    page_bytes=PAGE_BYTES_16,
    num_speculative_tokens=0,
    max_decode_rows=1,
    staging_max_bytes=DEFAULT_CAP,
):
    return compute_staging_geometry(
        page_bytes=page_bytes,
        storage_block_size=storage_block_size,
        csa_main_block_size=storage_block_size * 4,
        max_model_len=max_model_len,
        index_topk=INDEX_TOPK,
        staging_max_bytes=staging_max_bytes,
        num_speculative_tokens=num_speculative_tokens,
        max_decode_rows=max_decode_rows,
    )


# ---------------------------------------------------------------------------
# Sizing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "max_model_len,expected_required",
    [
        (16384, 256),  # page bound: 16384 / 64
        (32768, 512),  # page bound == topk bound
        (65536, 512),  # topk bound: cannot select more than index_topk pages
    ],
)
def test_required_pages_is_min_of_topk_and_page_bounds(
    max_model_len, expected_required
):
    geometry = _geometry(max_model_len=max_model_len)

    assert geometry.required_pages == expected_required
    assert geometry.capacity_pages == expected_required
    assert geometry.total_bytes == expected_required * PAGE_BYTES_16


def test_speculative_rows_raise_requirement():
    """Each speculative query row carries its own top-k."""
    without = _geometry(max_model_len=65536)
    with_spec = _geometry(max_model_len=65536, num_speculative_tokens=1)

    assert without.required_pages == 512
    # 2 rows * 512 topk = 1024, still under the 1024-page context bound.
    assert with_spec.required_pages == 1024
    assert with_spec.total_bytes == 1024 * PAGE_BYTES_16


def test_fixed_decode_rows_scale_requirement():
    geometry = _geometry(
        max_model_len=65536,
        max_decode_rows=16,
    )

    assert geometry.required_pages == 8192
    assert geometry.capacity_pages == 8192


def test_speculative_rows_still_capped_by_context_length():
    geometry = _geometry(max_model_len=16384, num_speculative_tokens=7)

    # 8 rows * 512 = 4096 topk bound, but the request only has 256 pages.
    assert geometry.required_pages == 256


@pytest.mark.parametrize("storage_block_size", [16, 32, 64])
def test_geometry_resolves_for_all_storage_pages(storage_block_size):
    geometry = _geometry(storage_block_size=storage_block_size)

    assert geometry.storage_block_size == storage_block_size
    assert geometry.capacity_pages > 0
    assert geometry.total_bytes <= DEFAULT_CAP


def test_cap_does_not_scale_with_layer_count():
    """The arena is one tensor reused by sequential layers, not per-layer.

    Guards the rejected design where staging was budgeted per CSA layer, which
    cost 21x the bytes and reduced each layer's mappable pages.
    """
    geometry = _geometry()

    # Nothing in the signature admits a layer count, and capacity equals the
    # single-event requirement rather than 21x it.
    assert geometry.capacity_pages == geometry.required_pages
    assert geometry.total_bytes == geometry.required_pages * PAGE_BYTES_16
    assert geometry.total_bytes < 21 * geometry.required_pages * PAGE_BYTES_16


def test_default_cap_is_ample_for_planned_matrix():
    for max_model_len in (16384, 32768, 65536):
        geometry = _geometry(max_model_len=max_model_len)
        assert geometry.total_bytes < DEFAULT_CAP // 32


def test_unset_cap_sizes_the_arena_to_the_decode_rows():
    geometry = _geometry(
        max_model_len=262144, max_decode_rows=128, staging_max_bytes=None
    )

    assert geometry.required_pages == geometry.capacity_pages == 128 * 512
    assert geometry.max_pages_per_request == 512
    assert geometry.total_bytes == 128 * 512 * PAGE_BYTES_16
    # The 640 MiB the AgentX runs needed covers it; the old 512 MiB did not.
    assert geometry.total_bytes <= 640 * 1024 * 1024
    with pytest.raises(StagingOverflowError):
        _geometry(max_model_len=262144, max_decode_rows=128)


def test_explicit_cap_above_the_requirement_does_not_grow_the_arena():
    geometry = _geometry(
        max_model_len=262144,
        max_decode_rows=128,
        staging_max_bytes=640 * 1024 * 1024,
    )

    assert geometry.capacity_pages == 128 * 512


# ---------------------------------------------------------------------------
# Startup validation (fail closed)
# ---------------------------------------------------------------------------


def test_startup_fails_closed_and_reports_required_bytes():
    """A cap that cannot serve one request must refuse to start."""
    # Room for 10 pages, but one event needs 512.
    tiny_cap = 10 * PAGE_BYTES_16

    with pytest.raises(StagingOverflowError) as exc:
        _geometry(max_model_len=32768, staging_max_bytes=tiny_cap)

    assert exc.value.required_pages == 512
    assert exc.value.capacity_pages == 10
    # The operator needs the number to raise the cap to.
    assert str(512 * PAGE_BYTES_16) in str(exc.value)
    assert "UNIFIED_KV_STAGING_MAX_BYTES" in str(exc.value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"page_bytes": 0},
        {"storage_block_size": 0},
        {"max_model_len": 0},
        {"index_topk": 0},
        {"staging_max_bytes": 0},
        {"max_decode_rows": 0},
    ],
)
def test_non_positive_geometry_rejected(kwargs):
    base = dict(
        page_bytes=PAGE_BYTES_16,
        storage_block_size=16,
        csa_main_block_size=64,
        max_model_len=32768,
        index_topk=INDEX_TOPK,
        staging_max_bytes=DEFAULT_CAP,
    )
    base.update(kwargs)

    with pytest.raises(ValueError):
        compute_staging_geometry(**base)


def test_negative_speculative_tokens_rejected():
    with pytest.raises(ValueError):
        _geometry(num_speculative_tokens=-1)


# ---------------------------------------------------------------------------
# Token-addressed sizing (copy_mode 9)
# ---------------------------------------------------------------------------


def _token_geometry(**overrides):
    """DeepSeek V4 Pro at 128K: top-k 1024, 2048 pages of 16 rows."""
    kwargs = dict(
        page_bytes=PAGE_BYTES_16,
        storage_block_size=16,
        csa_main_block_size=64,
        max_model_len=131072,
        index_topk=1024,
        staging_max_bytes=DEFAULT_CAP,
        max_decode_rows=64,
        addressing="token",
        full_pages_per_request=4,
    )
    kwargs.update(overrides)
    return compute_staging_geometry(**kwargs)


def test_staging_rows_bound_counts_whole_pages_and_selected_rows():
    def bound(max_pages):
        return staging_rows_bound(
            topk=1024, page_rows=16, full_pages=4, max_pages=max_pages
        )

    # K whole pages of 16 rows, each holding a selected token, plus the
    # other topk - K selected tokens: topk + 15 K.
    assert bound(2048) == 1084
    # Never more than the request's pages.
    assert bound(40) == 640


def test_token_geometry_sizes_by_rows():
    geometry = _token_geometry()

    assert geometry.token_rows
    assert geometry.max_rows_per_request == 1084
    # 64 rows of 1084 tokens plus one slot of alignment, in 16-row slots.
    assert geometry.capacity_pages == -(-(64 * 1084 + 15) // 16) == 4337
    assert geometry.total_bytes == 4337 * PAGE_BYTES_16
    assert geometry.total_bytes < 41 * 1024 * 1024
    # An event's miss pages still follow the page bound, for the plan entries.
    assert geometry.event_pages == 64 * 1024
    # Page addressing needs a slot per miss page: 64 x 1024 slots.
    assert 15 * geometry.total_bytes < 64 * 1024 * PAGE_BYTES_16


def test_token_geometry_rows_follow_decode_rows_not_the_byte_budget():
    assert _token_geometry(max_decode_rows=8).capacity_pages == -(
        -(8 * 1084 + 15) // 16
    )
    # The same rows under the default 512 MiB cap and with no cap at all.
    assert (
        _token_geometry(staging_max_bytes=None).capacity_pages
        == _token_geometry().capacity_pages
        == -(-(64 * 1084 + 15) // 16)
    )
    with pytest.raises(ValueError, match="max_decode_rows"):
        _token_geometry(max_decode_rows=0)


@pytest.mark.parametrize("addressing", ["page", "token"])
def test_unset_cap_sizes_either_addressing_exactly(addressing):
    geometry = _token_geometry(addressing=addressing, staging_max_bytes=None)

    assert geometry.cap_pages == geometry.required_pages == geometry.capacity_pages
    exact = _token_geometry(
        addressing=addressing, staging_max_bytes=geometry.total_bytes
    )
    assert exact.capacity_pages == geometry.capacity_pages
    with pytest.raises(StagingOverflowError):
        _token_geometry(
            addressing=addressing, staging_max_bytes=geometry.total_bytes - 1
        )


def test_speculative_tokens_count_once_in_either_addressing():
    page = _token_geometry(
        addressing="page", num_speculative_tokens=1, staging_max_bytes=None
    )
    token = _token_geometry(num_speculative_tokens=1)

    # Two query rows per request, each with its own top-k of 1024 pages.
    assert page.required_pages == 64 * 2 * 1024
    rows = staging_rows_bound(topk=2 * 1024, page_rows=16, full_pages=4, max_pages=2048)
    assert token.max_rows_per_request == rows == 2108
    assert token.capacity_pages == -(-(64 * rows + 15) // 16)
    assert token.event_pages == 64 * 2 * 1024


def test_token_geometry_caps_rows_by_request_pages():
    geometry = _token_geometry(max_model_len=4096)

    # 64 pages of 16 rows is less than topk + 15 K.
    assert geometry.max_rows_per_request == 1024
    assert geometry.event_pages == 64 * 64


def test_token_geometry_needs_whole_pages_and_fits_the_cap():
    with pytest.raises(ValueError, match="full_pages_per_request"):
        _token_geometry(full_pages_per_request=0)
    with pytest.raises(StagingOverflowError):
        _token_geometry(staging_max_bytes=1000 * PAGE_BYTES_16)


def test_token_workspace_lays_out_plan_entries_per_partition():
    geometry = _token_geometry(max_decode_rows=2)
    workspace = WorkerStagingWorkspace(
        replace(geometry, capacity_pages=4 * geometry.capacity_pages),
        allocate=False,
        partitions=4,
    )

    assert workspace.event_capacity_pages == 137 == geometry.capacity_pages
    # Plan entries are pages, not slots.
    assert workspace.event_page_capacity == 2 * 1024
    assert workspace.partition_page_base(3) == 3 * 2 * 1024


def test_step_staging_rows_bound_sums_each_requests_bound():
    # Compressed lengths: 20 pages, 60 pages, 2000 pages of 16 rows; the
    # short ones are bounded by their pages, the long one by topk + 15 K.
    seq_lens = [20 * 16, 60 * 16 - 3, 2000 * 16]
    assert step_staging_rows_bound(seq_lens, 1, 1024, 16, 4) == (
        20 * 16 + 60 * 16 + 1084
    )


def test_deepseek_v4_page_bound_ignores_cuda_graph_padding(monkeypatch):
    """105 real decodes replayed in the 112 graph fit an arena of 105 rows.

    The p128 fault 1002: without a step bound the check charges the 7
    padding rows a full top-k each.
    """
    from types import SimpleNamespace

    from vllm.models.deepseek_v4.nvidia import flashmla
    from vllm.v1.unified_kv import staging_provider
    from vllm.v1.unified_kv.staging_provider import UnifiedKVStagingProvider

    geometry = compute_staging_geometry(
        page_bytes=PAGE_BYTES_16,
        storage_block_size=16,
        csa_main_block_size=64,
        max_model_len=65536,
        index_topk=INDEX_TOPK,
        staging_max_bytes=None,
        max_decode_rows=105,
    )
    seq_lens = (40000,) * 105 + (0,) * 7
    bound = flashmla._step_miss_page_bound(seq_lens, 1, INDEX_TOPK, 16, 4)
    assert bound == 105 * INDEX_TOPK == geometry.capacity_pages

    monkeypatch.setattr(staging_provider, "_publish_batch_step_enabled", lambda: False)
    provider = SimpleNamespace(
        _peer_fetch=SimpleNamespace(
            ready=False, check_eligible=lambda **_: None, layer_index=lambda _: 0
        ),
        _peer_fetch_request_ids=lambda requests: torch.arange(len(requests)) + 1,
        _arena=WorkerStagingWorkspace(geometry, allocate=False),
        _layer_name="layer.0",
        _peer_fetch_step_memo=None,
    )
    provider._peer_fetch_eligibility = (
        UnifiedKVStagingProvider._peer_fetch_eligibility.__get__(provider)
    )

    def preamble(step_page_bound):
        return UnifiedKVStagingProvider._peer_fetch_preamble(
            provider,
            identity=SimpleNamespace(ordinal_to_request=tuple(range(105))),
            topk_shape=(112, INDEX_TOPK),
            step_page_bound=step_page_bound,
            staging_units=1,
        )

    assert preamble(None) is None
    assert preamble(bound)[0] == 105


# ---------------------------------------------------------------------------
# Claim / dedup / lookup
# ---------------------------------------------------------------------------


def _arena(capacity_pages=8):
    geometry = compute_staging_geometry(
        page_bytes=PAGE_BYTES_16,
        storage_block_size=16,
        csa_main_block_size=64,
        max_model_len=capacity_pages * 64,
        index_topk=capacity_pages,
        staging_max_bytes=DEFAULT_CAP,
    )
    assert geometry.capacity_pages == capacity_pages
    return StagingArena(geometry, allocate=False)


def test_claim_dedups_within_one_event():
    """Several query rows selecting one page share a slot and a transfer."""
    arena = _arena()
    arena.begin_event(0)

    slots = arena.claim(0, [("r0", 3), ("r0", 3), ("r0", 3), ("r0", 4)])

    assert len(slots) == 2
    assert slots[("r0", 3)] != slots[("r0", 4)]
    assert arena.free_pages == 6
    arena.assert_invariants()


def test_claim_dedups_across_requests_by_identity_not_page_number():
    """The same page number in two requests is two different pages."""
    arena = _arena()
    arena.begin_event(0)

    slots = arena.claim(0, [("r0", 3), ("r1", 3)])

    assert len(slots) == 2
    assert slots[("r0", 3)] != slots[("r1", 3)]
    arena.assert_invariants()


def test_repeated_claim_in_same_epoch_is_idempotent():
    arena = _arena()
    arena.begin_event(0)

    first = arena.claim(0, [("r0", 1)])
    second = arena.claim(0, [("r0", 1)])

    assert first == second
    assert arena.free_pages == 7


def test_lookup_returns_slot_then_unresolved_after_release():
    arena = _arena()
    arena.begin_event(0)
    slots = arena.claim(0, [("r0", 5)])

    assert arena.lookup(0, "r0", 5) == slots[("r0", 5)]
    assert arena.lookup(0, "r0", 99) == NO_STAGING_SLOT

    arena.release_event(0)
    assert arena.lookup(0, "r0", 5) == NO_STAGING_SLOT


def test_namespaces_have_independent_slot_meaning():
    """Same numeric slot id in two namespaces is unrelated memory."""
    arena = _arena()
    arena.begin_event(0)
    arena.begin_event(1)

    arena.claim(0, [("r0", 1)])
    arena.claim(1, [("r0", 1)])

    # Distinct slots because the arena is one shared id space.
    assert arena.lookup(0, "r0", 1) != arena.lookup(1, "r0", 1)
    arena.assert_invariants()


# ---------------------------------------------------------------------------
# Overflow (never evicts)
# ---------------------------------------------------------------------------


def test_claim_overflow_fails_closed_without_claiming_anything():
    """Evicting a page the running event needs cannot make it completable."""
    arena = _arena(capacity_pages=4)
    arena.begin_event(0)

    with pytest.raises(StagingOverflowError) as exc:
        arena.claim(0, [("r0", page) for page in range(5)])

    assert exc.value.required_pages == 5
    assert exc.value.capacity_pages == 4
    # Nothing partially claimed: the arena is untouched.
    assert arena.free_pages == 4
    arena.assert_invariants()


def test_overflow_error_reports_bytes_for_raising_the_cap():
    arena = _arena(capacity_pages=2)
    arena.begin_event(0)

    with pytest.raises(StagingOverflowError) as exc:
        arena.claim(0, [("r0", 0), ("r0", 1), ("r0", 2)])

    assert str(3 * PAGE_BYTES_16) in str(exc.value)


# ---------------------------------------------------------------------------
# Epochs / staleness
# ---------------------------------------------------------------------------


def test_stale_epoch_entry_is_not_readable():
    """A late reply must not land in a slot that now holds another page."""
    arena = _arena()
    arena.begin_event(0)
    arena.claim(0, [("r0", 7)])
    stale_epoch = arena.current_epoch(0)

    arena.begin_event(0)

    assert arena.is_stale(0, stale_epoch)
    assert not arena.is_stale(0, arena.current_epoch(0))
    # The page was claimed in the previous epoch, so it reads as unresolved.
    assert arena.lookup(0, "r0", 7) == NO_STAGING_SLOT


def test_stale_entries_are_recycled_not_reused_in_place():
    arena = _arena()
    arena.begin_event(0)
    arena.claim(0, [("r0", 7)])
    assert arena.free_pages == 7

    arena.begin_event(0)
    dropped = arena.drop_stale(0)

    assert dropped == 1
    assert arena.free_pages == 8
    arena.assert_invariants()


def test_epoch_is_per_namespace():
    arena = _arena()
    arena.begin_event(0)
    arena.begin_event(0)
    arena.begin_event(1)

    assert arena.current_epoch(0) == 2
    assert arena.current_epoch(1) == 1


def test_reclaiming_a_stale_page_does_not_leak_its_slot():
    """Re-claiming the same page in a later epoch must recycle the old slot.

    Dropping the stale entry without freeing its slot leaks one slot per event.
    The arena then shrinks silently until an event that used to fit starts
    failing closed, which looks like a capacity misconfiguration rather than a
    bug. 21 events matches the C4A layer count of one decode step.
    """
    arena = _arena(capacity_pages=4)
    arena.begin_event(0)
    arena.claim(0, [("r0", 1)])
    assert arena.free_pages == 3

    for _ in range(21):
        arena.begin_event(0)
        arena.claim(0, [("r0", 1)])
        arena.assert_invariants()

    assert arena.free_pages == 3, "a slot leaked once per event"


# ---------------------------------------------------------------------------
# Lifetime
# ---------------------------------------------------------------------------


def test_release_returns_slots_and_is_recyclable():
    arena = _arena(capacity_pages=4)
    arena.begin_event(0)
    first = set(arena.claim(0, [("r0", 0), ("r0", 1)]).values())

    released = arena.release_event(0)
    assert released == 2
    assert arena.free_pages == 4

    arena.begin_event(0)
    second = set(arena.claim(0, [("r1", 0), ("r1", 1)]).values())

    # Slots are reusable across events.
    assert second == first
    arena.assert_invariants()


def test_entry_does_not_survive_two_events():
    arena = _arena()
    arena.begin_event(0)
    arena.claim(0, [("r0", 1)])
    arena.release_event(0)

    arena.begin_event(0)
    assert arena.lookup(0, "r0", 1) == NO_STAGING_SLOT
    assert arena.free_pages == arena.capacity_pages


def test_release_after_event_waits_on_recorded_event():
    """Release is gated on a device event, not on host return."""
    arena = _arena()
    arena.begin_event(0)
    arena.claim(0, [("r0", 1)])

    class _RecordingEvent:
        def __init__(self):
            self.synchronized = False

        def synchronize(self):
            self.synchronized = True

    event = _RecordingEvent()
    arena.release_after_event(0, event)

    assert event.synchronized, (
        "release_after_event must wait for the consuming kernel; releasing on "
        "host return lets the next event overwrite bytes still being read"
    )
    assert arena.free_pages == arena.capacity_pages


def test_release_event_can_target_stale_epoch():
    arena = _arena(capacity_pages=4)
    first_epoch = arena.begin_event(0)
    arena.claim(0, [("r0", 1)])
    arena.begin_event(0)
    arena.claim(0, [("r1", 2)])

    assert arena.release_event(0, first_epoch) == 1
    assert arena.lookup(0, "r1", 2) != NO_STAGING_SLOT
    assert arena.free_pages == 3


def test_invariants_detect_double_claimed_slot():
    arena = _arena()
    arena.begin_event(0)
    arena.claim(0, [("r0", 1), ("r0", 2)])
    arena.assert_invariants()

    # Corrupt the table the way a slot-allocation bug would.
    entry = arena._namespaces[0].entries[("r0", 2)]
    arena._namespaces[0].entries[("r0", 2)] = type(entry)(
        namespace_id=entry.namespace_id,
        request_id=entry.request_id,
        logical_page_id=entry.logical_page_id,
        staging_block_id=arena._namespaces[0].entries[("r0", 1)].staging_block_id,
        fetch_epoch=entry.fetch_epoch,
    )

    with pytest.raises(AssertionError, match="claimed twice"):
        arena.assert_invariants()


def test_retained_slot_survives_new_event_and_stale_cleanup():
    arena = _arena(capacity_pages=2)
    fetch_epoch = arena.begin_event(0)
    slot = arena.claim(0, [("r0", 1)])["r0", 1]

    assert arena.retain(0, "layer.0", "r0", 1, fetch_epoch) == slot
    assert arena.retain(0, "layer.0", "r0", 1, fetch_epoch) == slot
    arena.begin_event(0)
    assert arena.drop_stale(0) == 1
    assert arena.lookup_retained(0, "layer.0", "r0", 1, fetch_epoch) == slot
    assert arena.free_pages == 1
    arena.assert_invariants()


def test_reuse_retained_slot_does_not_allocate_or_fetch_again():
    arena = _arena(capacity_pages=2)
    first_epoch = arena.begin_event(0)
    slot = arena.claim(0, [("r0", 1)])["r0", 1]
    arena.retain(0, "layer.0", "r0", 1, first_epoch, 7)

    current_epoch = arena.begin_event(0)
    assert arena.reuse_retained(0, "layer.0", "r0", 1, first_epoch, 7) == slot
    assert arena.lookup(0, "r0", 1) == slot
    assert arena.current_epoch(0) == current_epoch
    assert arena.free_pages == 1

    arena.release_event(0, current_epoch)
    assert arena.lookup_retained(0, "layer.0", "r0", 1, first_epoch, 7) == slot
    arena.release_retained(0, "layer.0", "r0", 1, first_epoch, 7)
    assert arena.free_pages == arena.capacity_pages
    arena.assert_invariants()


def test_reuse_retained_pages_handles_mixed_hits_and_misses():
    arena = _arena(capacity_pages=4)
    source_epoch = arena.begin_event(0)
    slots = arena.claim(0, [("r0", 1), ("r0", 2)])
    arena.retain(0, "layer.0", "r0", 1, source_epoch, 7)
    arena.retain(0, "layer.0", "r0", 2, source_epoch, 7)
    arena.release_event(0, source_epoch)

    current_epoch = arena.begin_event(0)
    reused = arena.reuse_retained_pages(
        0,
        "layer.0",
        [("r0", 1, 7), ("r0", 3, 7), ("r0", 1, 7), ("r0", 2, 7)],
    )

    assert tuple(reused) == (("r0", 1, 7), ("r0", 2, 7))
    assert reused[("r0", 1, 7)].staging_block_id == slots[("r0", 1)]
    assert reused[("r0", 2, 7)].staging_block_id == slots[("r0", 2)]
    assert all(entry.last_access_tick == arena._event_tick for entry in reused.values())
    assert arena.lookup(0, "r0", 1) == slots[("r0", 1)]
    assert arena.lookup(0, "r0", 2) == slots[("r0", 2)]
    assert arena.lookup(0, "r0", 3) == NO_STAGING_SLOT
    assert arena.current_epoch(0) == current_epoch
    assert arena.free_pages == 2
    arena.assert_invariants()


def test_reuse_retained_pages_selects_newest_epoch_and_generation():
    arena = _arena(capacity_pages=3)
    first_epoch = arena.begin_event(0)
    first_slot = arena.claim(0, [("r0", 1)])[("r0", 1)]
    arena.retain(0, "layer.0", "r0", 1, first_epoch, 7)
    arena.release_event(0, first_epoch)

    second_epoch = arena.begin_event(0)
    second_slot = arena.claim(0, [("r0", 1)])[("r0", 1)]
    arena.retain(0, "layer.0", "r0", 1, second_epoch, 7)
    arena.release_event(0, second_epoch)

    arena.begin_event(0)
    reused = arena.reuse_retained_pages(0, "layer.0", [("r0", 1, 8), ("r0", 1, 7)])

    assert first_slot != second_slot
    assert tuple(reused) == (("r0", 1, 7),)
    assert reused[("r0", 1, 7)].key.fetch_epoch == second_epoch
    assert reused[("r0", 1, 7)].staging_block_id == second_slot
    assert arena.lookup(0, "r0", 1) == second_slot
    arena.assert_invariants()


def test_reuse_retained_pages_preserves_partial_failure_order():
    arena = _arena(capacity_pages=6)
    source_epoch = arena.begin_event(0)
    pages = [("r0", 1), ("r0", 2), ("r0", 3)]
    arena.claim(0, pages)
    for request_id, page_id in pages:
        arena.retain(0, "layer.0", request_id, page_id, source_epoch)
    arena.release_event(0, source_epoch)
    retained = arena.lookup_retained_pages(
        0, "layer.0", [("r0", 1, 0), ("r0", 2, 0), ("r0", 3, 0)]
    )

    current_epoch = arena.begin_event(0)
    conflicting_slot = arena.claim(0, [("r0", 2)])[("r0", 2)]
    assert conflicting_slot != retained[("r0", 2, 0)].staging_block_id

    with pytest.raises(RuntimeError, match="already mapped"):
        arena.reuse_retained_pages(
            0, "layer.0", [("r0", 1, 0), ("r0", 2, 0), ("r0", 3, 0)]
        )

    assert retained[("r0", 1, 0)].key in arena._retained
    assert arena._retained[retained[("r0", 1, 0)].key].last_access_tick == (
        arena._event_tick
    )
    assert arena._retained[retained[("r0", 2, 0)].key].last_access_tick == (
        arena._event_tick
    )
    assert arena._retained[retained[("r0", 3, 0)].key].last_access_tick < (
        arena._event_tick
    )
    assert arena.lookup(0, "r0", 1) == retained[("r0", 1, 0)].staging_block_id
    assert arena.lookup(0, "r0", 2) == conflicting_slot
    assert arena.lookup(0, "r0", 3) == NO_STAGING_SLOT

    assert arena.release_event(0, current_epoch) == 2
    assert arena.lookup(0, "r0", 1) == NO_STAGING_SLOT
    assert arena.lookup(0, "r0", 2) == NO_STAGING_SLOT
    assert arena.retained_pages == 3
    arena.assert_invariants()


def test_retained_budget_evicts_inactive_lru_page():
    arena = StagingArena(
        _arena(capacity_pages=3).geometry,
        allocate=False,
        retained_max_pages=2,
    )
    first_epoch = arena.begin_event(0)
    arena.claim(0, [("r0", 1), ("r0", 2)])
    arena.retain(0, "layer.0", "r0", 1, first_epoch)
    arena.retain(0, "layer.0", "r0", 2, first_epoch)
    arena.release_event(0, first_epoch)

    second_epoch = arena.begin_event(0)
    arena.claim(0, [("r0", 3)])
    arena.retain(0, "layer.0", "r0", 3, second_epoch)

    assert arena.retained_pages == 2
    assert arena.lookup_retained(0, "layer.0", "r0", 1, first_epoch) < 0
    assert arena.lookup_retained(0, "layer.0", "r0", 2, first_epoch) >= 0
    assert arena.lookup_retained(0, "layer.0", "r0", 3, second_epoch) >= 0


def test_retained_ttl_releases_inactive_page():
    arena = StagingArena(
        _arena(capacity_pages=2).geometry,
        allocate=False,
        retained_ttl_events=2,
    )
    first_epoch = arena.begin_event(0)
    arena.claim(0, [("r0", 1)])
    arena.retain(0, "layer.0", "r0", 1, first_epoch)
    arena.release_event(0, first_epoch)

    arena.begin_event(0)
    assert arena.retained_pages == 1
    arena.begin_event(0)
    assert arena.retained_pages == 0
    assert arena.free_pages == arena.capacity_pages


def test_retained_budget_does_not_evict_active_page():
    arena = StagingArena(
        _arena(capacity_pages=2).geometry,
        allocate=False,
        retained_max_pages=1,
    )
    epoch = arena.begin_event(0)
    arena.claim(0, [("r0", 1), ("r0", 2)])
    arena.retain(0, "layer.0", "r0", 1, epoch)

    with pytest.raises(RetainedCapacityError):
        arena.retain(0, "layer.0", "r0", 2, epoch)


def test_retained_ownership_uses_shared_capacity_without_eviction():
    arena = _arena(capacity_pages=2)
    fetch_epoch = arena.begin_event(0)
    arena.claim(0, [("r0", 1)])
    arena.retain(0, "layer.0", "r0", 1, fetch_epoch)
    arena.begin_event(0)

    with pytest.raises(StagingOverflowError):
        arena.claim(0, [("r1", 2), ("r1", 3)])

    assert arena.lookup_retained(0, "layer.0", "r0", 1, fetch_epoch) != NO_STAGING_SLOT
    assert arena.free_pages == 1
    arena.assert_invariants()


def test_retained_key_is_layer_safe_for_same_page_identity():
    arena = _arena(capacity_pages=3)
    first_epoch = arena.begin_event(0)
    first_slot = arena.claim(0, [("r0", 1)])["r0", 1]
    arena.retain(0, "layer.0", "r0", 1, first_epoch)

    second_epoch = arena.begin_event(0)
    second_slot = arena.claim(0, [("r0", 1)])["r0", 1]
    arena.retain(0, "layer.1", "r0", 1, second_epoch)

    assert first_slot != second_slot
    assert arena.lookup_retained(0, "layer.0", "r0", 1, first_epoch) == first_slot
    assert arena.lookup_retained(0, "layer.1", "r0", 1, second_epoch) == second_slot
    assert arena.release_retained(0, "layer.0", "r0", 1, first_epoch)
    assert arena.lookup_retained(0, "layer.1", "r0", 1, second_epoch) == second_slot
    arena.assert_invariants()


# ---------------------------------------------------------------------------
# Request-aligned chunking
# ---------------------------------------------------------------------------


def test_chunking_is_request_aligned_and_each_chunk_fits():
    counts = [("r0", 3), ("r1", 3), ("r2", 3), ("r3", 1)]

    chunks = chunk_requests_to_capacity(counts, capacity_pages=7)

    assert chunks == [["r0", "r1"], ["r2", "r3"]]
    by_id = dict(counts)
    for chunk in chunks:
        assert sum(by_id[r] for r in chunk) <= 7
    # No request is split across chunks.
    flat = [r for chunk in chunks for r in chunk]
    assert flat == [r for r, _ in counts]
    assert len(flat) == len(set(flat))


def test_chunking_exact_fit_uses_one_chunk():
    chunks = chunk_requests_to_capacity([("r0", 4), ("r1", 4)], capacity_pages=8)

    assert chunks == [["r0", "r1"]]


def test_single_request_over_capacity_fails_closed():
    """A request larger than the arena cannot be served by splitting it."""
    with pytest.raises(StagingOverflowError) as exc:
        chunk_requests_to_capacity([("r0", 9)], capacity_pages=8)

    assert exc.value.required_pages == 9
    assert exc.value.capacity_pages == 8


def test_chunking_rejects_bad_inputs():
    with pytest.raises(ValueError):
        chunk_requests_to_capacity([("r0", 1)], capacity_pages=0)
    with pytest.raises(ValueError):
        chunk_requests_to_capacity([("r0", -1)], capacity_pages=4)


def test_chunking_empty_batch():
    assert chunk_requests_to_capacity([], capacity_pages=4) == []


# ---------------------------------------------------------------------------
# Buffer allocation
# ---------------------------------------------------------------------------


def test_arena_allocates_one_contiguous_tensor():
    geometry = _geometry(max_model_len=1024)
    arena = StagingArena(geometry, device="cpu")

    assert arena.buffer is not None
    assert arena.buffer.is_contiguous()
    assert arena.buffer.shape == (geometry.capacity_pages, PAGE_BYTES_16)
    assert arena.buffer.dtype == torch.uint8


def test_arena_can_skip_allocation_for_planning():
    arena = StagingArena(_geometry(max_model_len=1024), allocate=False)

    assert arena.buffer is None
    assert arena.capacity_pages > 0


# ---------------------------------------------------------------------------
# Worker staging workspace
# ---------------------------------------------------------------------------


def _workspace(capacity_pages=4, *, allocate=False):
    geometry = _geometry(max_model_len=capacity_pages * 64)
    assert geometry.capacity_pages == capacity_pages
    return WorkerStagingWorkspace(geometry, device="cpu", allocate=allocate)


def test_worker_staging_workspace_reserves_consecutive_ranges():
    workspace = _workspace()
    epoch = workspace.begin_event(0)

    assert workspace.reserve(0, epoch, 2) == range(0, 2)
    assert workspace.reserve(0, epoch, 1) == range(2, 3)
    assert workspace.capacity_pages == 4
    assert workspace.total_bytes == 4 * PAGE_BYTES_16
    assert workspace.free_pages == 1


def test_worker_staging_workspace_overflow_does_not_move_cursor():
    workspace = _workspace()
    epoch = workspace.begin_event(0)
    workspace.reserve(0, epoch, 3)

    with pytest.raises(StagingOverflowError):
        workspace.reserve(0, epoch, 2)

    assert workspace.free_pages == 1
    assert workspace.reserve(0, epoch, 1) == range(3, 4)


def test_worker_staging_workspace_serializes_namespaces():
    workspace = _workspace()
    first_epoch = workspace.begin_event(0)
    workspace.reserve(0, first_epoch, 1)

    with pytest.raises(RuntimeError, match="already owned"):
        workspace.begin_event(1)

    assert workspace.release_event(0, first_epoch) == 1
    second_namespace_epoch = workspace.begin_event(1)
    assert second_namespace_epoch == 1
    workspace.reserve(1, second_namespace_epoch, 2)
    assert workspace.release_event(1, second_namespace_epoch) == 2

    assert workspace.begin_event(0) == first_epoch + 1
    assert workspace.is_stale(0, first_epoch)


def test_worker_staging_workspace_wrong_token_does_not_release():
    workspace = _workspace()
    epoch = workspace.begin_event(0)
    workspace.reserve(0, epoch, 2)

    with pytest.raises(RuntimeError, match="does not own the arena"):
        workspace.release_event(1, epoch)
    with pytest.raises(RuntimeError, match="does not own the arena"):
        workspace.release_event(0, epoch + 1)
    assert workspace.free_pages == 2
    with pytest.raises(RuntimeError, match="already owned"):
        workspace.begin_event(1)

    assert workspace.release_event(0, epoch) == 2
    assert workspace.free_pages == workspace.capacity_pages


def test_worker_staging_workspace_release_waits_once():
    workspace = _workspace()
    epoch = workspace.begin_event(0)
    workspace.reserve(0, epoch, 2)

    class _CountingEvent:
        def __init__(self):
            self.synchronize_calls = 0

        def synchronize(self):
            self.synchronize_calls += 1

    event = _CountingEvent()
    workspace.release_after_event(0, event, epoch)

    assert event.synchronize_calls == 1
    assert workspace.free_pages == workspace.capacity_pages


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA events")
@pytest.mark.parametrize("stream_ordered", [True, False])
def test_worker_staging_workspace_stream_release_fences_the_next_claim(
    stream_ordered,
):
    geometry = _geometry(max_model_len=4 * 64)
    workspace = WorkerStagingWorkspace(geometry, device="cpu", partitions=2)
    readers = torch.cuda.Stream()
    epoch = workspace.begin_event(0)
    with torch.cuda.stream(readers):
        torch.cuda._sleep(200_000_000)
    workspace.release_after_stream(0, epoch, readers)
    fence = workspace._fence_events[0]
    # Released without a host wait: the readers are still running.
    assert fence is not None and not fence.query()
    workspace.release_event(0, workspace.begin_event(0))  # partition 1

    workspace.begin_event(0, stream_ordered=stream_ordered)  # partition 0 again
    if stream_ordered:
        assert not fence.query()
        claimed = torch.cuda.Event()
        claimed.record(torch.cuda.current_stream())
        # The claiming stream waits for the readers on the device.
        assert not claimed.query()
    else:
        assert fence.query()
    torch.cuda.synchronize()
    assert not workspace._fence_pending[0]


def test_worker_workspace_layout_keeps_the_event_budget():
    assert worker_workspace_layout(6, 2) == (12, 2)
    # Finer units hold the same events, rounded up to whole units.
    assert worker_workspace_layout(6, 2, 4) == (12, 4)
    assert worker_workspace_layout(6, 2, 5) == (15, 5)


def test_worker_staging_workspace_claims_spans_of_partitions():
    geometry = _geometry(max_model_len=8 * 64)
    workspace = WorkerStagingWorkspace(geometry, device="cpu", partitions=4)
    assert workspace.event_capacity_pages == 2
    assert workspace.units_for_pages(0) == 1
    assert workspace.units_for_pages(3) == 2
    assert workspace.units_for_pages(99) == 4

    first = workspace.begin_event(0, units=2)
    assert workspace.current_partition == 0
    assert workspace.span_pages(0) == 4
    assert workspace.reserve(0, first, 4) == range(0, 4)
    with pytest.raises(StagingOverflowError):
        workspace.reserve(0, first, 1)
    assert workspace.next_partition == 2

    workspace.release_event(0, workspace.begin_event(0))  # partition 2
    # Two partitions from 3 would run past the end: the span starts over.
    assert workspace.next_span(2) == range(0, 2)
    with pytest.raises(RuntimeError, match="already owned"):
        workspace.begin_event(1, units=2)
    assert workspace.release_event(0, first) == 4
    assert workspace.begin_event(1, units=2) == 1
    assert workspace.partition_slot_base(workspace.current_partition) == 0
    assert workspace.next_partition == 2


def test_step_miss_page_bound_caps_each_request_by_its_pages():
    # 130 tokens span 3 pages; 2000 tokens span 32, capped by the selections.
    assert step_miss_page_bound([130, 2000], 1, 4, 64) == 3 + 4
    assert step_miss_page_bound([130, 2000], 2, 4, 64) == 3 + 8


def test_worker_staging_workspace_zero_page_event_releases_owner():
    workspace = _workspace()
    epoch = workspace.begin_event(0)

    assert workspace.reserve(0, epoch, 0) == range(0, 0)
    assert workspace.free_pages == workspace.capacity_pages
    assert workspace.release_event(0, epoch) == 0
    assert workspace.begin_event(1) == 1


def test_worker_staging_workspace_keeps_backing_buffer_stable():
    workspace = _workspace(allocate=True)
    buffer = workspace.buffer
    assert buffer is not None
    data_ptr = buffer.data_ptr()

    epoch = workspace.begin_event(0)
    workspace.reserve(0, epoch, workspace.capacity_pages)
    workspace.release_event(0, epoch)
    workspace.begin_event(1)

    assert workspace.buffer is buffer
    assert workspace.buffer.data_ptr() == data_ptr
    assert workspace.buffer.is_contiguous()
    assert workspace.buffer.shape == (workspace.capacity_pages, PAGE_BYTES_16)
