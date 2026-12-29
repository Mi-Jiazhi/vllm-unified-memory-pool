# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Decode-side compact miss-page kernels (§6, §16).

Two independent references pin the kernels down. The compact page layout is
checked against the host planner op, and the token-index translation is checked
against the host-mediated CPU path that already ships: the fast path is only
correct if FlashMLA cannot tell the two apart, so the comparison is element-wise
on ``staging_token_indices``/``staging_token_counts`` rather than on a summary.

The layout contract is that compact array position *is* the staging block, so
there is deliberately no page-to-staging map to test; the tests below assert
that absence instead of tolerating it.
"""

import random

import pytest
import torch

from vllm.v1.unified_kv import staging_provider
from vllm.v1.unified_kv.residency import ResidencyKey
from vllm.v1.unified_kv.staging import StagingArenaGeometry, WorkerStagingWorkspace
from vllm.v1.unified_kv.staging_fetch import StagingPageGeometry
from vllm.v1.unified_kv.staging_provider import (
    UnifiedKVStagingProvider,
    _PeerFetchPageSlots,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

BLOCK = 16
PAGE_BYTES = 9792
PAYLOAD_BYTES = 9344
UNSELECTED = -1
LAYER = "model.layers.0.attn"


@pytest.fixture(scope="module")
def ext():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        unified_kv_mps_worker,
    )

    try:
        return unified_kv_mps_worker.load_extension()
    except RuntimeError as error:
        pytest.skip(str(error))


@pytest.fixture(scope="module")
def device():
    torch.accelerator.set_device_index(0)
    return torch.device("cuda:0")


# --- host references --------------------------------------------------------


def host_plan(topk, remote_valid, token_to_request, num_requests):
    """Compact page layout, via the host planner op the wheel ships."""
    rows = []
    pages = []
    for row in range(topk.shape[0]):
        for col in range(topk.shape[1]):
            if not remote_valid[row, col]:
                continue
            index = int(topk[row, col])
            if index < 0:
                continue
            rows.append(row)
            pages.append(index // BLOCK)
    selected = torch.tensor(
        [[row, page] for row, page in zip(rows, pages, strict=True)],
        dtype=torch.int64,
    ).reshape(-1, 2)
    offsets, page_ids, _ = staging_provider._unified_kv_staging_plan(
        selected, token_to_request.to(torch.int64), num_requests
    )
    return offsets, page_ids


def host_staging_indices(topk, remote_valid, token_to_request, offsets, page_ids):
    """Token positions in staging space, by direct lookup in the compact list."""
    num_tokens, width = topk.shape
    indices = torch.full((num_tokens, width), UNSELECTED, dtype=torch.int32)
    counts = torch.zeros(num_tokens, dtype=torch.int32)
    for row in range(num_tokens):
        request = int(token_to_request[row])
        begin, end = int(offsets[request]), int(offsets[request + 1])
        window = page_ids[begin:end].tolist()
        written = 0
        for col in range(width):
            if not remote_valid[row, col]:
                continue
            index = int(topk[row, col])
            if index < 0:
                continue
            slot = begin + window.index(index // BLOCK)
            indices[row, written] = slot * BLOCK + index % BLOCK
            written += 1
        counts[row] = written
    return indices, counts


# --- input generation -------------------------------------------------------


def token_ordinals(labels):
    """Batch request ordinals in first-appearance order, as the provider does."""
    seen: dict[str, int] = {}
    ordinals = []
    for label in labels:
        ordinal = seen.setdefault(label, len(seen))
        ordinals.append(ordinal)
    return torch.tensor(ordinals, dtype=torch.int32), len(seen)


def random_case(rng):
    """One randomized decode step: masks, padding, duplicates, shared rows."""
    num_requests = rng.randint(1, 6)
    num_tokens = rng.randint(1, 20)
    width = rng.choice([8, 16, 32, 48])
    context_pages = rng.randint(1, 40)

    labels = [f"r{rng.randrange(num_requests)}" for _ in range(num_tokens)]
    ordinals, num_requests = token_ordinals(labels)
    topk = torch.full((num_tokens, width), -1, dtype=torch.int32)
    is_remote = torch.zeros((num_tokens, width), dtype=torch.bool)
    is_valid = torch.zeros(num_tokens, dtype=torch.bool)
    for row in range(num_tokens):
        is_valid[row] = rng.random() < 0.85
        for col in range(width):
            if rng.random() < 0.6:
                # Repeated page ids across and within rows are the norm, not an
                # edge case: neighbouring query rows select overlapping context.
                topk[row, col] = rng.randrange(context_pages) * BLOCK + rng.randrange(
                    BLOCK
                )
                is_remote[row, col] = rng.random() < 0.5
    return labels, ordinals, num_requests, topk, is_remote, is_valid


def run_kernels(ext, device, *, topk, is_remote, is_valid, ordinals, num_requests):
    """The two decode kernels, wired exactly as the provider wires them."""
    remote_valid = is_remote & is_valid.unsqueeze(1)
    request_ids = torch.arange(1, num_requests + 1, dtype=torch.int64)
    offsets, page_ids, total = ext.build_and_publish_plan(
        topk.to(device),
        remote_valid.to(device),
        is_valid.to(device),
        ordinals.to(device),
        request_ids.to(device),
        num_requests,
        BLOCK,
        1,
        0,
    )
    indices, counts = ext.map_staging_token_indices(
        topk.to(device),
        remote_valid.to(device),
        is_valid.to(device),
        ordinals.to(device),
        offsets,
        page_ids,
        BLOCK,
    )
    return offsets, page_ids, int(total.item()), indices, counts


# --- the CPU path the fast path must be indistinguishable from --------------


class _CompletedTicket:
    def wait(self, timeout_s=None):
        pass

    def close(self):
        pass


class _RecordingBackend:
    """Records the pages the host-mediated path would have READ."""

    def __init__(self):
        self.pages = []
        self.layer_geometries = {
            LAYER: StagingPageGeometry(
                storage_block_size=BLOCK,
                payload_bytes=PAYLOAD_BYTES,
                source_slot_bytes=PAGE_BYTES,
                destination_slot_bytes=PAGE_BYTES,
            )
        }

    def submit_batch(self, pages):
        self.pages.extend(pages)
        return _CompletedTicket()

    def finish_requests(self, finished_req_ids):
        pass


def cpu_path(device, *, capacity_pages, labels, topk, is_remote, is_valid):
    """``remote_indices``/``remote_lens`` from the shipping CPU conversion."""
    workspace = WorkerStagingWorkspace(
        StagingArenaGeometry(
            capacity_pages=capacity_pages,
            page_bytes=PAGE_BYTES,
            storage_block_size=BLOCK,
            required_pages=capacity_pages,
            cap_pages=capacity_pages,
        ),
        device=device,
    )
    backend = _RecordingBackend()
    provider = UnifiedKVStagingProvider(
        arena=workspace,
        fetch_backend=backend,
        layer_name=LAYER,
        namespace_id=3,
        geometry=backend.layer_geometries[LAYER],
        retention_enabled=False,
    )
    prepared = provider.submit(
        req_ids=torch.zeros(len(labels), dtype=torch.int32, device=device),
        is_valid=is_valid.to(device),
        topk_indices=topk.to(device),
        is_remote=is_remote.to(device),
        storage_block_size=BLOCK,
        token_request_ids=tuple(labels),
    )
    return provider, backend, prepared


# --- tests ------------------------------------------------------------------


def test_compact_plan_matches_host_planner(ext, device):
    """Randomized equivalence against the host planner op."""
    rng = random.Random(20260810)
    for _ in range(200):
        labels, ordinals, num_requests, topk, is_remote, is_valid = random_case(rng)
        remote_valid = is_remote & is_valid.unsqueeze(1)
        expected_offsets, expected_pages = host_plan(
            topk, remote_valid, ordinals, num_requests
        )
        offsets, page_ids, total, _, _ = run_kernels(
            ext,
            device,
            topk=topk,
            is_remote=is_remote,
            is_valid=is_valid,
            ordinals=ordinals,
            num_requests=num_requests,
        )

        assert total == expected_pages.numel()
        assert torch.equal(offsets.cpu(), expected_offsets.to(torch.int32))
        assert torch.equal(page_ids[:total].cpu(), expected_pages.to(torch.int32))
        # The last offset is the total, so a request that misses nothing owns an
        # empty range rather than being absent from the CSR array.
        assert int(offsets[-1].item()) == total
        for request in range(num_requests):
            begin, end = int(offsets[request]), int(offsets[request + 1])
            pages = page_ids[begin:end]
            assert torch.all(pages[1:] > pages[:-1])


def widened_row_masks(topk, remote_valid, is_valid, ordinals, num_requests, k):
    """copy_mode 9 row masks of the compact plan, the K most selected partial
    pages of each request widened whole (lower position on ties). A page's
    count is every selection of it by the request's valid rows, local ones
    and duplicates included."""
    full = (1 << BLOCK) - 1
    masks = [{} for _ in range(num_requests)]
    counts = [{} for _ in range(num_requests)]
    for row in range(topk.shape[0]):
        if not is_valid[row]:
            continue
        request = int(ordinals[row])
        for col in range(topk.shape[1]):
            index = int(topk[row, col])
            if index < 0:
                continue
            page = index // BLOCK
            counts[request][page] = counts[request].get(page, 0) + 1
            if remote_valid[row, col]:
                masks[request][page] = masks[request].get(page, 0) | (
                    1 << (index % BLOCK)
                )
    expected = []
    for request in range(num_requests):
        page_masks = dict(sorted(masks[request].items()))
        ranked = sorted(
            (page for page, mask in page_masks.items() if mask != full),
            key=lambda page: (-counts[request][page], page),
        )
        for page in ranked[:k]:
            page_masks[page] = full
        expected.extend(page_masks.values())
    return expected


@pytest.mark.parametrize("full_pages", [1, 2, 4, 8, 9, 12])
def test_row_mask_widening_matches_reference(ext, device, full_pages):
    """Randomized widening against the reference, ties included: small
    contexts make equal counts the norm. K above 8 takes the multi-pass path."""
    rng = random.Random(20261029 + full_pages)
    capacity = 4096
    masks = torch.zeros(capacity, dtype=torch.int64, device=device)
    whole = torch.zeros(capacity, dtype=torch.uint8, device=device)
    for trial in range(100):
        _, ordinals, num_requests, topk, is_remote, is_valid = random_case(rng)
        remote_valid = is_remote & is_valid.unsqueeze(1)
        _, _, total = ext.build_and_publish_plan(
            topk.to(device),
            remote_valid.to(device),
            is_valid.to(device),
            ordinals.to(device),
            torch.arange(1, num_requests + 1, dtype=torch.int64, device=device),
            num_requests,
            BLOCK,
            # Distinct rounds: the selected counts are tagged by fetch_seq.
            10_000 + 1000 * full_pages + trial,
            0,
            row_masks_out=masks,
            full_pages_per_request=full_pages,
            whole_pages_out=whole,
        )
        expected = widened_row_masks(
            topk, remote_valid, is_valid, ordinals, num_requests, full_pages
        )
        total = int(total.item())
        assert total == len(expected)
        actual = [m & 0xFFFFFFFFFFFFFFFF for m in masks[:total].cpu().tolist()]
        assert actual == expected, f"trial {trial}"
        full = (1 << BLOCK) - 1
        assert whole[:total].cpu().tolist() == [int(m == full) for m in expected]


def test_staging_token_indices_match_cpu_conversion(ext, device):
    """Element-wise equality with the CPU path's remote_indices/remote_lens."""
    rng = random.Random(20260811)
    trials = 0
    while trials < 40:
        labels, ordinals, num_requests, topk, is_remote, is_valid = random_case(rng)
        remote_valid = is_remote & is_valid.unsqueeze(1)
        _, expected_pages = host_plan(topk, remote_valid, ordinals, num_requests)
        capacity_pages = max(int(expected_pages.numel()), 1)
        provider, backend, prepared = cpu_path(
            device,
            capacity_pages=capacity_pages,
            labels=labels,
            topk=topk,
            is_remote=is_remote,
            is_valid=is_valid,
        )
        try:
            _, _, total, indices, counts = run_kernels(
                ext,
                device,
                topk=topk,
                is_remote=is_remote,
                is_valid=is_valid,
                ordinals=ordinals,
                num_requests=num_requests,
            )
            assert total == len(backend.pages)
            assert torch.equal(counts, prepared.remote_lens)
            assert torch.equal(indices.unsqueeze(1), prepared.remote_indices)
        finally:
            provider.abort(prepared)
        trials += 1


def test_one_case_maps_pages_locally_and_into_staging(ext, device):
    """One conversion validates both address translations (§16).

    Local attention resolves a logical page through the block table into a
    physical block; staging attention resolves the same logical page through the
    compact list, where position ``i`` denotes staging block ``i``. Both must
    hold for the same selection, and the two must be independent: the local
    block table is a permutation with holes, so a staging index that accidentally
    followed it would not be dense.
    """
    # Row 0 and row 1 belong to "rb" (ordinal 0), row 2 to "ra" (ordinal 1), so
    # the ordinal order differs from the label order and one request owns two
    # query rows. Row 3 is masked out entirely, and "rc" therefore misses
    # nothing while still occupying a CSR slot.
    labels = ["rb", "rb", "ra", "rc"]
    ordinals, num_requests = token_ordinals(labels)
    assert num_requests == 3

    topk = torch.full((4, 8), -1, dtype=torch.int32)
    is_remote = torch.zeros((4, 8), dtype=torch.bool)
    is_valid = torch.tensor([True, True, True, False])
    # (row, col) -> token index. Page 5 is selected twice inside row 0 and again
    # in row 1; page 2 is local in row 0 and remote in row 1.
    selections = {
        (0, 0): 5 * BLOCK + 3,
        (0, 2): 5 * BLOCK + 9,
        (0, 5): 1 * BLOCK + 0,
        (1, 1): 5 * BLOCK + 3,
        (1, 4): 9 * BLOCK + 15,
        (2, 0): 4 * BLOCK + 7,
        (2, 3): 2 * BLOCK + 1,
        (3, 0): 7 * BLOCK + 2,
    }
    local_only = {(0, 6): 2 * BLOCK + 4}
    for (row, col), index in selections.items():
        topk[row, col] = index
        is_remote[row, col] = True
    for (row, col), index in local_only.items():
        topk[row, col] = index

    remote_valid = is_remote & is_valid.unsqueeze(1)
    offsets, page_ids, total, indices, counts = run_kernels(
        ext,
        device,
        topk=topk,
        is_remote=is_remote,
        is_valid=is_valid,
        ordinals=ordinals,
        num_requests=num_requests,
    )

    # Ordinal 0 ("rb") misses pages {1, 5, 9}, ordinal 1 ("ra") misses {2, 4},
    # ordinal 2 ("rc") misses nothing because its only row is masked.
    assert offsets.cpu().tolist() == [0, 3, 5, 5]
    assert page_ids[:total].cpu().tolist() == [1, 5, 9, 2, 4]

    expected_indices, expected_counts = host_staging_indices(
        topk, remote_valid, ordinals, offsets.cpu(), page_ids[:total].cpu()
    )
    assert torch.equal(counts.cpu(), expected_counts)
    assert torch.equal(indices.cpu(), expected_indices)
    # Padding stays padding: the tail past the count is the sentinel, and a
    # masked row contributes nothing at all.
    assert counts.cpu().tolist() == [3, 2, 2, 0]
    assert torch.all(indices[3] == UNSELECTED)
    for row, count in enumerate(counts.cpu().tolist()):
        assert torch.all(indices[row, count:] == UNSELECTED)

    # The same logical pages, resolved locally through a block table that is
    # neither dense nor ordered.
    block_table = {
        0: {1: 41, 2: 7, 5: 19, 9: 3},
        1: {2: 88, 4: 12},
    }
    compact = page_ids[:total].cpu().tolist()
    offsets_host = offsets.cpu().tolist()
    for row in range(topk.shape[0]):
        request = int(ordinals[row])
        written = 0
        for col in range(topk.shape[1]):
            index = int(topk[row, col])
            if index < 0 or not bool(is_valid[row]):
                continue
            page, offset = index // BLOCK, index % BLOCK
            local_slot = block_table[request][page] * BLOCK + offset
            if not bool(is_remote[row, col]):
                # A locally resident selection is only ever addressed through
                # the block table; it must not appear in staging space.
                assert local_slot // BLOCK == block_table[request][page]
                continue
            begin = offsets_host[request]
            end = offsets_host[request + 1]
            position = begin + compact[begin:end].index(page)
            assert int(indices[row, written]) == position * BLOCK + offset
            # Independent tables for the same page: staging positions are dense
            # over the batch, local blocks are not.
            assert position != block_table[request][page]
            written += 1
        assert written == int(counts[row])
    assert sorted(compact) != sorted(block_table[0][page] for page in block_table[0]), (
        "the compact list must not be the local block table"
    )


def test_compact_position_is_the_only_page_to_staging_map(ext, device):
    """§1/§15: the staging slot is the array position, so no map exists."""
    labels = ["ra", "rb", "ra"]
    ordinals, num_requests = token_ordinals(labels)
    topk = torch.full((3, 8), -1, dtype=torch.int32)
    is_remote = torch.zeros((3, 8), dtype=torch.bool)
    is_valid = torch.ones(3, dtype=torch.bool)
    for row, index in enumerate((6 * BLOCK + 1, 2 * BLOCK + 5, 3 * BLOCK + 2)):
        topk[row, 0] = index
        is_remote[row, 0] = True

    offsets, page_ids, total, _, _ = run_kernels(
        ext,
        device,
        topk=topk,
        is_remote=is_remote,
        is_valid=is_valid,
        ordinals=ordinals,
        num_requests=num_requests,
    )

    resolver = _PeerFetchPageSlots(
        namespace_id=3,
        ordinal_to_request=("ra", "rb"),
        generation_by_ordinal=(4, 5),
        request_page_offsets=offsets,
        logical_page_ids=page_ids,
        total_pages=torch.tensor([total], dtype=torch.int32, device=device),
    )
    table = resolver()

    # Every input to the resolution is either the compact plan or per-request
    # identity; nothing names a staging slot, and the resolved slots are exactly
    # the array positions.
    assert [slot for _, slot in table] == list(range(total))
    assert table == (
        (ResidencyKey(3, "ra", 3, 4), 0),
        (ResidencyKey(3, "ra", 6, 4), 1),
        (ResidencyKey(3, "rb", 2, 5), 2),
    )
    fields = set(_PeerFetchPageSlots.__dataclass_fields__)
    assert fields == {
        "namespace_id",
        "ordinal_to_request",
        "generation_by_ordinal",
        "request_page_offsets",
        "logical_page_ids",
        "total_pages",
        "staging_slot_base",
        # Token-addressed staging: only whole pages own a slot, by ordinal.
        "whole_pages",
    }

    # Token-addressed: the j-th whole page of the plan owns slot j.
    whole = torch.tensor([1, 0, 1], dtype=torch.uint8, device=device)
    token_table = _PeerFetchPageSlots(
        namespace_id=3,
        ordinal_to_request=("ra", "rb"),
        generation_by_ordinal=(4, 5),
        request_page_offsets=offsets,
        logical_page_ids=page_ids,
        total_pages=torch.tensor([total], dtype=torch.int32, device=device),
        staging_slot_base=7,
        whole_pages=whole,
    )()
    assert token_table == (
        (ResidencyKey(3, "ra", 3, 4), 7),
        (ResidencyKey(3, "rb", 2, 5), 8),
    )


def test_published_request_carries_ids_offsets_and_pages(ext, device):
    """The wire carries the producer ids and the compact arrays, nothing else."""
    max_requests = ext.max_batch_requests()
    max_pages = ext.max_miss_pages()
    # Field offsets follow from the negotiated capacities, so this reads the
    # published struct without restating its size.
    ids_offset = 16
    offsets_offset = ids_offset + 8 * max_requests
    pages_offset = offsets_offset + 4 * (max_requests + 1)
    assert pages_offset + 4 * max_pages <= ext.request_bytes()

    labels = ["ra", "rb", "ra"]
    ordinals, num_requests = token_ordinals(labels)
    topk = torch.full((3, 8), -1, dtype=torch.int32)
    is_remote = torch.zeros((3, 8), dtype=torch.bool)
    is_valid = torch.ones(3, dtype=torch.bool)
    for row, index in enumerate((6 * BLOCK + 1, 2 * BLOCK + 5, 3 * BLOCK + 2)):
        topk[row, 0] = index
        is_remote[row, 0] = True
    remote_valid = is_remote & is_valid.unsqueeze(1)
    prefill_request_ids = torch.tensor([7001, 7002], dtype=torch.int64)

    control_ptr = ext.alloc_device(ext.control_bytes(), device.index)
    request_ptr = ext.alloc_device(ext.request_bytes(), device.index)
    try:
        control = ext.view_bytes(control_ptr, ext.control_bytes(), device.index)
        request = ext.view_bytes(request_ptr, ext.request_bytes(), device.index)
        offsets, page_ids, total = ext.build_and_publish_plan(
            topk.to(device),
            remote_valid.to(device),
            is_valid.to(device),
            ordinals.to(device),
            prefill_request_ids.to(device),
            num_requests,
            BLOCK,
            11,
            5,
            control_ptr,
            request_ptr,
            0,
        )
        torch.accelerator.synchronize(device)
        total = int(total.item())
        wire = request.cpu()
        header = wire[:16].view(torch.int32).tolist()
        wire_ids = wire[ids_offset : ids_offset + 8 * num_requests].view(torch.int64)
        wire_offsets = wire[
            offsets_offset : offsets_offset + 4 * (num_requests + 1)
        ].view(torch.int32)
        wire_pages = wire[pages_offset : pages_offset + 4 * total].view(torch.int32)

        assert header[0] == 11 and header[1] == 5 and header[2] == num_requests
        assert torch.equal(wire_ids, prefill_request_ids)
        assert torch.equal(wire_offsets, offsets.cpu())
        assert torch.equal(wire_pages, page_ids[:total].cpu())
        # Publication is a release store on request_ready, and it is the last
        # thing the kernel does: the payload above is what the producer reads.
        assert ext.read_control(control_ptr)[0] == 1
        assert ext.read_control(control_ptr)[2] == 0

        # The consumer only writes the slot again once the producer has released
        # it, so a second publish reuses the same words.
        control[:4].view(torch.int32).zero_()
        torch.accelerator.synchronize(device)
        ext.build_and_publish_plan(
            topk.to(device),
            remote_valid.to(device),
            is_valid.to(device),
            ordinals.to(device),
            prefill_request_ids.to(device),
            num_requests,
            BLOCK,
            12,
            6,
            control_ptr,
            request_ptr,
            0,
        )
        torch.accelerator.synchronize(device)
        header = request.cpu()[:16].view(torch.int32).tolist()
        assert header[0] == 12 and header[1] == 6
        assert ext.read_control(control_ptr)[0] == 1
    finally:
        ext.free_device(request_ptr)
        ext.free_device(control_ptr)


def test_capacity_overflow_faults(ext, device):
    """More miss pages than the request buffer holds must fault, not truncate.

    The kernel records UKV_FAULT_CAPACITY_OVERFLOW in the control block and
    suppresses publication instead of trapping: a trap would tear down the
    whole CUDA context for a condition local to one decode step's batch.
    """
    block = 16
    capacity = ext.max_miss_pages()
    # Two requests, each missing more than half the capacity, so the total
    # overflows the request buffer while every individual page id stays in
    # range.
    per_request = capacity // 2 + 100
    width = 64
    rows_per_request = (per_request + width - 1) // width
    num_tokens = 2 * rows_per_request

    topk = torch.full((num_tokens, width), -1, dtype=torch.int32)
    ordinals = torch.zeros(num_tokens, dtype=torch.int32)
    for request in range(2):
        for row in range(rows_per_request):
            token_row = request * rows_per_request + row
            ordinals[token_row] = request
            for col in range(width):
                page = row * width + col
                if page < per_request:
                    topk[token_row, col] = page * block
    is_remote = topk >= 0
    is_valid = torch.ones(num_tokens, dtype=torch.bool)

    control_ptr = ext.alloc_device(ext.control_bytes(), device.index)
    request_ptr = ext.alloc_device(ext.request_bytes(), device.index)
    try:
        ext.build_and_publish_plan(
            topk.to(device),
            is_remote.to(device),
            is_valid.to(device),
            ordinals.to(device),
            torch.tensor([1, 2], dtype=torch.int64, device=device),
            2,
            block,
            1,
            0,
            control_ptr,
            request_ptr,
            0,
        )
        torch.accelerator.synchronize(device)
        ready, _, fault_code, _ = ext.read_control(control_ptr)
        # UKV_FAULT_CAPACITY_OVERFLOW == 11; nothing may be published.
        assert fault_code == 11
        assert ready == 0
    finally:
        ext.free_device(request_ptr)
        ext.free_device(control_ptr)
