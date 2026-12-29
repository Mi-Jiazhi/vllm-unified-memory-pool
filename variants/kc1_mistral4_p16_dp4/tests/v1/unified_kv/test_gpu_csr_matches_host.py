# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""The GPU miss CSR and the host bitmap grouping must agree exactly.

Two independent implementations compute the same thing today:

* ``ukv_mark/count/publish_miss_pages_kernel`` (csrc/unified_kv_peer_fetch)
  builds a per-request bitmap on the GPU and emits a CSR of sorted, distinct
  miss pages -- this is what the staging arena is packed against.
* ``group_pages_by_request`` (csrc/unified_kv_lru) rebuilds the same bitmap on
  the host so the admission worker can plan.

``admit_plan`` resolves each remap's compact staging slot by prefix-summing the
host miss lists and binary-searching within them. That is only valid while the
two agree bit for bit: if they ever diverge, a remap's compact slot addresses
the WRONG staging bytes, and the admitted page is filled with another page's
KV. Nothing traps -- it is silent numerical corruption, which is why the
equality needs a test of its own rather than being left implicit.
"""

import pytest
import torch

from vllm.v1.unified_kv.worker_lru import cpp_worker_lru_module

CPP = cpp_worker_lru_module()

# Sentinel for "not selected" / "not a miss" in the host-side page tensors.
UNSELECTED_SLOT = -1
STORAGE_BLOCK_SIZE = 8


def _peer_fetch_ext():
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            unified_kv_mps_worker as mps_worker,
        )

        return mps_worker.load_extension()
    except Exception:
        return None


EXT = _peer_fetch_ext()
MAX_PAGES = (
    int(EXT.bitmap_words_per_request() * 32)
    if EXT is not None and hasattr(EXT, "bitmap_words_per_request")
    else 16384
)
pytestmark = pytest.mark.skipif(
    CPP is None or EXT is None or not torch.cuda.is_available(),
    reason="needs both unified_kv extensions and a GPU",
)


def _gpu_miss_csr(topk, is_remote, is_valid, token_to_request, num_requests):
    """Miss pages per request, as the peer-fetch publish kernels emit them."""
    prefill_ids = torch.arange(num_requests, dtype=torch.int64, device=topk.device)
    offsets, page_ids, total = EXT.build_and_publish_plan(
        topk,
        is_remote,
        is_valid,
        token_to_request,
        prefill_ids,
        num_requests,
        STORAGE_BLOCK_SIZE,
        1,  # fetch_seq
        0,  # layer_index
        0,  # control_ptr: 0 keeps this off the wire
        0,  # request_ptr
        1000,  # slot_wait_iters
        0,  # debug_ptr
        0,  # staging_slot_base
    )
    offsets = offsets.cpu()
    page_ids = page_ids.cpu()
    per_request = [
        page_ids[offsets[r] : offsets[r + 1]].tolist() for r in range(num_requests)
    ]
    return per_request, int(total.cpu()[0])


def _host_miss_lists(topk, is_remote, is_valid, token_to_request, num_requests):
    """Miss pages per request, as the admission worker's grouping computes them.

    The worker receives page ids already reduced from token indices, with the
    sentinel marking entries that are not selected or not remote.
    """
    pages = torch.div(topk, STORAGE_BLOCK_SIZE, rounding_mode="floor").to(torch.int32)
    remote_pages = torch.where(
        is_remote, pages, torch.full_like(pages, UNSELECTED_SLOT)
    )
    _selected, missed = CPP.group_pages_by_request(
        pages, remote_pages, token_to_request, is_valid, num_requests
    )
    return [list(m) for m in missed]


def _case(
    num_tokens,
    topk_width,
    num_requests,
    max_token_index,
    remote_frac,
    seed,
    invalid_rows=(),
):
    device = torch.device("cuda:0")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    topk = torch.randint(
        0,
        max_token_index,
        (num_tokens, topk_width),
        dtype=torch.int32,
        generator=generator,
    ).to(device)
    is_remote = (
        torch.rand(num_tokens, topk_width, generator=generator) < remote_frac
    ).to(device)
    is_valid = torch.ones(num_tokens, dtype=torch.bool)
    for row in invalid_rows:
        is_valid[row] = False
    is_valid = is_valid.to(device)
    token_to_request = (torch.arange(num_tokens, dtype=torch.int32) % num_requests).to(
        device
    )
    return topk, is_remote, is_valid, token_to_request, num_requests


CASES = {
    # The production shape: bs=32 decode, 512-wide selection.
    "bs32_decode": dict(
        num_tokens=32,
        topk_width=512,
        num_requests=32,
        max_token_index=2048,
        remote_frac=0.3,
        seed=0,
    ),
    # Every selected page missing exercises the widest CSR.
    "all_remote": dict(
        num_tokens=32,
        topk_width=512,
        num_requests=32,
        max_token_index=2048,
        remote_frac=1.0,
        seed=1,
    ),
    # No misses at all: both sides must produce empty lists, not garbage.
    "none_remote": dict(
        num_tokens=32,
        topk_width=512,
        num_requests=32,
        max_token_index=2048,
        remote_frac=0.0,
        seed=2,
    ),
    # Heavy duplication: many token indices collapse onto the same page, which
    # is what makes dedup observable.
    "dense_dupes": dict(
        num_tokens=32,
        topk_width=512,
        num_requests=32,
        max_token_index=64,
        remote_frac=0.5,
        seed=3,
    ),
    # Several tokens per request.
    "multi_token": dict(
        num_tokens=64,
        topk_width=256,
        num_requests=8,
        max_token_index=4096,
        remote_frac=0.4,
        seed=4,
    ),
    # Padding rows must be skipped identically by both sides.
    "invalid_rows": dict(
        num_tokens=32,
        topk_width=512,
        num_requests=32,
        max_token_index=2048,
        remote_frac=0.5,
        seed=5,
        invalid_rows=(0, 7, 31),
    ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_gpu_csr_matches_host_bitmap_grouping(name):
    topk, is_remote, is_valid, t2r, num_requests = _case(**CASES[name])
    gpu, total = _gpu_miss_csr(topk, is_remote, is_valid, t2r, num_requests)
    host = _host_miss_lists(topk, is_remote, is_valid, t2r, num_requests)

    assert total == sum(len(h) for h in host), (
        f"{name}: CSR total {total} != host miss count {sum(len(h) for h in host)}"
    )
    for request in range(num_requests):
        assert gpu[request] == host[request], (
            f"{name}: request {request} diverged\n"
            f"  gpu-only={sorted(set(gpu[request]) - set(host[request]))[:8]}\n"
            f"  host-only={sorted(set(host[request]) - set(gpu[request]))[:8]}"
        )


@pytest.mark.parametrize("name", sorted(CASES))
def test_both_sides_emit_sorted_distinct_pages(name):
    """The compact-slot contract needs sorted AND distinct, not just equal sets."""
    topk, is_remote, is_valid, t2r, num_requests = _case(**CASES[name])
    gpu, _ = _gpu_miss_csr(topk, is_remote, is_valid, t2r, num_requests)
    host = _host_miss_lists(topk, is_remote, is_valid, t2r, num_requests)
    for label, lists in (("gpu", gpu), ("host", host)):
        for request, pages in enumerate(lists):
            assert pages == sorted(pages), f"{name}/{label} req {request} unsorted"
            assert len(pages) == len(set(pages)), (
                f"{name}/{label} req {request} has duplicates"
            )


# ---------------------------------------------------------------------------
# Tier 2: the device grouping that replaces the host bitmap pass entirely.
#
# ukv_group_pages_on_device takes group_pages_by_request's own inputs and emits
# both CSRs (selected and miss), so it is a drop-in replacement. These tests are
# the contract: the two must stay indistinguishable, because the admission
# worker's plan and its compact staging slots are computed from whichever one
# runs.
# ---------------------------------------------------------------------------

DEVICE_CASES = dict(CASES)
DEVICE_CASES["full_page_range"] = dict(
    # Page ids spanning the whole bitmap extent (UKV_MAX_PAGES_PER_REQUEST),
    # so the emit scan covers every word rather than a dense prefix.
    num_tokens=32,
    topk_width=512,
    num_requests=32,
    max_token_index=MAX_PAGES * STORAGE_BLOCK_SIZE,
    remote_frac=0.5,
    seed=6,
)
DEVICE_CASES["wide_mtp_16k"] = dict(
    # MTP k=2 (3 query tokens per request) selecting across all 16,384 pages
    # (>8,192 pages -> kWordsPerThread > 1 and total > num_requests * width).
    num_tokens=48,
    topk_width=2048,
    num_requests=16,
    max_token_index=MAX_PAGES * STORAGE_BLOCK_SIZE,
    remote_frac=0.75,
    seed=7,
)


def _device_grouping(pages, remote_pages, is_valid, token_to_request, num_requests):
    sel_off, sel_pages, miss_off, miss_pages = EXT.group_pages_on_device(
        pages, remote_pages, is_valid, token_to_request, num_requests
    )
    sel_off, sel_pages = sel_off.cpu(), sel_pages.cpu()
    miss_off, miss_pages = miss_off.cpu(), miss_pages.cpu()
    selected = [
        sel_pages[sel_off[r] : sel_off[r + 1]].tolist() for r in range(num_requests)
    ]
    missed = [
        miss_pages[miss_off[r] : miss_off[r + 1]].tolist() for r in range(num_requests)
    ]
    return selected, missed


def _host_grouping(pages, remote_pages, is_valid, token_to_request, num_requests):
    selected, missed = CPP.group_pages_by_request(
        pages, remote_pages, token_to_request, is_valid, num_requests
    )
    return [list(s) for s in selected], [list(m) for m in missed]


def _grouping_inputs(
    num_tokens,
    topk_width,
    num_requests,
    max_token_index,
    remote_frac,
    seed,
    invalid_rows=(),
):
    """Page-id form of the inputs, i.e. exactly what the worker receives."""
    device = torch.device("cuda:0")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    pages = torch.div(
        torch.randint(
            0,
            max_token_index,
            (num_tokens, topk_width),
            dtype=torch.int32,
            generator=generator,
        ),
        STORAGE_BLOCK_SIZE,
        rounding_mode="floor",
    ).to(torch.int32)
    remote = torch.rand(num_tokens, topk_width, generator=generator) < remote_frac
    remote_pages = torch.where(remote, pages, torch.full_like(pages, UNSELECTED_SLOT))
    is_valid = torch.ones(num_tokens, dtype=torch.bool)
    for row in invalid_rows:
        is_valid[row] = False
    token_to_request = torch.arange(num_tokens, dtype=torch.int32) % num_requests
    return (
        pages.to(device),
        remote_pages.to(device),
        is_valid.to(device),
        token_to_request.to(device),
        num_requests,
    )


@pytest.mark.skipif(
    EXT is not None and not hasattr(EXT, "group_pages_on_device"),
    reason="peer-fetch extension predates the device grouping",
)
@pytest.mark.parametrize("name", sorted(DEVICE_CASES))
def test_device_grouping_matches_host_grouping(name):
    args = _grouping_inputs(**DEVICE_CASES[name])
    gpu_sel, gpu_mis = _device_grouping(*args)
    host_sel, host_mis = _host_grouping(*args)
    num_requests = args[-1]
    for request in range(num_requests):
        assert gpu_sel[request] == sorted(gpu_sel[request]), (
            f"{name}: gpu selected unsorted at request {request}"
        )
        assert gpu_mis[request] == sorted(gpu_mis[request]), (
            f"{name}: gpu miss unsorted at request {request}"
        )
        assert gpu_sel[request] == host_sel[request], (
            f"{name}: selected diverged at request {request}\n"
            f"  gpu={gpu_sel[request][:8]}... host={host_sel[request][:8]}..."
        )
        assert gpu_mis[request] == host_mis[request], (
            f"{name}: miss diverged at request {request}\n"
            f"  gpu={gpu_mis[request][:8]}... host={host_mis[request][:8]}..."
        )


@pytest.mark.skipif(
    EXT is not None and not hasattr(EXT, "group_pages_on_device"),
    reason="peer-fetch extension predates the device grouping",
)
def test_device_grouping_buffers_are_reusable_across_calls():
    """The emit kernel clears the bitmaps; a stale bit would leak into the next
    call as a phantom page. Rotating through more calls than the buffer ring is
    deep is what exposes that."""
    args = _grouping_inputs(**DEVICE_CASES["bs32_decode"])
    expected_sel, expected_mis = _host_grouping(*args)
    for round_index in range(9):  # ring is 4 deep
        gpu_sel, gpu_mis = _device_grouping(*args)
        assert gpu_sel == expected_sel, f"selected drifted on round {round_index}"
        assert gpu_mis == expected_mis, f"miss drifted on round {round_index}"


# ---------------------------------------------------------------------------
# Token counts: the selected CSR's value array (valid top-k slots per selected
# page), consumed by the heat-scoring planner. The page-id CSR beside it must
# stay bit-identical to the count-free grouping.
# ---------------------------------------------------------------------------

_HAS_DEVICE_COUNTS = EXT is not None and hasattr(
    EXT, "group_pages_with_counts_on_device"
)


def _reference_token_counts(pages, is_valid, token_to_request, num_requests):
    pages, is_valid = pages.cpu(), is_valid.cpu()
    token_to_request = token_to_request.cpu()
    out = []
    for request in range(num_requests):
        rows = (token_to_request == request) & is_valid
        flat = pages[rows].reshape(-1).to(torch.int64)
        flat = flat[(flat >= 0) & (flat < MAX_PAGES)]
        if flat.numel() == 0:
            out.append({})
            continue
        unique, counts = torch.unique(flat, return_counts=True)
        out.append(dict(zip(unique.tolist(), counts.tolist())))
    return out


def _device_grouping_with_counts(
    pages, remote_pages, is_valid, token_to_request, num_requests
):
    sel_off, sel_pages, sel_counts, miss_off, miss_pages = (
        EXT.group_pages_with_counts_on_device(
            pages, remote_pages, is_valid, token_to_request, num_requests
        )
    )
    sel_off, sel_pages, sel_counts = (sel_off.cpu(), sel_pages.cpu(), sel_counts.cpu())
    miss_off, miss_pages = miss_off.cpu(), miss_pages.cpu()
    selected = [
        sel_pages[sel_off[r] : sel_off[r + 1]].tolist() for r in range(num_requests)
    ]
    counts = [
        sel_counts[sel_off[r] : sel_off[r + 1]].tolist() for r in range(num_requests)
    ]
    missed = [
        miss_pages[miss_off[r] : miss_off[r + 1]].tolist() for r in range(num_requests)
    ]
    return selected, counts, missed


def _host_grouping_with_counts(
    pages, remote_pages, is_valid, token_to_request, num_requests
):
    selected, missed, counts = CPP.group_pages_by_request(
        pages,
        remote_pages,
        token_to_request,
        is_valid,
        num_requests,
        with_counts=True,
    )
    return (
        [list(s) for s in selected],
        [list(c) for c in counts],
        [list(m) for m in missed],
    )


@pytest.mark.skipif(not _HAS_DEVICE_COUNTS, reason="no device token counts")
@pytest.mark.parametrize("name", sorted(DEVICE_CASES))
def test_device_token_counts_match_host_and_reference(name):
    args = _grouping_inputs(**DEVICE_CASES[name])
    pages, _, is_valid, token_to_request, num_requests = args
    plain_sel, plain_mis = _device_grouping(*args)
    gpu_sel, gpu_counts, gpu_mis = _device_grouping_with_counts(*args)
    host_sel, host_counts, host_mis = _host_grouping_with_counts(*args)
    reference = _reference_token_counts(pages, is_valid, token_to_request, num_requests)
    assert gpu_sel == plain_sel and gpu_mis == plain_mis
    assert host_sel == gpu_sel and host_mis == gpu_mis
    for request in range(num_requests):
        expected = [reference[request][p] for p in gpu_sel[request]]
        assert gpu_counts[request] == expected, f"{name}: gpu req {request}"
        assert host_counts[request] == expected, f"{name}: host req {request}"


@pytest.mark.skipif(not _HAS_DEVICE_COUNTS, reason="no device token counts")
def test_device_token_counts_survive_ring_reuse_and_mixed_calls():
    """Each emit zeroes the count slots it fills; interleaving count-free calls
    and cycling past the 4-deep ring must not leak stale counts."""
    args_a = _grouping_inputs(**DEVICE_CASES["dense_dupes"])
    args_b = _grouping_inputs(**DEVICE_CASES["multi_token"])
    expected = {
        "a": _host_grouping_with_counts(*args_a),
        "b": _host_grouping_with_counts(*args_b),
    }
    for round_index in range(10):
        key, args = ("a", args_a) if round_index % 2 == 0 else ("b", args_b)
        if round_index % 3 == 0:
            _device_grouping(*args)
        assert _device_grouping_with_counts(*args) == expected[key], (
            f"counts drifted on round {round_index}"
        )


def test_host_token_counts_match_reference_on_cpu():
    args = _grouping_inputs(**CASES["invalid_rows"])
    pages, remote_pages, is_valid, token_to_request, num_requests = (
        tensor.cpu() if isinstance(tensor, torch.Tensor) else tensor for tensor in args
    )
    selected, counts, _ = _host_grouping_with_counts(
        pages, remote_pages, is_valid, token_to_request, num_requests
    )
    reference = _reference_token_counts(pages, is_valid, token_to_request, num_requests)
    for request in range(num_requests):
        assert counts[request] == [reference[request][p] for p in selected[request]]
    # The thread-local counters must come back zeroed.
    assert (
        _host_grouping_with_counts(
            pages, remote_pages, is_valid, token_to_request, num_requests
        )[1]
        == counts
    )
