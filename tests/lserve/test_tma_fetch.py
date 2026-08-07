# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for LServe TMA Fetch CUDA kernels.

All tests require 2 GPUs with NVLink peer access (Hopper sm_90).

Tests cover:
1. detect_misses_kernel: miss detection correctness
2. fire_and_wait + persistent_gather: data transfer correctness
3. build_pointer_table: pointer mapping correctness
4. Signal protocol stress: deadlock-free multi-round operation

Run: pytest tests/lserve/test_tma_fetch.py -v
"""

import os
import time

import pytest
import torch

# Skip entire module if requirements not met
pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
    pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires 2+ GPUs"),
]

_ext = None


def get_extension():
    """Load or JIT-compile the lserve_tma_fetch extension."""
    global _ext
    if _ext is not None:
        return _ext

    try:
        import vllm._lserve_tma_fetch_C as ext

        _ext = ext
        return ext
    except ImportError:
        pass

    try:
        import lserve_tma_fetch_test as ext

        _ext = ext
        return ext
    except ImportError:
        pass

    import pathlib

    from torch.utils.cpp_extension import load

    src_dir = pathlib.Path(__file__).resolve().parents[2] / "csrc" / "lserve_tma_fetch"
    src_file = str(src_dir / "lserve_tma_fetch.cu")

    if not os.path.isfile(src_file):
        pytest.skip(f"CUDA source not found: {src_file}")

    cap = torch.cuda.get_device_capability(0)
    arch = f"{cap[0]}{cap[1]}"

    ext = load(
        name="lserve_tma_fetch_test",
        sources=[src_file],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-lineinfo",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ],
        extra_ldflags=["-lcuda"],
        verbose=True,
    )
    _ext = ext
    return ext


PREFILL_DEVICE = 0
DECODE_DEVICE = 1

# Page layout for tests: 16 rows * 64 cols = 1024 bf16 elements per page
# (Minimal size that satisfies TILE_R=16, TILE_C=64 constraints)
ROWS_PER_PAGE = 16
COLS_PER_PAGE = 64
PAGE_ELEMS = ROWS_PER_PAGE * COLS_PER_PAGE
NUM_BLOCKS = 256
MAX_MISS_PAGES = 64


@pytest.fixture(scope="module")
def check_hardware():
    """Verify hardware requirements once per module."""
    cap = torch.cuda.get_device_capability(PREFILL_DEVICE)
    if cap[0] < 9:
        pytest.skip(f"Requires sm_90, got sm_{cap[0]}{cap[1]}")
    if not torch.cuda.can_device_access_peer(PREFILL_DEVICE, DECODE_DEVICE):
        pytest.skip("Peer access not available between GPU 0 and GPU 1")
    if not torch.cuda.can_device_access_peer(DECODE_DEVICE, PREFILL_DEVICE):
        pytest.skip("Peer access not available between GPU 1 and GPU 0")


@pytest.fixture()
def worker(check_hardware):
    """Initialize and yield the TMA fetch worker, shutdown on teardown."""
    ext = get_extension()

    # KV cache pool with known data pattern on prefill GPU
    kv_pool = torch.randn(
        NUM_BLOCKS, PAGE_ELEMS, dtype=torch.bfloat16, device=f"cuda:{PREFILL_DEVICE}"
    )

    # Block table: identity mapping (logical page i -> physical block i)
    max_requests = 32
    block_table = (
        torch.arange(NUM_BLOCKS, dtype=torch.int32, device=f"cuda:{PREFILL_DEVICE}")
        .unsqueeze(0)
        .expand(max_requests, -1)
        .contiguous()
    )

    # Staging buffer on decode GPU
    staging = torch.zeros(
        MAX_MISS_PAGES, PAGE_ELEMS, dtype=torch.bfloat16, device=f"cuda:{DECODE_DEVICE}"
    )

    ext.init_prefill_worker(kv_pool, block_table, DECODE_DEVICE, staging, 4, 128)

    yield {"ext": ext, "kv_pool": kv_pool, "staging": staging}

    if ext.is_initialized():
        ext.shutdown_worker()


# ===========================================================================
# Test: detect_misses_kernel
# ===========================================================================


class TestDetectMisses:
    """Tests for detect_misses_kernel correctness."""

    def test_no_misses(self, worker):
        """All pages local -> miss_count == 0."""
        ext = worker["ext"]
        num_rows, max_pages, budget = 4, 32, 8

        with torch.cuda.device(DECODE_DEVICE):
            block_tables = torch.arange(
                num_rows * max_pages, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            ).reshape(num_rows, max_pages)

            selected = (
                torch.arange(budget, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}")
                .unsqueeze(0)
                .expand(num_rows, -1)
                .contiguous()
            )

            ctx = torch.full(
                (num_rows,),
                max_pages * 64,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )
            r2r = torch.arange(
                num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )

            ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, 1, 0)
            torch.cuda.synchronize()

            assert ext.get_total_miss_count() == 0

    def test_all_remote(self, worker):
        """All selected pages remote -> miss_count == num_rows * budget."""
        ext = worker["ext"]
        num_rows, max_pages, budget = 4, 32, 8
        REMOTE = -1

        with torch.cuda.device(DECODE_DEVICE):
            block_tables = torch.full(
                (num_rows, max_pages),
                REMOTE,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )

            selected = (
                torch.arange(budget, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}")
                .unsqueeze(0)
                .expand(num_rows, -1)
                .contiguous()
            )

            ctx = torch.full(
                (num_rows,),
                max_pages * 64,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )
            r2r = torch.arange(
                num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )

            ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, 2, 0)
            torch.cuda.synchronize()

            assert ext.get_total_miss_count() == num_rows * budget

    def test_partial_misses(self, worker):
        """Mix of local and remote: every 4th page remote."""
        ext = worker["ext"]
        num_rows, max_pages, budget = 8, 64, 16
        REMOTE = -1

        with torch.cuda.device(DECODE_DEVICE):
            block_tables = torch.arange(
                num_rows * max_pages, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            ).reshape(num_rows, max_pages)
            block_tables[:, ::4] = REMOTE  # pages 0,4,8,12 remote

            selected = (
                torch.arange(budget, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}")
                .unsqueeze(0)
                .expand(num_rows, -1)
                .contiguous()
            )

            ctx = torch.full(
                (num_rows,),
                max_pages * 64,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )
            r2r = torch.arange(
                num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )

            ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, 3, 0)
            torch.cuda.synchronize()

            # Remote pages in budget [0..15]: 0, 4, 8, 12 -> 4 per row
            assert ext.get_total_miss_count() == num_rows * 4

    def test_invalid_pages_skipped(self, worker):
        """Negative and out-of-context page IDs are skipped."""
        ext = worker["ext"]
        num_rows, max_pages, budget = 2, 16, 8
        REMOTE = -1

        with torch.cuda.device(DECODE_DEVICE):
            block_tables = torch.full(
                (num_rows, max_pages),
                REMOTE,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )

            # Pages: 0,1,2,3 valid; -1, 999 invalid
            selected = (
                torch.tensor(
                    [[0, 1, 2, 3, -1, 999, -2, 4]],
                    dtype=torch.int32,
                    device=f"cuda:{DECODE_DEVICE}",
                )
                .expand(num_rows, -1)
                .contiguous()
            )

            # context = 5 pages (tokens_per_block=64 -> 5*64=320 tokens)
            ctx = torch.full(
                (num_rows,), 5 * 64, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )
            r2r = torch.arange(
                num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )

            ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, 4, 0)
            torch.cuda.synchronize()

            # Valid pages within context [0..4]: 0,1,2,3,4 -> 5 per row
            assert ext.get_total_miss_count() == num_rows * 5

    def test_dedup_same_request_multiple_rows(self, worker):
        """Multiple rows of the same request selecting same remote page -> dedup."""
        ext = worker["ext"]
        REMOTE = -1

        with torch.cuda.device(DECODE_DEVICE):
            # 4 rows, all belonging to request 0 (simulates 4 retrieval heads)
            num_rows = 4
            max_pages = 16
            budget = 4

            # All pages are remote
            block_tables = torch.full(
                (1, max_pages),
                REMOTE,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )

            # All 4 rows select the SAME pages: [0, 1, 2, 3]
            selected = (
                torch.tensor(
                    [[0, 1, 2, 3]], dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
                )
                .expand(num_rows, -1)
                .contiguous()
            )

            ctx = torch.full(
                (num_rows,),
                max_pages * 64,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )
            # All rows map to request 0
            r2r = torch.zeros(
                num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )

            ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, 5, 0)
            torch.cuda.synchronize()

            # Without dedup: 4 rows * 4 pages = 16
            # With dedup: 4 unique pages (same request, same page_ids)
            count = ext.get_total_miss_count()
            assert count == 4, f"Expected 4 deduplicated misses, got {count}"

    def test_dedup_different_requests_no_dedup(self, worker):
        """Different requests selecting same page_id -> NO dedup (correct)."""
        ext = worker["ext"]
        REMOTE = -1

        with torch.cuda.device(DECODE_DEVICE):
            # 4 rows, each belonging to a DIFFERENT request
            num_rows = 4
            max_pages = 16
            budget = 2

            # Each request has its own block table row, all remote
            block_tables = torch.full(
                (num_rows, max_pages),
                REMOTE,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )

            # All rows select page 0 and page 1
            selected = (
                torch.tensor(
                    [[0, 1]], dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
                )
                .expand(num_rows, -1)
                .contiguous()
            )

            ctx = torch.full(
                (num_rows,),
                max_pages * 64,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )
            # Each row is a different request
            r2r = torch.arange(
                num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )

            ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, 6, 0)
            torch.cuda.synchronize()

            # 4 different requests * 2 pages each = 8 (no cross-request dedup)
            count = ext.get_total_miss_count()
            assert count == 8, (
                f"Expected 8 misses (no cross-request dedup), got {count}"
            )


# ===========================================================================
# Test: End-to-end fetch correctness
# ===========================================================================


class TestFetchCorrectness:
    """Verify data arrives correctly in staging buffer."""

    def test_single_page_fetch(self, worker):
        """Fetch 1 remote page, verify data matches KV pool."""
        ext = worker["ext"]
        kv_pool = worker["kv_pool"]
        staging = worker["staging"]

        with torch.cuda.device(DECODE_DEVICE):
            max_pages = 32
            REMOTE = -1

            # Page 5 is remote
            block_tables = torch.arange(
                max_pages, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            ).unsqueeze(0)
            block_tables[0, 5] = REMOTE

            selected = torch.tensor(
                [[3, 5, 7, 10]], dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )
            ctx = torch.tensor(
                [max_pages * 64], dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )
            r2r = torch.zeros(1, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}")

            ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, 10, 0)
            ext.launch_fire_and_wait(10, 200000)
            torch.cuda.synchronize()

            err, tag = ext.get_fetch_status()
            assert err == 0, f"Fetch error: {err}"
            assert tag == 10

            # Verify: staging[0] should match kv_pool[5]
            expected = kv_pool[5].cpu().float()
            actual = staging[0].cpu().float()
            assert torch.allclose(actual, expected, atol=0), (
                f"Data mismatch! max_diff={(actual - expected).abs().max():.6f}"
            )

    def test_multi_page_fetch(self, worker):
        """Fetch 4 remote pages, verify all data correct."""
        ext = worker["ext"]
        kv_pool = worker["kv_pool"]
        staging = worker["staging"]

        with torch.cuda.device(DECODE_DEVICE):
            max_pages = 32
            REMOTE = -1
            remote_pages = [2, 7, 11, 20]

            block_tables = torch.arange(
                max_pages, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            ).unsqueeze(0)
            for p in remote_pages:
                block_tables[0, p] = REMOTE

            # Select includes all remote pages
            selected = torch.tensor(
                [[1, 2, 5, 7, 10, 11, 19, 20]],
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )
            ctx = torch.tensor(
                [max_pages * 64], dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )
            r2r = torch.zeros(1, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}")

            ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, 11, 0)
            ext.launch_fire_and_wait(11, 200000)
            torch.cuda.synchronize()

            err, tag = ext.get_fetch_status()
            assert err == 0, f"Fetch error: {err}"
            assert ext.get_total_miss_count() == len(remote_pages)

            # Verify each fetched page in staging matches the KV pool
            # Note: miss_page_ids order depends on atomicAdd race, so we check
            # that ALL expected pages appear somewhere in staging[0:4]
            staging_cpu = staging[: len(remote_pages)].cpu().float()
            for phys_page in remote_pages:
                expected = kv_pool[phys_page].cpu().float()
                found = any(
                    torch.allclose(staging_cpu[i], expected, atol=0)
                    for i in range(len(remote_pages))
                )
                assert found, f"Page {phys_page} data not found in staging"

    def test_no_misses_fast_path(self, worker):
        """No remote pages -> fire_and_wait returns immediately, no data transfer."""
        ext = worker["ext"]

        with torch.cuda.device(DECODE_DEVICE):
            num_rows, max_pages, budget = 4, 16, 4

            block_tables = torch.arange(
                num_rows * max_pages, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            ).reshape(num_rows, max_pages)

            selected = (
                torch.arange(budget, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}")
                .unsqueeze(0)
                .expand(num_rows, -1)
                .contiguous()
            )

            ctx = torch.full(
                (num_rows,),
                max_pages * 64,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )
            r2r = torch.arange(
                num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )

            ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, 20, 0)
            ext.launch_fire_and_wait(20, 200000)
            torch.cuda.synchronize()

            err, tag = ext.get_fetch_status()
            assert err == 0
            assert tag == 20
            assert ext.get_total_miss_count() == 0


# ===========================================================================
# Test: Persistent kernel signal protocol (deadlock-free)
# ===========================================================================


class TestSignalProtocol:
    """Stress tests verifying the persistent kernel doesn't deadlock."""

    def test_consecutive_fetches_50_rounds(self, worker):
        """50 rapid consecutive fetch rounds must all complete without hang."""
        ext = worker["ext"]
        REMOTE = -1

        with torch.cuda.device(DECODE_DEVICE):
            for i in range(50):
                tag = i + 1
                num_rows, max_pages, budget = 2, 16, 4

                block_tables = torch.arange(
                    num_rows * max_pages,
                    dtype=torch.int32,
                    device=f"cuda:{DECODE_DEVICE}",
                ).reshape(num_rows, max_pages)
                block_tables[:, i % max_pages] = REMOTE

                selected = (
                    torch.arange(
                        budget, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
                    )
                    .unsqueeze(0)
                    .expand(num_rows, -1)
                    .contiguous()
                )

                ctx = torch.full(
                    (num_rows,),
                    max_pages * 64,
                    dtype=torch.int32,
                    device=f"cuda:{DECODE_DEVICE}",
                )
                r2r = torch.arange(
                    num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
                )

                ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, tag, 0)
                ext.launch_fire_and_wait(tag, 300000)
                torch.cuda.synchronize()

                err, last = ext.get_fetch_status()
                assert err == 0, f"Deadlock/error at round {i}: err={err}"
                assert last == tag

    def test_varying_miss_counts(self, worker):
        """Rounds with 0 to 8 misses interleaved."""
        ext = worker["ext"]
        REMOTE = -1

        with torch.cuda.device(DECODE_DEVICE):
            for i in range(20):
                tag = 100 + i
                num_rows, max_pages, budget = 4, 32, 8
                n_remote = i % (budget + 1)

                block_tables = torch.arange(
                    num_rows * max_pages,
                    dtype=torch.int32,
                    device=f"cuda:{DECODE_DEVICE}",
                ).reshape(num_rows, max_pages)
                for j in range(n_remote):
                    block_tables[:, j] = REMOTE

                selected = (
                    torch.arange(
                        budget, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
                    )
                    .unsqueeze(0)
                    .expand(num_rows, -1)
                    .contiguous()
                )

                ctx = torch.full(
                    (num_rows,),
                    max_pages * 64,
                    dtype=torch.int32,
                    device=f"cuda:{DECODE_DEVICE}",
                )
                r2r = torch.arange(
                    num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
                )

                ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, tag, 0)
                ext.launch_fire_and_wait(tag, 300000)
                torch.cuda.synchronize()

                err, _ = ext.get_fetch_status()
                assert err == 0, f"Failed round {i} (n_remote={n_remote}): err={err}"

    def test_alternating_zero_and_many_misses(self, worker):
        """Alternate between 0 misses and many misses to stress fast-path toggle."""
        ext = worker["ext"]
        REMOTE = -1

        with torch.cuda.device(DECODE_DEVICE):
            for i in range(30):
                tag = 200 + i
                num_rows, max_pages, budget = 4, 32, 8
                has_misses = i % 2 == 0

                block_tables = torch.arange(
                    num_rows * max_pages,
                    dtype=torch.int32,
                    device=f"cuda:{DECODE_DEVICE}",
                ).reshape(num_rows, max_pages)

                if has_misses:
                    block_tables[:, :4] = REMOTE  # 4 remote pages per row

                selected = (
                    torch.arange(
                        budget, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
                    )
                    .unsqueeze(0)
                    .expand(num_rows, -1)
                    .contiguous()
                )

                ctx = torch.full(
                    (num_rows,),
                    max_pages * 64,
                    dtype=torch.int32,
                    device=f"cuda:{DECODE_DEVICE}",
                )
                r2r = torch.arange(
                    num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
                )

                ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, tag, 0)
                ext.launch_fire_and_wait(tag, 300000)
                torch.cuda.synchronize()

                err, last = ext.get_fetch_status()
                assert err == 0, f"Round {i} (misses={has_misses}): err={err}"
                assert last == tag


# ===========================================================================
# Test: build_pointer_table_kernel
# ===========================================================================


class TestBuildPointerTable:
    """Tests for build_pointer_table_kernel."""

    def test_all_local(self, worker):
        """All blocks local -> pointers follow local_base + block_id * stride."""
        ext = worker["ext"]
        num_rows, max_pages = 4, 8
        local_base_k = 0x100_0000
        local_base_v = 0x100_0000 + 1024
        stride_k = 2048
        stride_v = 2048

        with torch.cuda.device(DECODE_DEVICE):
            block_tables = torch.arange(
                num_rows * max_pages, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            ).reshape(num_rows, max_pages)

            # No remote pages -> all miss_index = -1
            miss_index_table = torch.full_like(block_tables, -1)

            result = ext.launch_build_pointer_table(
                block_tables,
                miss_index_table,
                local_base_k,
                local_base_v,
                stride_k,
                stride_v,
                0x200_0000,
                4096,
                1024,
            )
            torch.cuda.synchronize()

            # Output shape: [num_rows, 2, max_pages]
            assert result.shape == (num_rows, 2, max_pages)
            r = result.cpu()

            # block_tables[0,0] = 0 -> k_ptr = base_k + 0*stride_k
            assert r[0, 0, 0].item() == local_base_k
            assert r[0, 1, 0].item() == local_base_v

            # block_tables[0,3] = 3 -> k_ptr = base_k + 3*stride_k
            assert r[0, 0, 3].item() == local_base_k + 3 * stride_k
            assert r[0, 1, 3].item() == local_base_v + 3 * stride_v

    def test_remote_with_miss_index(self, worker):
        """Remote pages with valid miss_index get staging pointers."""
        ext = worker["ext"]
        REMOTE = -1
        staging_base = 0x500_0000
        staging_stride = 4096
        v_offset_staging = 1024

        with torch.cuda.device(DECODE_DEVICE):
            #           local local remote local  |  remote local local remote
            block_tables = torch.tensor(
                [[0, 1, REMOTE, 3], [REMOTE, 5, 6, REMOTE]],
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )

            # miss_index: remote pages get sequential indices 0, 1, 2...
            miss_index_table = torch.tensor(
                [[-1, -1, 0, -1], [1, -1, -1, 2]],
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )

            result = ext.launch_build_pointer_table(
                block_tables,
                miss_index_table,
                0x1000,
                0x2000,  # local_base_k, local_base_v
                512,
                512,  # stride_k, stride_v
                staging_base,
                staging_stride,
                v_offset_staging,
            )
            torch.cuda.synchronize()

            r = result.cpu()
            # Shape: [2, 2, 4]
            assert r.shape == (2, 2, 4)

            # Row 0, page 2: remote, miss_index=0
            assert r[0, 0, 2].item() == staging_base + 0 * staging_stride
            assert (
                r[0, 1, 2].item()
                == staging_base + 0 * staging_stride + v_offset_staging
            )

            # Row 1, page 0: remote, miss_index=1
            assert r[1, 0, 0].item() == staging_base + 1 * staging_stride
            assert (
                r[1, 1, 0].item()
                == staging_base + 1 * staging_stride + v_offset_staging
            )

            # Row 1, page 3: remote, miss_index=2
            assert r[1, 0, 3].item() == staging_base + 2 * staging_stride
            assert (
                r[1, 1, 3].item()
                == staging_base + 2 * staging_stride + v_offset_staging
            )

            # Local entries: non-zero, follow base + block_id * stride
            assert r[0, 0, 0].item() == 0x1000 + 0 * 512
            assert r[0, 1, 0].item() == 0x2000 + 0 * 512
            assert r[1, 0, 1].item() == 0x1000 + 5 * 512
            assert r[1, 1, 1].item() == 0x2000 + 5 * 512


# ===========================================================================
# Test: build_remote_page_table_kernel (Phase 4 prep)
# ===========================================================================


class TestBuildRemotePageTable:
    """Tests for the compact per-row remote page table used by Phase 4."""

    def test_single_request_multiple_rows(self, worker):
        """Multiple rows (retrieval heads) of same request, shared remote pages."""
        ext = worker["ext"]
        REMOTE = -1

        with torch.cuda.device(DECODE_DEVICE):
            # 4 rows, all request 0. Pages 2, 5 are remote.
            num_rows = 4
            max_pages = 16
            budget = 6

            block_tables = torch.arange(
                max_pages, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            ).unsqueeze(0)  # [1, 16] — single request
            block_tables[0, 2] = REMOTE
            block_tables[0, 5] = REMOTE

            # All rows select pages [0, 1, 2, 3, 4, 5] — includes both remote
            selected = (
                torch.arange(budget, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}")
                .unsqueeze(0)
                .expand(num_rows, -1)
                .contiguous()
            )

            ctx = torch.full(
                (num_rows,),
                max_pages * 64,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )
            r2r = torch.zeros(
                num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )

            # Step 1: detect misses (fills page_to_staging_map)
            ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, 50, 0)
            torch.cuda.synchronize()

            # Should be 2 unique misses (pages 2 and 5, deduped across rows)
            assert ext.get_total_miss_count() == 2

            # Step 2: build remote page table
            remote_table, remote_counts = ext.launch_build_remote_page_table(
                block_tables.expand(num_rows, -1).contiguous(),
                selected,
                ctx,
                r2r,
                64,
            )
            torch.cuda.synchronize()

            rc = remote_counts.cpu()
            rt = remote_table.cpu()

            # Each row should have 2 remote pages
            for row in range(num_rows):
                assert rc[row].item() == 2, (
                    f"Row {row}: expected 2 remote pages, got {rc[row].item()}"
                )

            # The staging indices should be 0 and 1 (in some order)
            # All rows share the same request → same staging indices
            for row in range(num_rows):
                indices = sorted(rt[row, :2].tolist())
                assert indices == [0, 1], (
                    f"Row {row}: expected staging indices [0,1], got {indices}"
                )

    def test_no_remote_pages(self, worker):
        """All pages local → remote_page_counts should be 0."""
        ext = worker["ext"]

        with torch.cuda.device(DECODE_DEVICE):
            num_rows = 4
            max_pages = 16
            budget = 4

            block_tables = (
                torch.arange(
                    max_pages, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
                )
                .unsqueeze(0)
                .expand(num_rows, -1)
                .contiguous()
            )

            selected = (
                torch.arange(budget, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}")
                .unsqueeze(0)
                .expand(num_rows, -1)
                .contiguous()
            )

            ctx = torch.full(
                (num_rows,),
                max_pages * 64,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )
            r2r = torch.arange(
                num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )

            ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, 51, 0)
            torch.cuda.synchronize()

            remote_table, remote_counts = ext.launch_build_remote_page_table(
                block_tables,
                selected,
                ctx,
                r2r,
                64,
            )
            torch.cuda.synchronize()

            rc = remote_counts.cpu()
            for row in range(num_rows):
                assert rc[row].item() == 0

    def test_different_requests_independent(self, worker):
        """Different requests have independent remote page tables."""
        ext = worker["ext"]
        REMOTE = -1

        with torch.cuda.device(DECODE_DEVICE):
            # 4 rows, 4 different requests
            # Request 0: page 0 remote
            # Request 1: pages 0, 1 remote
            # Request 2: no remote
            # Request 3: page 2 remote
            num_rows = 4
            max_pages = 8
            budget = 4

            block_tables = torch.arange(
                num_rows * max_pages, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            ).reshape(num_rows, max_pages)
            block_tables[0, 0] = REMOTE
            block_tables[1, 0] = REMOTE
            block_tables[1, 1] = REMOTE
            # row 2: all local
            block_tables[3, 2] = REMOTE

            selected = (
                torch.arange(budget, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}")
                .unsqueeze(0)
                .expand(num_rows, -1)
                .contiguous()
            )

            ctx = torch.full(
                (num_rows,),
                max_pages * 64,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )
            r2r = torch.arange(
                num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )

            ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, 52, 0)
            torch.cuda.synchronize()

            # Total unique misses: 1 + 2 + 0 + 1 = 4
            assert ext.get_total_miss_count() == 4

            remote_table, remote_counts = ext.launch_build_remote_page_table(
                block_tables,
                selected,
                ctx,
                r2r,
                64,
            )
            torch.cuda.synchronize()

            rc = remote_counts.cpu()
            assert rc[0].item() == 1  # request 0: page 0
            assert rc[1].item() == 2  # request 1: pages 0, 1
            assert rc[2].item() == 0  # request 2: none
            assert rc[3].item() == 1  # request 3: page 2

    def test_staging_indices_valid(self, worker):
        """All staging indices in remote_page_table are within [0, miss_count)."""
        ext = worker["ext"]
        REMOTE = -1

        with torch.cuda.device(DECODE_DEVICE):
            num_rows = 8
            max_pages = 32
            budget = 8

            block_tables = torch.arange(
                num_rows * max_pages, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            ).reshape(num_rows, max_pages)
            # Every 3rd page remote
            block_tables[:, ::3] = REMOTE

            selected = (
                torch.arange(budget, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}")
                .unsqueeze(0)
                .expand(num_rows, -1)
                .contiguous()
            )

            ctx = torch.full(
                (num_rows,),
                max_pages * 64,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )
            r2r = torch.arange(
                num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )

            ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, 53, 0)
            torch.cuda.synchronize()

            miss_count = ext.get_total_miss_count()

            remote_table, remote_counts = ext.launch_build_remote_page_table(
                block_tables,
                selected,
                ctx,
                r2r,
                64,
            )
            torch.cuda.synchronize()

            rt = remote_table.cpu()
            rc = remote_counts.cpu()

            for row in range(num_rows):
                n_remote = rc[row].item()
                for i in range(n_remote):
                    idx = rt[row, i].item()
                    assert 0 <= idx < miss_count, (
                        f"Row {row}, slot {i}: staging_idx={idx} out of range [0, {miss_count})"
                    )

    def test_consistency_with_dedup(self, worker):
        """Rows of same request sharing remote pages get same staging indices."""
        ext = worker["ext"]
        REMOTE = -1

        with torch.cuda.device(DECODE_DEVICE):
            # 8 rows, all request 0. Pages 1, 3, 7 remote.
            num_rows = 8
            max_pages = 16
            budget = 8

            block_tables = torch.arange(
                max_pages, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            ).unsqueeze(0)
            block_tables[0, 1] = REMOTE
            block_tables[0, 3] = REMOTE
            block_tables[0, 7] = REMOTE

            selected = (
                torch.arange(budget, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}")
                .unsqueeze(0)
                .expand(num_rows, -1)
                .contiguous()
            )

            ctx = torch.full(
                (num_rows,),
                max_pages * 64,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )
            r2r = torch.zeros(
                num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )

            ext.launch_detect_misses(
                block_tables.expand(num_rows, -1).contiguous(),
                selected,
                ctx,
                r2r,
                64,
                54,
                0,
            )
            torch.cuda.synchronize()

            assert ext.get_total_miss_count() == 3  # deduped

            remote_table, remote_counts = ext.launch_build_remote_page_table(
                block_tables.expand(num_rows, -1).contiguous(),
                selected,
                ctx,
                r2r,
                64,
            )
            torch.cuda.synchronize()

            rt = remote_table.cpu()
            rc = remote_counts.cpu()

            # All rows should have identical remote page tables (same request)
            reference_count = rc[0].item()
            assert reference_count == 3

            reference_indices = sorted(rt[0, :reference_count].tolist())
            for row in range(1, num_rows):
                assert rc[row].item() == reference_count, (
                    f"Row {row} count mismatch: {rc[row].item()} vs {reference_count}"
                )
                row_indices = sorted(rt[row, :reference_count].tolist())
                assert row_indices == reference_indices, (
                    f"Row {row} indices mismatch: {row_indices} vs {reference_indices}"
                )


# ===========================================================================
# Test: Latency benchmark
# ===========================================================================


class TestLatency:
    """Performance measurement (soft assertions)."""

    def test_fetch_latency(self, worker):
        """Measure per-round latency for regression detection."""
        ext = worker["ext"]
        REMOTE = -1
        num_rows, max_pages, budget = 8, 64, 16

        with torch.cuda.device(DECODE_DEVICE):
            block_tables = torch.arange(
                num_rows * max_pages, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            ).reshape(num_rows, max_pages)
            block_tables[:, ::4] = REMOTE  # 4 remote pages per row in budget

            selected = (
                torch.arange(budget, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}")
                .unsqueeze(0)
                .expand(num_rows, -1)
                .contiguous()
            )
            ctx = torch.full(
                (num_rows,),
                max_pages * 64,
                dtype=torch.int32,
                device=f"cuda:{DECODE_DEVICE}",
            )
            r2r = torch.arange(
                num_rows, dtype=torch.int32, device=f"cuda:{DECODE_DEVICE}"
            )

            # Warmup
            for i in range(5):
                ext.launch_detect_misses(
                    block_tables, selected, ctx, r2r, 64, 500 + i, 0
                )
                ext.launch_fire_and_wait(500 + i, 200000)
                torch.cuda.synchronize()

            # Timed
            latencies = []
            for i in range(20):
                tag = 600 + i
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                ext.launch_detect_misses(block_tables, selected, ctx, r2r, 64, tag, 0)
                ext.launch_fire_and_wait(tag, 200000)
                torch.cuda.synchronize()
                latencies.append((time.perf_counter() - t0) * 1000)

            avg = sum(latencies) / len(latencies)
            mn, mx = min(latencies), max(latencies)
            print(
                f"\n[TMA Fetch] avg={avg:.3f}ms min={mn:.3f}ms max={mx:.3f}ms "
                f"({num_rows} rows, 4 remote/row, {PAGE_ELEMS} elems/page)"
            )

            # Should be well under 3ms host-path baseline
            assert avg < 10.0, f"Avg latency {avg:.3f}ms too high"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
