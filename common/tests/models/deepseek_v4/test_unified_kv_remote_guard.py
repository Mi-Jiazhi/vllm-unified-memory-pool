# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unified KV remote-page safety guard for DeepSeek V4 sparse MLA.

These tests are CPU-only. The guard fires at the very start of
``DeepseekV4FlashMLAMetadataBuilder.build()``, before ``clamp(min=0)`` and the
C128A positions/topk path, so no CUDA kernels are exercised. A builder instance
is created via ``object.__new__`` to skip the CUDA buffer allocation that the
real ``__init__`` performs.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v4.sparse_mla import (
    DeepseekV4FlashMLABackend,
    DeepseekV4FlashMLAMetadataBuilder,
)
from vllm.v1.attention.backend import (
    CommonAttentionMetadata,
    assert_no_unhandled_remote_pages,
)
from vllm.v1.unified_kv.residency import REMOTE_PAGE_BLOCK_ID


def _make_common_attn_metadata(
    block_table_tensor: torch.Tensor,
) -> CommonAttentionMetadata:
    """Minimal single-request decode metadata sharing the given block table."""
    num_reqs = block_table_tensor.shape[0]
    query_start_loc = torch.arange(num_reqs + 1, dtype=torch.int32)
    seq_lens = torch.full((num_reqs,), 4, dtype=torch.int32)
    slot_mapping = torch.zeros(num_reqs, dtype=torch.int64)
    positions = torch.zeros(num_reqs, dtype=torch.int64)
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        num_reqs=num_reqs,
        num_actual_tokens=num_reqs,
        max_query_len=1,
        max_seq_len=4,
        block_table_tensor=block_table_tensor,
        slot_mapping=slot_mapping,
        positions=positions,
        causal=True,
    )


def _make_builder(compress_ratio: int) -> DeepseekV4FlashMLAMetadataBuilder:
    """Builder with only the attributes ``build()`` reads before the guard.

    The guard is the first statement in ``build()`` and needs nothing besides
    the backend capability flag, so ``compress_ratio`` is set purely so the
    positive test can continue past the guard into the clamp/C128A branches.
    """
    builder = object.__new__(DeepseekV4FlashMLAMetadataBuilder)
    builder.compress_ratio = compress_ratio
    return builder


def test_backend_declares_remote_block_support():
    assert DeepseekV4FlashMLABackend.supports_unified_kv_remote_blocks is True


def test_non_c4a_build_rejects_remote_sentinel_before_clamp():
    # Block table with a remote sentinel that clamp(min=0) would map to 0.
    block_table = torch.tensor([[5, REMOTE_PAGE_BLOCK_ID, 7]], dtype=torch.int32)
    cm = _make_common_attn_metadata(block_table)
    builder = _make_builder(128)

    with pytest.raises(RuntimeError) as exc_info:
        builder.build(common_prefix_len=0, common_attn_metadata=cm)

    message = str(exc_info.value)
    assert "Unified KV" in message
    assert "REMOTE_PAGE_BLOCK_ID" in message
    assert str(REMOTE_PAGE_BLOCK_ID) in message


def test_build_guard_fires_before_c128a_positions_path():
    # compress_ratio == 128 would otherwise enter the C128A positions/topk
    # build; the guard must reject the remote sentinel first. positions is set
    # to a length that would mismatch the real kernel, proving we never reach it.
    block_table = torch.tensor(
        [[REMOTE_PAGE_BLOCK_ID, REMOTE_PAGE_BLOCK_ID]], dtype=torch.int32
    )
    cm = _make_common_attn_metadata(block_table)
    cm.positions = None  # C128A path asserts positions is not None; guard is earlier.
    builder = _make_builder(128)

    with pytest.raises(RuntimeError, match="REMOTE_PAGE_BLOCK_ID"):
        builder.build(common_prefix_len=0, common_attn_metadata=cm)


def test_clean_block_table_passes_guard():
    block_table = torch.tensor([[5, 7, 9]], dtype=torch.int32)
    cm = _make_common_attn_metadata(block_table)

    assert cm.contains_remote_pages() is False
    # Guard is a no-op for a clean block table and does not touch clamp/kernels.
    assert_no_unhandled_remote_pages(
        cm,
        supports_remote_blocks=(
            DeepseekV4FlashMLABackend.supports_unified_kv_remote_blocks
        ),
        backend_name=DeepseekV4FlashMLABackend.get_name(),
    )


def test_contains_remote_pages_detects_sentinel():
    remote = torch.tensor([[0, REMOTE_PAGE_BLOCK_ID]], dtype=torch.int32)
    clean = torch.tensor([[0, 1]], dtype=torch.int32)
    empty = torch.zeros((0, 0), dtype=torch.int32)

    assert _make_common_attn_metadata(remote).contains_remote_pages() is True
    assert _make_common_attn_metadata(clean).contains_remote_pages() is False
    assert _make_common_attn_metadata(empty).contains_remote_pages() is False


def test_guard_skipped_when_backend_supports_remote_blocks():
    # A hypothetical remote-aware backend must be allowed to proceed.
    block_table = torch.tensor([[REMOTE_PAGE_BLOCK_ID, 3]], dtype=torch.int32)
    cm = _make_common_attn_metadata(block_table)

    # Should not raise.
    assert_no_unhandled_remote_pages(
        cm,
        supports_remote_blocks=True,
        backend_name="fake-remote-aware-backend",
    )


def _with_host_mirror(host: torch.Tensor, device: torch.Tensor, rows: int):
    """Metadata whose block table is a row prefix of ``device``."""
    cm = _make_common_attn_metadata(device[:rows])
    cm.unified_kv_block_table_cpu = host
    cm.unified_kv_block_table_gpu = device
    return cm


def test_clean_host_mirror_skips_device_check():
    host = torch.tensor([[0, 1], [2, 3], [9, 9]], dtype=torch.int32)
    # Unreachable in practice (device sentinels are written to the host
    # first); here it shows that a clean mirror answers without the device.
    device = torch.tensor(
        [[0, REMOTE_PAGE_BLOCK_ID], [2, 3], [9, 9]], dtype=torch.int32
    )
    assert _with_host_mirror(host, device, 2).contains_remote_pages() is False


def test_negative_host_entry_is_confirmed_on_device():
    # A stale host padding row does not count: the device row is null-filled.
    host = torch.tensor([[0, 1], [REMOTE_PAGE_BLOCK_ID, 3]], dtype=torch.int32)
    device = torch.tensor([[0, 1], [0, 0]], dtype=torch.int32)
    assert _with_host_mirror(host, device, 2).contains_remote_pages() is False
    device[0, 1] = REMOTE_PAGE_BLOCK_ID
    host[0, 1] = REMOTE_PAGE_BLOCK_ID
    assert _with_host_mirror(host, device, 2).contains_remote_pages() is True


def test_host_mirror_needs_a_row_prefix_view_of_the_device_table():
    host = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    device = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    detached = torch.tensor([[0, REMOTE_PAGE_BLOCK_ID]], dtype=torch.int32)
    cm = _with_host_mirror(host, device, 1)
    cm.block_table_tensor = detached
    assert cm.contains_remote_pages() is True
    cm.block_table_tensor = device[1:]
    cm.block_table_tensor[0, 0] = REMOTE_PAGE_BLOCK_ID
    assert cm.contains_remote_pages() is True


def _decode_rows(host: torch.Tensor, row_lens: list[int]) -> SimpleNamespace:
    return SimpleNamespace(
        unified_kv_block_table_cpu=host,
        unified_kv_block_table_row_lens=torch.tensor(row_lens, dtype=torch.int32),
    )


def test_decode_rows_resident_reads_only_decode_rows_up_to_widest_row():
    from vllm.models.deepseek_v4.nvidia.flashmla import _decode_rows_resident

    r = REMOTE_PAGE_BLOCK_ID
    host = torch.tensor([[0, 1, r], [2, 3, 4], [r, r, r]], dtype=torch.int32)
    # Row 2 is not a decode row; column 2 is past both decode rows' width.
    assert _decode_rows_resident(_decode_rows(host, [2, 2, 3]), 2) is True
    assert _decode_rows_resident(_decode_rows(host, [2, 3, 3]), 2) is False
    assert _decode_rows_resident(_decode_rows(host, [0, 0, 3]), 2) is True
    host[1, 0] = r
    assert _decode_rows_resident(_decode_rows(host, [2, 2, 3]), 2) is False


def test_decode_rows_resident_fails_closed_without_a_host_table():
    from vllm.models.deepseek_v4.nvidia.flashmla import _decode_rows_resident

    host = torch.tensor([[0, 1]], dtype=torch.int32)
    assert _decode_rows_resident(_decode_rows(host, [2]), 0) is False
    assert _decode_rows_resident(SimpleNamespace(), 1) is False
    meta = _decode_rows(host, [2])
    meta.unified_kv_block_table_row_lens = None
    assert _decode_rows_resident(meta, 1) is False
