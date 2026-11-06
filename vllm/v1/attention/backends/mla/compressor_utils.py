# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import defer_step_work


@triton.jit
def _compressed_slot_mapping_kernel(
    # [num_tokens]
    slot_mapping_ptr,
    # [num_reqs + 1]
    query_start_loc_ptr,
    # [num_reqs]
    seq_lens_ptr,
    # [num_reqs, max_num_blocks]
    block_table_ptr,
    block_table_stride,
    block_size,
    COMPRESS_RATIO: tl.constexpr,
    PAD_ID: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0)

    query_start = tl.load(query_start_loc_ptr + batch_idx)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    query_len = query_end - query_start

    seq_len = tl.load(seq_lens_ptr + batch_idx)
    start_pos = seq_len - query_len

    for i in range(0, query_len, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        mask = offset < query_len

        pos = start_pos + i + tl.arange(0, TRITON_BLOCK_SIZE)
        is_valid = (pos + 1) % COMPRESS_RATIO == 0
        pos_after_compress = pos // COMPRESS_RATIO

        block_ids = pos_after_compress // block_size
        block_numbers = tl.load(
            block_table_ptr + batch_idx * block_table_stride + block_ids,
            mask=mask & is_valid,
        )
        slot_ids = block_numbers * block_size + pos_after_compress % block_size

        # NOTE
        slot_ids = tl.where(is_valid, slot_ids, PAD_ID)
        tl.store(slot_mapping_ptr + query_start + offset, slot_ids, mask=mask)


@triton.jit
def _compressed_slot_mapping_grouped_kernel(
    # [num_groups, max_num_tokens]
    slot_mapping_ptr,
    slot_mapping_group_stride,
    # [num_reqs + 1]
    query_start_loc_ptr,
    # [num_reqs]
    seq_lens_ptr,
    # [num_groups, num_reqs, max_num_blocks]
    block_table_ptr,
    block_table_group_stride,
    block_table_stride,
    block_size,
    COMPRESS_RATIO: tl.constexpr,
    PAD_ID: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    # Same computation as _compressed_slot_mapping_kernel with a group
    # dimension, so one launch covers every per-layer block table of a
    # stacked family (Unified KV C4A per-layer groups). Negative block-table
    # entries (remote-page sentinels) clamp to 0 in-kernel, matching the
    # host-side ``block_table.clamp(min=0)`` of the per-group path.
    batch_idx = tl.program_id(0)
    group_idx = tl.program_id(1)

    query_start = tl.load(query_start_loc_ptr + batch_idx)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    query_len = query_end - query_start

    seq_len = tl.load(seq_lens_ptr + batch_idx)
    start_pos = seq_len - query_len

    group_slot_mapping_ptr = slot_mapping_ptr + group_idx * slot_mapping_group_stride
    group_block_table_ptr = block_table_ptr + group_idx * block_table_group_stride

    for i in range(0, query_len, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        mask = offset < query_len

        pos = start_pos + i + tl.arange(0, TRITON_BLOCK_SIZE)
        is_valid = (pos + 1) % COMPRESS_RATIO == 0
        pos_after_compress = pos // COMPRESS_RATIO

        block_ids = pos_after_compress // block_size
        block_numbers = tl.load(
            group_block_table_ptr + batch_idx * block_table_stride + block_ids,
            mask=mask & is_valid,
        )
        block_numbers = tl.maximum(block_numbers, 0)
        slot_ids = block_numbers * block_size + pos_after_compress % block_size

        # NOTE
        slot_ids = tl.where(is_valid, slot_ids, PAD_ID)
        tl.store(group_slot_mapping_ptr + query_start + offset, slot_ids, mask=mask)


@triton.jit
def _compressed_slot_mapping_batched_kernel(
    # [num_reqs + 1]
    query_start_loc_ptr,
    # [num_reqs]
    seq_lens_ptr,
    # [num_items, 7] uint64: out, out length, block table, row stride,
    # block size, compress ratio, clamp
    descriptors_ptr,
    PAD_ID: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    # _compressed_slot_mapping_kernel for a list of (table, output) pairs with
    # their own geometry. The last program of each item pads the output past
    # the last query token, which the per-item path does with a full fill.
    batch_idx = tl.program_id(0)
    descriptor = descriptors_ptr + tl.program_id(1) * 7
    slot_mapping_ptr = tl.load(descriptor).to(tl.pointer_type(tl.int64))

    if batch_idx == tl.num_programs(0) - 1:
        out_len = tl.load(descriptor + 1).to(tl.int64)
        tail = tl.load(query_start_loc_ptr + batch_idx).to(tl.int64)
        for i in range(tail, out_len, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
            tl.store(slot_mapping_ptr + offset, PAD_ID, mask=offset < out_len)
        return

    block_table_ptr = tl.load(descriptor + 2).to(tl.pointer_type(tl.int32))
    block_table_stride = tl.load(descriptor + 3).to(tl.int64)
    block_size = tl.load(descriptor + 4).to(tl.int64)
    compress_ratio = tl.load(descriptor + 5).to(tl.int64)
    clamp = tl.load(descriptor + 6) != 0

    query_start = tl.load(query_start_loc_ptr + batch_idx)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    query_len = query_end - query_start

    seq_len = tl.load(seq_lens_ptr + batch_idx)
    start_pos = seq_len - query_len

    for i in range(0, query_len, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        mask = offset < query_len

        pos = (start_pos + i + tl.arange(0, TRITON_BLOCK_SIZE)).to(tl.int64)
        is_valid = (pos + 1) % compress_ratio == 0
        pos_after_compress = pos // compress_ratio

        block_ids = pos_after_compress // block_size
        block_numbers = tl.load(
            block_table_ptr + batch_idx * block_table_stride + block_ids,
            mask=mask & is_valid,
        ).to(tl.int64)
        block_numbers = tl.where(clamp, tl.maximum(block_numbers, 0), block_numbers)
        slot_ids = block_numbers * block_size + pos_after_compress % block_size

        slot_ids = tl.where(is_valid, slot_ids, PAD_ID)
        tl.store(slot_mapping_ptr + query_start + offset, slot_ids, mask=mask)


# Item geometry -> device descriptors (the plan's tables and outputs are
# persistent, so a steady decode reuses one entry).
_BATCHED_DESCRIPTORS: dict[tuple, torch.Tensor] = {}


def _flush_compressed_slot_mappings(items: list[tuple]) -> None:
    groups: dict[tuple, tuple[torch.Tensor, torch.Tensor, int, list]] = {}
    for query_start_loc, seq_lens, num_reqs, row, _ in items:
        key = (query_start_loc.data_ptr(), seq_lens.data_ptr(), num_reqs)
        group = groups.get(key)
        if group is None:
            group = groups[key] = (query_start_loc, seq_lens, num_reqs, [])
        group[3].append(row)
    for query_start_loc, seq_lens, num_reqs, rows in groups.values():
        key = tuple(rows)
        descriptors = _BATCHED_DESCRIPTORS.get(key)
        if descriptors is None:
            if len(_BATCHED_DESCRIPTORS) >= 16:
                _BATCHED_DESCRIPTORS.clear()
            descriptors = torch.tensor(rows, dtype=torch.uint64).to(
                query_start_loc.device
            )
            _BATCHED_DESCRIPTORS[key] = descriptors
        _compressed_slot_mapping_batched_kernel[(num_reqs + 1, len(rows))](
            query_start_loc,
            seq_lens,
            descriptors,
            PAD_ID=-1,
            TRITON_BLOCK_SIZE=1024,
        )


def defer_compressed_slot_mapping(
    step_objects: dict,
    num_tokens: int,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    compress_ratio: int,
    out: torch.Tensor,
    clamp: bool,
) -> torch.Tensor:
    """``get_compressed_slot_mapping`` into ``out``, batched across groups.

    The kernel runs at ``flush_step_work``, one launch for every deferred item
    sharing the step's query layout. ``clamp`` reads negative block ids as 0,
    as ``get_compressed_slot_mapping`` on ``block_table.clamp(min=0)`` does.
    """
    assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
    assert out.dtype == torch.int64 and out.is_contiguous()
    row = (
        out.data_ptr(),
        out.numel(),
        block_table.data_ptr(),
        block_table.stride(0),
        int(block_size),
        int(compress_ratio),
        int(clamp),
    )
    # The tensors ride along so their memory outlives the flush.
    defer_step_work(
        step_objects,
        _flush_compressed_slot_mappings,
        (query_start_loc, seq_lens, block_table.shape[0], row, (block_table, out)),
    )
    return out[:num_tokens]


def get_compressed_slot_mapping(
    num_tokens: int,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is not None:
        # Guard: for padded / invalid sequences.
        # Negative positions produce bogus block indices that lead to illegal memory
        # accesses inside the block_table load.
        # NOTE: Fill -1 to the whole tensor, not just the first `num_tokens`.
        out.fill_(-1)
        slot_mapping = out[:num_tokens]
    else:
        slot_mapping = torch.full(
            (num_tokens,), -1, dtype=torch.int64, device=query_start_loc.device
        )

    num_reqs = block_table.shape[0]
    _compressed_slot_mapping_kernel[(num_reqs,)](
        slot_mapping,
        query_start_loc,
        seq_lens,
        block_table,
        block_table.stride(0),
        block_size,
        compress_ratio,
        PAD_ID=-1,
        TRITON_BLOCK_SIZE=1024,
    )
    return slot_mapping


def get_compressed_slot_mapping_grouped(
    num_groups: int,
    num_tokens: int,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    stacked_block_table: torch.Tensor,
    block_size: int,
    compress_ratio: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Compressed slot mapping for every group of a stacked family at once.

    ``stacked_block_table`` is ``[num_groups, num_reqs, max_num_blocks]`` and
    ``out`` is ``[num_groups, max_num_tokens]``; the whole ``out`` buffer is
    reset to -1 (one fill) and filled by a single kernel launch.

    Returns:
        ``out`` (each group consumes its own row).
    """
    out.fill_(-1)
    num_reqs = stacked_block_table.shape[1]
    _compressed_slot_mapping_grouped_kernel[(num_reqs, num_groups)](
        out,
        out.stride(0),
        query_start_loc,
        seq_lens,
        stacked_block_table,
        stacked_block_table.stride(0),
        stacked_block_table.stride(1),
        block_size,
        compress_ratio,
        PAD_ID=-1,
        TRITON_BLOCK_SIZE=1024,
    )
    return out
