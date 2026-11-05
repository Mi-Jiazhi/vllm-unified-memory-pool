"""DeepSeek V4 copy_mode 9 row copy engine: one round of the P-side copy.

This file is a complete candidate for the ukv-peer-copy-rows-dsv4 contract
(see the docstring of ``input.py``) and, below the candidate, the evaluator's
byte-level Python reference.

Candidate = ``DEVICE_SOURCE`` + ``CONFIG``. ``DEVICE_SOURCE`` is self-authored
CUDA C++ that defines

    __device__ void ukv_copy_init(const UkvCopyArgs& args, uint32_t* phase);
    __device__ void ukv_copy_round_rows(const UkvCopyArgs& args,
                                        const FetchRequest* __restrict__ snapshot,
                                        uint32_t request_count,
                                        uint32_t total_pages,
                                        uint64_t layer_offset, bool token_rows,
                                        uint32_t* phase);

The evaluator compiles it with nvcc, inside its frozen copy of the production
persistent kernel (``ukv_peer_fetch_persistent_kernel``), which calls
``ukv_copy_round_rows`` once per fetch round from every thread of every CTA.
No Python, PyTorch or library code takes part in the copy: the evaluator only
allocates buffers, launches the kernel and checks/measures the result.

@@SEED_NOTE@@ The evaluator's scoring baseline (V0) is always the
production DeepSeek V4 row engine ``ukv_masked::ukv_copy_round_split_rows<16,
36, 8, 8>``, extracted from csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu
at vLLM @@SOURCE_REV@@ and embedded in input.py.
"""

# fmt: off
DEVICE_SOURCE = @@SEED_DEVICE_SOURCE@@
# fmt: on

# threads: block size of the persistent kernel (160..320, multiple of 32).
# dynamic_smem_bytes: dynamic shared memory per CTA (static + dynamic must not
# exceed 231552 bytes).
CONFIG = @@SEED_CONFIG@@


# ---------------------------------------------------------------------------
# Evaluator reference (not part of the candidate contract)
# ---------------------------------------------------------------------------

PAGE_ROWS = 16
VALUE_BYTES = 576
SCALE_BYTES = 8
SCALE_OFFSET = PAGE_ROWS * VALUE_BYTES


def expected_copies(
    masks,
    staging_rows,
    blocks,
    *,
    token_rows: bool,
    staging_slot_base: int,
    frame_stride_bytes: int,
    layer_offset: int,
    slot_bytes: int,
):
    """Byte offsets of every row one round must copy.

    For compact page ``i`` with row mask ``masks[i]`` whose physical block is
    ``blocks[i]``, the k-th selected row ``r`` (ascending) is read from

        value  block * frame_stride + layer_offset + r * 576       (576 bytes)
        scale  block * frame_stride + layer_offset + 9216 + r * 8  (8 bytes)

    and lands at staged token ``t`` = staging_slot_base * 16 + (token_rows ?
    staging_rows[i] : i * 16) + k, i.e. in slot ``t // 16`` at row ``t % 16``:

        value  (t // 16) * slot_bytes + (t % 16) * 576
        scale  (t // 16) * slot_bytes + 9216 + (t % 16) * 8

    Returns (value_src, value_dst, scale_src, scale_dst), int64 arrays.
    """
    import numpy as np

    masks = np.asarray(masks, dtype=np.uint64) & np.uint64((1 << PAGE_ROWS) - 1)
    bits = (masks[:, None] >> np.arange(PAGE_ROWS, dtype=np.uint64)) & np.uint64(1)
    page, row = np.nonzero(bits.astype(bool))
    rank = np.cumsum(bits.astype(np.int64), axis=1)[page, row] - 1
    first = (
        np.asarray(staging_rows, dtype=np.int64)[page]
        if token_rows
        else page.astype(np.int64) * PAGE_ROWS
    )
    token = int(staging_slot_base) * PAGE_ROWS + first + rank
    source = np.asarray(blocks, dtype=np.int64)[page] * int(frame_stride_bytes) + int(
        layer_offset
    )
    slot = (token // PAGE_ROWS) * int(slot_bytes)
    within = token % PAGE_ROWS
    row = row.astype(np.int64)
    return (
        source + row * VALUE_BYTES,
        slot + within * VALUE_BYTES,
        source + SCALE_OFFSET + row * SCALE_BYTES,
        slot + SCALE_OFFSET + within * SCALE_BYTES,
    )
