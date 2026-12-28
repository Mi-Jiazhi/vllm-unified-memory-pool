# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unified KV split decode for token-level sparse MLA (DeepSeek V3.2 / GLM-5).

The indexer selects ``index_topk`` raw tokens per query from one main MLA
cache stored in 64-token pages. Under partial residency some selected pages
are remote: the decode attends the resident pages directly, fetches the
missing ones into the staging arena, attends those in a second pass, and
merges both passes by log-sum-exp. There is no sliding window and no
attention sink, so the remote pass sees only staged pages and the merge is
the whole epilogue.

With the token buffer on, a selected token of a non-resident page that the
buffer holds is attended locally from its buffer slot, and after the remote
pass the step's still-missing tokens are copied from staging into the buffer
(inline only; see :mod:`vllm.v1.unified_kv.token_buffer`).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch

from vllm.compilation.layout_graph import LayoutGraphCache, tensor_layout
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache, get_mla_metadata
from vllm.v1.unified_kv.config import get_unified_kv_config
from vllm.v1.unified_kv.detect_kernel import detect_kernel_module
from vllm.v1.unified_kv.fused_publish import (
    DETECT_PUBLISH_MAP,
    FUSED_GROUPING,
    FUSED_PUBLISH,
    FUSED_PUBLISH_CHECK_EVERY,
    GRAPH_FRONT,
    PublishReservation,
    page_stride_for,
)
from vllm.v1.unified_kv.miss_detection import MissDetectionResult
from vllm.v1.unified_kv.miss_record import get_miss_recorder
from vllm.v1.unified_kv.peer_fetch import (
    UKV_FAULT_HOST_INELIGIBLE,
    UKV_FAULT_HOST_WRITEBACK_DRAIN_TIMEOUT,
    UKV_PEER_FETCH_FAULT_CTX_KEY,
    PeerFetchFault,
    PeerFetchUnavailable,
)
from vllm.v1.unified_kv.remote_attn_triton import (
    REMOTE_ATTN_TRITON,
    REMOTE_ATTN_TRITON_CHECK_EVERY,
    remote_attn_config,
    remote_attn_merge,
    remote_attn_scratch,
)
from vllm.v1.unified_kv.remote_attn_triton import supports as remote_attn_supports
from vllm.v1.unified_kv.split_attention import (
    assert_disjoint_cover,
    fused_merge_and_sink,
)
from vllm.v1.unified_kv.staging import WorkerStagingWorkspace, bucketed_rows
from vllm.v1.unified_kv.staging_provider import (
    step_miss_page_bound,
    step_staging_rows_bound,
)
from vllm.v1.unified_kv.token_buffer import (
    STAT_NAMES,
    get_tokbuf_fill_hook,
    get_token_buffer,
    token_buffer_layer_ordinal,
)

if TYPE_CHECKING:
    from vllm.v1.unified_kv.staging_registry import StagingProviderProtocol

logger = init_logger(__name__)

# Debug-only: every N-th split decode of the first layer logs, over the last N
# steps, how many selected tokens were attended locally vs. from fetched pages,
# how many (request, page) pairs were fetched and how many selected tokens each
# carried, and which share of a step's remote tokens was remote the step
# before; with the token buffer on, also its counters summed over all layers.
# Synchronizes the stream every step; never enable for benchmarking.
_SPLIT_STATS_EVERY = int(os.environ.get("UNIFIED_KV_SPLIT_STATS_EVERY", "0"))
# Replay each layer's local attention + in-stream fetch wait + remote attention
# + merge as one CUDA graph per input layout; "0" keeps the segment eager.
_SEGMENT_GRAPH = os.environ.get("UNIFIED_KV_MLA_SEGMENT_GRAPH", "1") == "1"
# Record the inline token-buffer fill as that graph's last node; "0" launches
# it eagerly after the replay.
_SEGMENT_FILL = os.environ.get("UNIFIED_KV_MLA_SEGMENT_FILL", "1") == "1"
# One FlashMLA launch attends the local and the fetched tokens under one
# softmax, waiting for the fetch in-kernel before the first fetched block,
# instead of local pass + in-stream wait + remote pass + merge (segment graph
# only; needs a FlashMLA build with extra_kv_wait).
_SINGLE_PASS = os.environ.get("UNIFIED_KV_MLA_SINGLE_PASS", "1") == "1"
# Debug: every N-th single pass per layer also runs the two-pass path on the
# same inputs and logs the largest difference. Synchronizes the stream.
_SINGLE_PASS_CHECK_EVERY = int(os.environ.get("UNIFIED_KV_MLA_SINGLE_PASS_CHECK", "0"))
_single_pass_supported: bool | None = None
# Replay recorder (UNIFIED_KV_MISS_RECORD_DIR); see miss_record.py.
_MISS_RECORDER = get_miss_recorder()
# Hand each pass's per-row valid count to FlashMLA as topk_length, so the
# decode kernel skips the -1 tail instead of masking it; "0" keeps the padded
# launch.
_TOPK_LENGTH = os.environ.get("UNIFIED_KV_MLA_TOPK_LENGTH", "1") == "1"
_topk_length_supported: bool | None = None
# Fork deferred concat_and_cache + io.pre() (W_UK Q-absorption + ConcatMLAQ)
# onto a side stream in parallel with DPM. Off by default in segmented graphs
# (where 2-stream graph launch adds ~8us/L), but auto-enabled inside monolithic
# full-step graphs (zero per-layer launch overhead) unless explicitly set to "0".
_OVERLAP_Q_ABSORB_ENV = os.environ.get("UNIFIED_KV_MLA_OVERLAP_Q_ABSORB")
_OVERLAP_Q_ABSORB = _OVERLAP_Q_ABSORB_ENV == "1"
# Skip unused page_out/local_out/remote_out stores in detect_mark when neither
# admission nor stats/assertions read them; "0" always writes all three.
_SKIP_UNUSED_DETECT_PAGES = (
    os.environ.get("UNIFIED_KV_SKIP_UNUSED_DETECT_PAGES", "1") == "1"
)
# Dead-store pruning bitmask for ukv_detect_publish_map_p16_kernel.
_DPM_DEAD_STORE_PRUNE = os.environ.get("UNIFIED_KV_DPM_DEAD_STORE_PRUNE", "1") == "1"
_DPM_FLAG_SKIP_PLAN_OUT = 1 << 0
_DPM_FLAG_SKIP_TAIL_FILL = 1 << 1
_DPM_FLAG_SKIP_TB_STATS = 1 << 2
# Per-device side stream + events used to fork/join io.pre() inside the
# segment CUDA graph (captured as DAG fork/join edges with zero host sync).
_q_absorb_side: dict[
    int, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]
] = {}


def _q_absorb_handles(
    device_index: int,
) -> tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]:
    handles = _q_absorb_side.get(device_index)
    if handles is None:
        handles = (
            torch.cuda.Stream(device=device_index),
            torch.cuda.Event(enable_timing=False),
            torch.cuda.Event(enable_timing=False),
        )
        _q_absorb_side[device_index] = handles
    return handles


# Every layer and both split passes share one tile schedule per shape. Its
# first call plans it without topk_length, so it spans the full top-k width;
# the kernel spreads each row's valid prefix over that plan.
_SCHED_METAS: dict[tuple, Any] = {}


def _shared_sched_meta(
    num_tokens: int, num_heads: int, topk: int, device, extra_topk: int = 0
) -> Any:
    key = (num_tokens, num_heads, topk, device, extra_topk)
    meta = _SCHED_METAS.get(key)
    if meta is None:
        meta = get_mla_metadata()[0]
        _SCHED_METAS[key] = meta
    return meta


def _single_pass_available() -> bool:
    """Whether this FlashMLA build takes extra KV with an in-kernel wait."""
    global _single_pass_supported
    if _single_pass_supported is None:
        import inspect

        _single_pass_supported = (
            "extra_kv_wait" in inspect.signature(flash_mla_with_kvcache).parameters
        )
        if _SINGLE_PASS and not _single_pass_supported:
            logger.warning(
                "UNIFIED_KV_MLA_SINGLE_PASS needs a FlashMLA build with "
                "extra_kv_wait; the split decode keeps two passes."
            )
    return _single_pass_supported


_stream_memo: dict[int, tuple[int, torch.cuda.Stream]] = {}


def _current_stream(device_index: int) -> torch.cuda.Stream:
    """``torch.cuda.current_stream(device_index)``, reusing its wrapper.

    Building the wrapper costs a lazy-init check and a Python object per call
    (~26us per layer under stack profiling). The memo is keyed on the raw
    handle, so a ``torch.cuda.stream`` switch or another thread's current
    stream still resolves correctly.
    """
    raw = torch._C._cuda_getCurrentRawStream(device_index)
    memo = _stream_memo.get(device_index)
    if memo is None or memo[0] != raw:
        memo = (raw, torch.cuda.current_stream(device_index))
        _stream_memo[device_index] = memo
    return memo[1]


def _kernel_takes_topk_length(device: torch.device) -> bool:
    """Whether this FlashMLA build accepts topk_length for the V3.2 layout.

    Older builds reject it, and the split decode then masks the -1 tails.
    """
    global _topk_length_supported
    if _topk_length_supported is None:
        if not _TOPK_LENGTH or torch.cuda.is_current_stream_capturing():
            return False
        try:
            flash_mla_with_kvcache(
                q=torch.zeros((1, 1, 64, 576), dtype=torch.bfloat16, device=device),
                k_cache=torch.zeros((1, 64, 1, 656), dtype=torch.uint8, device=device),
                block_table=None,
                cache_seqlens=None,
                head_dim_v=512,
                tile_scheduler_metadata=get_mla_metadata()[0],
                is_fp8_kvcache=True,
                indices=torch.full((1, 1, 64), -1, dtype=torch.int32, device=device),
                topk_length=torch.zeros(1, dtype=torch.int32, device=device),
            )
            _topk_length_supported = True
        except RuntimeError:
            logger.warning(
                "This FlashMLA build rejects topk_length for the V3.2 sparse "
                "decode layout; Unified KV split decode masks the -1 tails."
            )
            _topk_length_supported = False
    return _topk_length_supported


@dataclass
class SparseMLAUnifiedKVMetadata:
    """Per-step decode identity and admission handles for one partial layer."""

    num_decodes: int
    num_decode_tokens: int
    token_to_req: torch.Tensor
    is_valid: torch.Tensor
    # [num_decodes] int32: the token buffer's recency clock.
    seq_lens: torch.Tensor
    request_ids: tuple[str | None, ...]
    request_generations: tuple[int, ...]
    prompt_lens: tuple[int, ...]
    seq_lens_cpu: tuple[int, ...]
    token_request_ids: tuple[str | None, ...]
    token_request_generations: tuple[int, ...]
    worker_lru: Any
    group_idx: int
    row_index_map: Any
    mirror_requests: Any
    block_table_cpu: Any
    block_table_gpu: Any
    block_table_row_lens: Any

    # The native writeback path reads these under the attention-metadata names.
    @property
    def unified_kv_mirror_requests(self) -> Any:
        return self.mirror_requests

    @property
    def unified_kv_row_index_map(self) -> Any:
        return self.row_index_map

    @property
    def unified_kv_block_table_cpu(self) -> Any:
        return self.block_table_cpu

    @property
    def unified_kv_block_table_gpu(self) -> Any:
        return self.block_table_gpu

    @property
    def unified_kv_block_table_row_lens(self) -> Any:
        return self.block_table_row_lens

    # The miss recorder reads these under the DeepSeek V4 SWA-metadata names.
    @property
    def token_to_req_indices(self) -> torch.Tensor:
        return self.token_to_req

    @property
    def num_prefills(self) -> int:
        # Split decode metadata covers decode rows only.
        return 0

    @property
    def unified_kv_request_ids(self) -> tuple[str | None, ...]:
        return self.request_ids

    @property
    def unified_kv_request_generations(self) -> tuple[int, ...]:
        return self.request_generations

    @property
    def unified_kv_prompt_lens(self) -> tuple[int, ...]:
        return self.prompt_lens

    @property
    def unified_kv_seq_lens_cpu(self) -> tuple[int, ...]:
        return self.seq_lens_cpu


@dataclass(frozen=True)
class _StepRequestIdentity:
    request_ids: tuple[str | None, ...]
    request_generations: tuple[int, ...]
    prompt_lens: tuple[int, ...]
    seq_lens_cpu: tuple[int, ...]
    token_request_ids: tuple[str | None, ...]
    token_request_generations: tuple[int, ...]


# One entry: every partial KV cache group of a step builds from the same
# per-step tuples (the runner shallow-copies one CommonAttentionMetadata per
# group and creates the tuples afresh each step). Sharing one result keeps the
# staging provider's identity-keyed step memos hitting across layers.
_step_identity_memo: tuple[tuple, _StepRequestIdentity] | None = None


def _step_request_identity(
    cm, num_decodes: int, num_decode_tokens: int
) -> _StepRequestIdentity | None:
    global _step_identity_memo
    sources = (
        cm.unified_kv_request_ids,
        cm.unified_kv_request_generations,
        cm.unified_kv_prompt_lens,
        cm.unified_kv_computed_starts,
        cm.query_start_loc_cpu,
    )
    memo = _step_identity_memo
    if (
        memo is not None
        and all(a is b for a, b in zip(memo[0][:5], sources))
        and memo[0][5:] == (num_decodes, num_decode_tokens)
    ):
        return memo[1]
    num_reqs = cm.num_reqs
    request_ids = tuple(cm.unified_kv_request_ids)
    if len(request_ids) != num_reqs:
        return None
    request_generations = tuple(cm.unified_kv_request_generations or (0,) * num_reqs)
    prompt_lens = tuple(cm.unified_kv_prompt_lens or (0,) * num_reqs)
    query_lens = np.diff(np.asarray(cm.query_start_loc_cpu, dtype=np.int64))
    token_request_ids: list[str | None] = []
    token_request_generations: list[int] = []
    for req_idx, query_len in enumerate(query_lens.tolist()):
        token_request_ids.extend([request_ids[req_idx]] * query_len)
        token_request_generations.extend([request_generations[req_idx]] * query_len)
    # Use seq_lens_cpu_upper_bound (pinned optimistic CPU lengths) whenever
    # _seq_lens_cpu is cleared under async spec decode: calling cm.seq_lens_cpu
    # otherwise triggers a synchronous .to("cpu") device-to-host stall (~15 ms).
    host_seq_lens = cm._seq_lens_cpu
    if host_seq_lens is None:
        host_seq_lens = cm.seq_lens_cpu_upper_bound
    if host_seq_lens is not None:
        seq_lens_cpu = tuple(int(v) for v in host_seq_lens[:num_decodes].tolist())
    else:
        seq_lens_cpu = tuple(int(v) for v in cm.seq_lens_cpu[:num_decodes].tolist())
    identity = _StepRequestIdentity(
        request_ids=request_ids[:num_decodes],
        request_generations=request_generations[:num_decodes],
        prompt_lens=prompt_lens[:num_decodes],
        seq_lens_cpu=seq_lens_cpu,
        token_request_ids=tuple(token_request_ids[:num_decode_tokens]),
        token_request_generations=tuple(token_request_generations[:num_decode_tokens]),
    )
    _step_identity_memo = (sources + (num_decodes, num_decode_tokens), identity)
    return identity


@triton.jit
def _batched_slot_valid_kernel(
    desc_ptr,
    num_tokens,
    BLOCK_SIZE: tl.constexpr,
):
    grp = tl.program_id(0)
    col_block = tl.program_id(1)
    base = desc_ptr + grp * 2
    slot_ptr = tl.load(base).to(tl.pointer_type(tl.int64))
    out_ptr = tl.load(base + 1).to(tl.pointer_type(tl.int8))
    offs = col_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_tokens
    slots = tl.load(slot_ptr + offs, mask=mask, other=-1)
    valid = (slots >= 0).to(tl.int8)
    tl.store(out_ptr + offs, valid, mask=mask)


_slot_valid_desc_cache: dict[
    tuple[torch.device, tuple[tuple[int, int], ...]], torch.Tensor
] = {}


def _flush_is_valid(items: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    if len(items) <= 1 or not items[0][0].is_cuda:
        for slot_mapping, out in items:
            torch.ge(slot_mapping, 0, out=out)
        return
    num_tokens = items[0][0].shape[0]
    if num_tokens == 0 or not all(
        s.dim() == 1
        and o.dim() == 1
        and s.shape[0] == num_tokens
        and o.shape[0] == num_tokens
        and s.is_contiguous()
        and o.is_contiguous()
        for s, o in items
    ):
        for slot_mapping, out in items:
            torch.ge(slot_mapping, 0, out=out)
        return
    dev = items[0][0].device
    ptrs = tuple((s.data_ptr(), o.data_ptr()) for s, o in items)
    key = (dev, ptrs)
    desc = _slot_valid_desc_cache.get(key)
    if desc is None:
        if len(_slot_valid_desc_cache) >= 32:
            _slot_valid_desc_cache.clear()
        desc = torch.tensor(ptrs, dtype=torch.uint64, pin_memory=True).to(
            dev, non_blocking=True
        )
        _slot_valid_desc_cache[key] = desc
    block_size = 256
    grid = (len(items), (num_tokens + block_size - 1) // block_size)
    _batched_slot_valid_kernel[grid](desc, num_tokens, BLOCK_SIZE=block_size)


def build_sparse_mla_unified_kv_metadata(
    cm,
    *,
    num_decodes: int,
    num_decode_tokens: int,
    req_id_per_token: torch.Tensor,
    is_valid_buffer: torch.Tensor,
    defer_is_valid_fn: Callable[[Callable, Any], None] | None = None,
) -> SparseMLAUnifiedKVMetadata | None:
    """Collect the split-decode inputs from the common attention metadata."""
    if num_decode_tokens == 0 or cm.unified_kv_request_ids is None:
        return None
    identity = _step_request_identity(cm, num_decodes, num_decode_tokens)
    if identity is None:
        return None
    is_valid = is_valid_buffer[:num_decode_tokens]
    if defer_is_valid_fn is not None:
        defer_is_valid_fn(
            _flush_is_valid, (cm.slot_mapping[:num_decode_tokens], is_valid)
        )
    else:
        torch.ge(cm.slot_mapping[:num_decode_tokens], 0, out=is_valid)
    return SparseMLAUnifiedKVMetadata(
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        token_to_req=req_id_per_token[:num_decode_tokens],
        is_valid=is_valid,
        seq_lens=cm.seq_lens[:num_decodes],
        request_ids=identity.request_ids,
        request_generations=identity.request_generations,
        prompt_lens=identity.prompt_lens,
        seq_lens_cpu=identity.seq_lens_cpu,
        token_request_ids=identity.token_request_ids,
        token_request_generations=identity.token_request_generations,
        worker_lru=cm.unified_kv_worker_lru,
        group_idx=cm.unified_kv_group_idx,
        row_index_map=cm.unified_kv_row_index_map,
        mirror_requests=cm.unified_kv_mirror_requests,
        block_table_cpu=cm.unified_kv_block_table_cpu,
        block_table_gpu=cm.unified_kv_block_table_gpu,
        block_table_row_lens=cm.unified_kv_block_table_row_lens,
    )


_claim_memo: tuple | None = None
# ukv_group_pages_packed_on_device_c's pages cap (UKV_MAX_MISS_PAGES).
_MAX_GROUPING_PAGES = 262144


_row_bound_memo: tuple | None = None


def _staging_claim(
    arena, ukv: SparseMLAUnifiedKVMetadata, topk: int, page_block: int
) -> tuple[int | None, int]:
    """``(step miss-page bound, partitions)`` this layer's fetch claims.

    Every layer of a step shares the same request tuples, so the result is
    memoized on them. ``(None, 1)`` for arenas without partition spans or
    token-addressed arenas (where one partition covers a full event).
    """
    global _claim_memo
    if (
        getattr(arena, "next_span", None) is None
        or ukv.num_decodes == 0
        or getattr(getattr(arena, "geometry", None), "token_rows", False)
    ):
        return None, 1
    seq_lens = ukv.seq_lens_cpu
    memo = _claim_memo
    if memo is not None and memo[0] is seq_lens and memo[1] == (topk, id(arena)):
        return memo[2]
    bound = step_miss_page_bound(
        seq_lens, ukv.num_decode_tokens // ukv.num_decodes, topk, page_block
    )
    claim = (bound, arena.units_for_pages(bound))
    _claim_memo = (seq_lens, (topk, id(arena)), claim)
    return claim


def _step_row_bound(
    arena,
    ukv: SparseMLAUnifiedKVMetadata,
    topk: int,
    page_block: int,
    full_pages: int,
) -> int | None:
    global _row_bound_memo
    if (
        not getattr(getattr(arena, "geometry", None), "token_rows", False)
        or ukv.num_decodes == 0
    ):
        return None
    seq_lens = ukv.seq_lens_cpu
    rows_per_req = ukv.num_decode_tokens // ukv.num_decodes
    key = (rows_per_req, topk, page_block, full_pages)
    memo = _row_bound_memo
    if memo is not None and memo[0] is seq_lens and memo[1] == key:
        return memo[2]
    bound = step_staging_rows_bound(
        seq_lens,
        rows_per_req,
        topk,
        page_block,
        full_pages if full_pages >= 0 else rows_per_req * topk,
    )
    _row_bound_memo = (seq_lens, key, bound)
    return bound


def detect_split_launch(
    workspaces: dict,
    topk_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    is_valid: torch.Tensor,
    page_block: int,
    token_buffer_args: tuple | None = None,
    candidates: torch.Tensor | None = None,
    mark: PublishReservation | None = None,
    write_pages: bool = True,
) -> tuple[MissDetectionResult, torch.Tensor, torch.Tensor, Callable[[], None], tuple]:
    """:func:`detect_split_misses` on the CUDA detect extension, unlaunched.

    Returns its results (persistent workspaces, written by the launch), the
    launch, and the workspace tensors the launch writes.
    """
    num_tokens, width = topk_indices.shape
    detect_ext = detect_kernel_module()
    device = topk_indices.device
    views_key = ("views", num_tokens, width, device.index)
    views = workspaces.get(views_key)
    if views is None:

        def workspace(name: str, dtype: torch.dtype, *tail: int) -> torch.Tensor:
            return bucketed_rows(
                workspaces,
                (name, device.index, *tail),
                num_tokens,
                lambda rows: torch.empty((rows, *tail), dtype=dtype, device=device),
            )

        page_ids = workspace("page_ids", torch.int32, width)
        local_pages = workspace("local_pages", torch.int32, width)
        remote_pages = workspace("remote_pages", torch.int32, width)
        is_remote = workspace("is_remote", torch.uint8, width)
        miss = MissDetectionResult(
            local_pages=local_pages,
            remote_pages=remote_pages,
            page_ids=page_ids,
            is_remote=is_remote.view(torch.bool),
            is_remote_u8=is_remote,
        )
        views = (
            miss,
            is_remote,
            workspace("global", torch.int32, width),
            workspace("lens", torch.int32),
        )
        workspaces[views_key] = views
    miss, is_remote, glo, lens = views
    page_out = miss.page_ids if (write_pages or mark is None) else None
    local_out = miss.local_pages if (write_pages or mark is None) else None
    remote_out = miss.remote_pages if (write_pages or mark is None) else None
    detect_args = (
        topk_indices,
        block_table,
        token_to_req,
        is_valid,
        page_out,
        local_out,
        remote_out,
        is_remote,
        glo,
        lens,
        page_block,
    )
    written = tuple(t for t in detect_args[4:10] if t is not None)

    def launch() -> None:
        if mark is not None:
            if token_buffer_args is None:
                detect_ext.detect_mark(
                    *detect_args, *mark.mark_args(), **mark.mark_kwargs()
                )
            else:
                detect_ext.detect_mark_tokbuf(
                    *detect_args,
                    *token_buffer_args,
                    *mark.mark_args(),
                    cand_out=candidates,
                    **mark.mark_kwargs(),
                )
            mark.marked = True
        elif token_buffer_args is None:
            detect_ext.detect_compact_global(*detect_args)
        else:
            detect_ext.detect_compact_global_tokbuf(
                *detect_args, *token_buffer_args, cand_out=candidates
            )

    return miss, glo, lens, launch, written


def detect_split_misses(
    workspaces: dict,
    topk_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    is_valid: torch.Tensor,
    page_block: int,
    token_buffer_args: tuple | None = None,
    candidates: torch.Tensor | None = None,
    mark: PublishReservation | None = None,
) -> tuple[MissDetectionResult, torch.Tensor, torch.Tensor]:
    """Classify each selected token as local or remote and resolve the locals.

    Returns the miss classification plus the left-compacted global slots
    (``block * page_block + offset``) of the local entries and their counts.
    ``workspaces`` keeps the output buffers across steps.

    With ``token_buffer_args`` (the directory arguments ``tokbuf_fill`` takes
    after ``page_block``), a selected token on a non-resident page that the
    token buffer holds resolves to its buffer slot and counts as local, and
    ``candidates`` (when given) receives the token id of every column left
    remote.

    With ``mark`` the same launch also marks the pages the fetch publishes
    (detect_mark, see :mod:`vllm.v1.unified_kv.fused_publish`).
    """
    num_tokens, width = topk_indices.shape
    detect_ext = detect_kernel_module()
    if token_buffer_args is not None and detect_ext is None:
        raise RuntimeError(
            "The Unified KV token buffer requires the CUDA detect extension."
        )
    if mark is not None and detect_ext is None:
        raise RuntimeError("The fused publish requires the CUDA detect extension.")
    if detect_ext is not None:
        miss, glo, lens, launch, _ = detect_split_launch(
            workspaces,
            topk_indices,
            block_table,
            token_to_req,
            is_valid,
            page_block,
            token_buffer_args,
            candidates,
            mark,
        )
        launch()
    else:
        from vllm.v1.unified_kv.miss_detection import detect_remote_pages
        from vllm.v1.unified_kv.split_attention import (
            mask_compact_and_resolve_global,
        )
        from vllm.v1.unified_kv.split_triton_kernels import (
            run_detect_compact_global,
        )

        def _chained():
            miss = detect_remote_pages(
                topk_indices,
                block_table[token_to_req.long()],
                storage_block_size=page_block,
            )
            glo, lens = mask_compact_and_resolve_global(
                topk_indices,
                miss.is_remote,
                token_to_req,
                block_table,
                page_block,
                is_valid,
            )
            return (
                miss.page_ids,
                miss.local_pages,
                miss.remote_pages,
                miss.is_remote,
                glo,
                lens,
            )

        (
            page_ids,
            local_pages,
            remote_pages,
            is_remote,
            glo,
            lens,
        ) = run_detect_compact_global(
            topk_indices, block_table, token_to_req, is_valid, page_block, _chained
        )
        miss = MissDetectionResult(
            local_pages=local_pages,
            remote_pages=remote_pages,
            page_ids=page_ids,
            is_remote=is_remote,
        )
    assert_disjoint_cover(miss.page_ids, miss.local_pages, miss.remote_pages)
    return miss, glo, lens


class _SplitFetch(NamedTuple):
    """A layer's published fetch, carried from detect to its attention."""

    context: Any
    provider: Any
    kv_cache: torch.Tensor
    topk_indices: torch.Tensor
    block_table: torch.Tensor
    page_block: int
    ukv: Any
    token_buffer_args: tuple | None
    candidates: torch.Tensor | None
    miss: Any
    local_indices: torch.Tensor
    local_lens: torch.Tensor
    use_lengths: bool
    bg_copy_worker: Any
    prepared: Any
    async_pipeline: Any
    admission_plan: Any
    # UNIFIED_KV_MLA_GRAPH_FRONT: the detect_mark launch for the segment
    # graph with its layout, and the admission submit deferred until the
    # segment graph (whose detect it reads) is on the stream.
    front: _FrontDetect | None = None
    admission_submit: Callable[[], Any] | None = None


class _FrontDetect(NamedTuple):
    launch: Callable[[], None]
    tensors: tuple[torch.Tensor, ...]
    scalars: tuple


class SegmentIO(NamedTuple):
    """The caller's launches around the split attention, replayed with it.

    ``pre`` writes the query :meth:`SparseMLAUnifiedKVDecoder.forward`
    attends (the MLA Q absorption); ``post`` consumes the merged result (the
    V up-projection). Besides the query and the result they may only touch
    ``tensors``, which join the segment graph's layout.
    """

    pre: Callable[[], None]
    post: Callable[[torch.Tensor], None]
    tensors: tuple[torch.Tensor, ...]


class SparseMLAUnifiedKVDecoder:
    """Split decode of one partial-residency sparse MLA layer."""

    def __init__(self, layer_name: str, softmax_scale: float, padded_heads: int):
        self.layer_name = layer_name
        self.softmax_scale = softmax_scale
        self.padded_heads = padded_heads
        self._provider: StagingProviderProtocol | None = None
        # (step metadata, kv cache, fetch) of a begin() not yet attended.
        self._begun: tuple[Any, torch.Tensor, _SplitFetch | None] | None = None
        self._detect_ws: dict = {}
        self._stats_calls = 0
        self._stats_window: dict[str, Any] = {}
        self._prev_remote: dict[str, set[int]] = {}
        self._ticket_kinds: set[str] = set()
        self._stats_enabled = _SPLIT_STATS_EVERY > 0 and ".layers.0." in layer_name
        self._log_ticket_kind = ".layers.0." in layer_name
        # Persistent padded-Q and merged-output buffers (bucketed_rows): the
        # fused segment graph bakes their addresses.
        # Persistent buckets plus their per-row-count views.
        self._q_pad: dict[tuple, Any] = {}
        self._out: dict[tuple, Any] = {}
        self._candidates: dict[tuple, torch.Tensor] = {}
        self._local_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        # (token-buffer tags tensor, layout of the directory tensors).
        self._tables_layout: tuple[torch.Tensor, tuple] | None = None
        self._segment_graphs = LayoutGraphCache(
            f"{layer_name} split segment",
            enabled=_SEGMENT_GRAPH,
            keep_graphs=GRAPH_FRONT,
        )
        self._triton_checks = 0
        # (ids, layout) of the persistent buffers a front detect launch bakes.
        self._front_layout: tuple[tuple, tuple] | None = None
        # Cached layout of fused_launch persistent buffers.
        self._fused_layout: tuple[tuple, tuple] | None = None
        # Whether this decoder layer has a sibling MoE layer (for post_moe hook).
        self._has_moe: bool | None = None

    def _has_moe_layer(self) -> bool:
        if self._has_moe is None:
            has_moe = False
            if ".self_attn" in self.layer_name and is_forward_context_available():
                layer_prefix = self.layer_name.rsplit(".self_attn", 1)[0]
                moe_prefix = f"{layer_prefix}.mlp."
                no_compile = get_forward_context().no_compile_layers
                has_moe = any(k.startswith(moe_prefix) for k in no_compile)
            self._has_moe = has_moe
        return self._has_moe

    def _staging_provider(self):
        if self._provider is None:
            from vllm.v1.unified_kv.staging_registry import (
                get_staging_provider,
                has_staging_provider,
            )

            if has_staging_provider(self.layer_name):
                self._provider = get_staging_provider(self.layer_name)
        return self._provider

    def _detect(
        self,
        topk_indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        is_valid: torch.Tensor,
        page_block: int,
        token_buffer_args: tuple | None = None,
        candidates: torch.Tensor | None = None,
        mark: PublishReservation | None = None,
    ) -> tuple[MissDetectionResult, torch.Tensor, torch.Tensor]:
        return detect_split_misses(
            self._detect_ws,
            topk_indices,
            block_table,
            token_to_req,
            is_valid,
            page_block,
            token_buffer_args,
            candidates,
            mark,
        )

    def _token_buffer_args(self, ukv: SparseMLAUnifiedKVMetadata) -> tuple | None:
        """Directory arguments this layer-step's detect and fill share.

        None when the step does not use the token buffer. Detect and fill
        must agree on this: a fill after a detect that skipped lookups would
        buffer tokens the buffer already holds.
        """
        token_buffer = get_token_buffer()
        if token_buffer is None or not token_buffer.active(ukv.num_decodes):
            return None
        layer = token_buffer_layer_ordinal(self.layer_name)
        if layer < 0:
            raise RuntimeError(
                f"Unified KV token buffer has no directory for {self.layer_name!r}."
            )
        if token_buffer.fill_mode == "merged":
            logger.warning_once(
                "The sparse MLA split decoder fills the Unified KV token buffer "
                "inline or on the side stream; UNIFIED_KV_TOKEN_BUFFER_FILL="
                "merged applies to DeepSeek V4."
            )
        tables = token_buffer.tables()
        return (
            tables.tags,
            tables.last,
            tables.score,
            tables.blocks,
            tables.row_ids,
            ukv.seq_lens,
            tables.stats,
            layer,
            tables.policy,
            tables.log2_decay,
        )

    def _fill_candidates(self, token_buffer_args: tuple, topk_indices: torch.Tensor):
        """Detect's copy of the remote token ids when the fill leaves the stream.

        A side-stream fill may run after the next layer's indexer has
        overwritten the shared top-k buffer, so it reads this copy instead.
        """
        token_buffer = get_token_buffer()
        assert token_buffer is not None
        if not token_buffer.forks_fill(token_buffer_args[7]):
            return None
        rows, width = topk_indices.shape
        key = ("view", rows, width, topk_indices.device)
        view = self._candidates.get(key)
        if view is None:
            view = bucketed_rows(
                self._candidates,
                (width, topk_indices.device),
                rows,
                lambda n: torch.empty(
                    (n, width), dtype=torch.int32, device=topk_indices.device
                ),
            )
            self._candidates[key] = view
        return view

    def _fill_token_buffer(
        self,
        token_buffer_args: tuple,
        *,
        topk_indices: torch.Tensor,
        candidates: torch.Tensor | None = None,
        miss: MissDetectionResult,
        prepared,
        block_table: torch.Tensor,
        ukv: SparseMLAUnifiedKVMetadata,
        local_cache: torch.Tensor,
        page_block: int,
    ) -> None:
        """Copy this step's still-missing tokens from staging into the buffer.

        With ``candidates`` the fill forks onto the token buffer's side stream;
        the next split layer joins it before its fetch claims a staging
        partition.
        """
        token_buffer = get_token_buffer()
        assert token_buffer is not None
        args, layout = self._fill_args(
            token_buffer_args,
            topk_indices if candidates is None else candidates,
            miss,
            prepared,
            block_table,
            ukv,
            local_cache,
            page_block,
        )
        ext = detect_kernel_module()
        if candidates is None:
            ext.tokbuf_fill(*args, **layout)
            return
        layer = token_buffer_args[7]

        def _launch_fork() -> None:
            ext.tokbuf_fill(*args, *token_buffer.fork_handles(layer, ext), **layout)
            token_buffer.fill_forked(layer, args)

        if get_tokbuf_fill_hook() != "inline_pre" and self._has_moe_layer():
            token_buffer.defer_fork_fill(_launch_fork)
        else:
            _launch_fork()

    @staticmethod
    def _fill_args(
        token_buffer_args: tuple,
        topk: torch.Tensor,
        miss: MissDetectionResult,
        prepared,
        block_table: torch.Tensor,
        ukv: SparseMLAUnifiedKVMetadata,
        local_cache: torch.Tensor,
        page_block: int,
    ) -> tuple[tuple, dict[str, int]]:
        """``tokbuf_fill``'s positional arguments and its row-layout keywords."""
        tables = get_token_buffer().tables()
        is_remote_u8 = miss.is_remote_u8
        if is_remote_u8 is None:
            is_remote_u8 = miss.is_remote.view(torch.uint8)
        remote_2d = getattr(prepared, "remote_indices_2d", None)
        if remote_2d is None or remote_2d.shape[0] != topk.shape[0]:
            remote_2d = prepared.remote_indices.reshape(topk.shape[0], -1)
        args = (
            topk,
            is_remote_u8,
            remote_2d,
            prepared.remote_lens,
            block_table,
            ukv.token_to_req,
            ukv.is_valid,
            local_cache,
            prepared.staging_cache,
            page_block,
            *token_buffer_args,
        )
        return args, dict(
            value_bytes=tables.value_bytes, scale_bytes=tables.scale_bytes
        )

    def _fill_layout(self, args: tuple, layout: dict[str, int]) -> tuple:
        """What a segment graph recording ``tokbuf_fill(*args, **layout)``
        bakes beyond the segment's own tensors (the two caches)."""
        # args[10:15] and args[16] are the directory tensors, allocated once
        # with the buffer: their layout is computed once per tables object.
        memo = self._tables_layout
        if memo is None or memo[0] is not args[10]:
            memo = (args[10], tensor_layout((*args[10:15], args[16]), ()))
            self._tables_layout = memo
        # args[0:7]: topk, is_remote, remote_indices, remote_lens, block_table,
        # token_to_req, is_valid; args[15]: seq_lens.
        scalars = (args[9], *args[17:], layout["value_bytes"], layout["scale_bytes"])
        return scalars + memo[1] + tensor_layout((*args[0:7], args[15]), ())

    def _attend(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Both index sets are left-compacted with UNSELECTED (-1) tails, so
        # ``lengths`` (their valid counts) only lets the kernel skip the tail.
        meta = _shared_sched_meta(q.shape[0], q.shape[2], indices.shape[-1], q.device)
        return flash_mla_with_kvcache(
            q=q,
            k_cache=cache.unsqueeze(-2),
            block_table=None,
            cache_seqlens=None,
            head_dim_v=512,
            tile_scheduler_metadata=meta,
            is_fp8_kvcache=True,
            indices=indices.view(q.shape[0], 1, -1),
            softmax_scale=self.softmax_scale,
            topk_length=lengths if meta.have_initialized else None,
        )

    def _attend_single(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        staging_cache: torch.Tensor,
        remote_indices: torch.Tensor,
        remote_lengths: torch.Tensor,
        wait: tuple[int, int, int, int, int],
        out: torch.Tensor,
    ) -> None:
        """Both passes and the merge in one launch, into ``out``: the fetched
        tokens are attended after the local ones, behind an in-kernel wait on
        ``wait`` (the session's completion words)."""
        rows = q.shape[0]
        meta = _shared_sched_meta(
            rows, q.shape[2], indices.shape[-1], q.device, remote_indices.shape[-1]
        )
        # Pre-initialize the shared full-width schedule outside any CUDA graph
        # capture (using a zero-overhead dummy call with extra_kv_wait=None so
        # we never block on an un-published fetch) before segment graph capture
        # runs. That guarantees meta.have_initialized=True on the very first
        # captured segment, avoiding both capture-time allocations and stale
        # topk_length=None inside the graph!
        if not meta.have_initialized:
            assert not torch.cuda.is_current_stream_capturing(), (
                "FlashMLA sched_meta must be initialized before CUDA graph capture"
            )
            flash_mla_with_kvcache(
                q=q,
                k_cache=cache.unsqueeze(-2),
                block_table=None,
                cache_seqlens=None,
                head_dim_v=512,
                tile_scheduler_metadata=meta,
                is_fp8_kvcache=True,
                indices=indices.view(rows, 1, -1),
                softmax_scale=self.softmax_scale,
                topk_length=None,
                extra_k_cache=staging_cache.unsqueeze(-2),
                extra_indices_in_kvcache=remote_indices.view(rows, 1, -1),
                extra_topk_length=remote_lengths,
                out=out,
                extra_kv_wait=None,
            )
        flash_mla_with_kvcache(
            q=q,
            k_cache=cache.unsqueeze(-2),
            block_table=None,
            cache_seqlens=None,
            head_dim_v=512,
            tile_scheduler_metadata=meta,
            is_fp8_kvcache=True,
            indices=indices.view(rows, 1, -1),
            softmax_scale=self.softmax_scale,
            topk_length=lengths,
            extra_k_cache=staging_cache.unsqueeze(-2),
            extra_indices_in_kvcache=remote_indices.view(rows, 1, -1),
            extra_topk_length=remote_lengths,
            out=out,
            extra_kv_wait=wait,
        )

    def _q_pad_views(
        self,
        num_tokens: int,
        num_heads: int,
        dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``([tokens, 1, padded_heads, dim]`` padded Q, its real-head view)."""
        key = ("views", num_tokens, num_heads, dim, dtype, device)
        views = self._q_pad.get(key)
        if views is None:
            buf = bucketed_rows(
                self._q_pad,
                (dim, dtype, device),
                num_tokens,
                lambda rows: torch.zeros(
                    (rows, self.padded_heads, dim), dtype=dtype, device=device
                ),
            )
            views = (buf.unsqueeze(1), buf[:, :num_heads])
            self._q_pad[key] = views
        return views

    def padded_q_target(
        self,
        num_tokens: int,
        num_heads: int,
        dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        """The real-head view of the padded-Q buffer, for the Q concat to fill.

        :meth:`forward` then pads ``q`` without a copy. None when no padding
        is needed.
        """
        if num_heads >= self.padded_heads:
            return None
        return self._q_pad_views(num_tokens, num_heads, dim, dtype, device)[1]

    def _padded_q(self, q: torch.Tensor, copy: bool = True) -> torch.Tensor:
        """``[tokens, 1, padded_heads, dim]`` ``q`` with zero pad heads.

        ``copy=False`` only resolves the buffer, for a ``q`` written later.
        """
        num_tokens, num_heads, dim = q.shape
        if num_heads >= self.padded_heads:
            return q.unsqueeze(1)
        padded, target = self._q_pad_views(
            num_tokens, num_heads, dim, q.dtype, q.device
        )
        if copy and (
            q.data_ptr() != target.data_ptr() or q.stride() != target.stride()
        ):
            target.copy_(q)
        return padded

    def _out_views(
        self, q_padded: torch.Tensor, num_heads: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(merged-output buffer shaped like ``q_padded``, its real-head result)."""
        rows, _, heads, _ = q_padded.shape
        key = ("views", rows, heads, num_heads, q_padded.dtype, q_padded.device)
        views = self._out.get(key)
        if views is None:
            tail = (1, heads, 512)
            merged = bucketed_rows(
                self._out,
                (tail, q_padded.dtype, q_padded.device),
                rows,
                lambda n: torch.empty(
                    (n, *tail), dtype=q_padded.dtype, device=q_padded.device
                ),
            )
            views = (merged, merged.squeeze(1)[:, :num_heads])
            self._out[key] = views
        return views

    def _log_split_stats(
        self, local_indices, prepared, remote_lse, topk_indices, miss, ukv
    ) -> None:
        self._stats_calls += 1
        window = self._stats_window
        if not window:
            # Fetched pages by selected-token count: 1, 2, 3-4, ..., 33-64.
            window.update(local=0, staged=0, pages=0, hist=[0] * 7, reused=0, remote=0)
        window["local"] += int((local_indices >= 0).sum().item())
        window["staged"] += int((prepared.remote_indices >= 0).sum().item())
        rows = torch.arange(miss.remote_pages.shape[0], device=topk_indices.device)
        keys = (rows.unsqueeze(1).to(torch.int64) << 32) | miss.remote_pages
        _, tokens_per_page = torch.unique(
            keys[miss.remote_pages >= 0], return_counts=True
        )
        window["pages"] += tokens_per_page.numel()
        buckets = torch.ceil(torch.log2(tokens_per_page.float())).long().clamp(0, 6)
        for bucket, count in enumerate(torch.bincount(buckets, minlength=7).tolist()):
            window["hist"][bucket] += count
        topk_cpu, remote_cpu = topk_indices.cpu(), miss.is_remote.cpu()
        current: dict[str, set[int]] = {}
        for row, request_id in enumerate(ukv.token_request_ids):
            if request_id is not None:
                current[request_id] = set(topk_cpu[row][remote_cpu[row]].tolist())
        for request_id, tokens in current.items():
            window["reused"] += len(tokens & self._prev_remote.get(request_id, set()))
            window["remote"] += len(tokens)
        self._prev_remote = current
        if self._stats_calls % _SPLIT_STATS_EVERY:
            return
        token_buffer = get_token_buffer()
        # Cumulative over every layer, unlike the per-window counts above.
        buffer_stats = (
            token_buffer.tables().stats.sum(0).tolist()
            if token_buffer is not None and token_buffer.num_layers > 0
            else None
        )
        logger.info(
            "UKV split stats %s call=%d over %d steps: local_tokens=%d "
            "remote_tokens=%d fetched_pages=%d tokens_per_fetched_page"
            "[1,2,3-4,5-8,9-16,17-32,33-64]=%s remote_reuse=%.4f "
            "remote_lse_finite=%d token_buffer_all_layers=%s",
            self.layer_name,
            self._stats_calls,
            _SPLIT_STATS_EVERY,
            window["local"],
            window["staged"],
            window["pages"],
            window["hist"],
            window["reused"] / max(window["remote"], 1),
            torch.isfinite(remote_lse).sum().item(),
            None if buffer_stats is None else dict(zip(STAT_NAMES, buffer_stats)),
        )
        window.clear()

    def begin(
        self,
        num_tokens: int,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        block_table: torch.Tensor,
        req_id_per_token: torch.Tensor,
        page_block: int,
        ukv: SparseMLAUnifiedKVMetadata,
    ) -> None:
        """Detect this layer's misses and publish their fetch, ahead of Q.

        Nothing up to the publish reads the query, so the caller runs this
        before the Q absorption and concat: those kernels then overlap the
        fetch instead of delaying its start. :meth:`forward` resumes from the
        published fetch of the same step metadata.
        """
        self._drop_begun()
        self._begun = (
            ukv,
            kv_cache,
            self._begin(
                num_tokens,
                kv_cache,
                topk_indices,
                block_table,
                req_id_per_token,
                page_block,
                ukv,
            ),
        )

    def _drop_begun(self) -> None:
        begun, self._begun = self._begun, None
        if begun is not None and begun[2] is not None:
            # The layer never reached its attention (the step raised in
            # between); its fetch still owns staging and writeback state.
            fetch = begun[2]
            self._abandon(
                fetch.prepared,
                fetch.provider,
                fetch.async_pipeline,
                fetch.bg_copy_worker,
            )

    def forward(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        block_table: torch.Tensor,
        req_id_per_token: torch.Tensor,
        page_block: int,
        ukv: SparseMLAUnifiedKVMetadata,
        io: SegmentIO | None = None,
    ) -> torch.Tensor | None:
        """Attend ``q`` (decode tokens) over local + fetched remote pages.

        ``kv_cache`` must be the bound persistent cache itself: the admission
        worker copies into it from another thread, outside inference mode,
        where in-place writes to views created under inference mode fail.

        With ``io``, ``io.pre`` writes ``q`` first and ``io.post`` consumes
        the result, inside the segment graph when it replays.

        Returns ``(num_decode_tokens, num_heads, 512)``, or None when a
        peer-fetch fault was recorded for this step (the runner aborts the
        step on every rank together after the forward pass); ``io`` then
        may not have run.
        """
        begun = self._begun
        if begun is not None and begun[0] is ukv and begun[1] is kv_cache:
            self._begun = None
            fetch = begun[2]
        else:
            self._drop_begun()
            fetch = self._begin(
                q.shape[0],
                kv_cache,
                topk_indices,
                block_table,
                req_id_per_token,
                page_block,
                ukv,
            )
        if fetch is None:
            return None
        return self._finish(q, fetch, io)

    def _begin(
        self,
        num_tokens: int,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        block_table: torch.Tensor,
        req_id_per_token: torch.Tensor,
        page_block: int,
        ukv: SparseMLAUnifiedKVMetadata,
    ) -> _SplitFetch | None:
        provider = self._staging_provider()
        if provider is None:
            raise RuntimeError(
                "Unified KV split decode reached a partial layer with no "
                f"staging provider for {self.layer_name!r}."
            )
        context = get_forward_context() if is_forward_context_available() else None
        if context is not None and context.additional_kwargs.get(
            UKV_PEER_FETCH_FAULT_CTX_KEY
        ):
            return None
        from vllm.v1.unified_kv.patch_worker import flush_patches

        flush_patches()

        config = get_unified_kv_config()
        pf_session = getattr(provider, "_peer_fetch", None)
        nvls_hot_wb_active = bool(
            config.nvls_hot_wb
            and config.conserve_pool
            and config.hot_max_swaps > 0
            and pf_session is not None
            and getattr(pf_session, "nvls_hot_wb_ready", False)
        )
        if config.conserve_pool and not nvls_hot_wb_active:
            # This layer's previous writebacks must have landed on the
            # producer before detect reads the block table: a page whose swap
            # is still in flight reads as remote, and fetching it names a row
            # the producer already released to us.
            try:
                provider.drain_pending_remaps(wait=True, layer_name=self.layer_name)
            except Exception as error:
                logger.exception("UKV writeback drain failed on %s", self.layer_name)
                if context is not None:
                    context.additional_kwargs[UKV_PEER_FETCH_FAULT_CTX_KEY] = (
                        getattr(
                            error, "fault_code", UKV_FAULT_HOST_WRITEBACK_DRAIN_TIMEOUT
                        ),
                        getattr(error, "fault_detail", 0),
                    )
                return None

        num_decodes = ukv.num_decodes
        if topk_indices.shape[0] != num_tokens:
            topk_indices = topk_indices[:num_tokens]
        if block_table.shape[0] != num_decodes:
            block_table = block_table[:num_decodes]
        token_buffer_args = self._token_buffer_args(ukv)
        candidates = (
            None
            if token_buffer_args is None
            else self._fill_candidates(token_buffer_args, topk_indices)
        )

        from vllm.v1.unified_kv.writeback_worker import get_bg_copy_worker

        bg_copy_worker = (
            get_bg_copy_worker()
            if (config.conserve_pool and not nvls_hot_wb_active)
            else None
        )
        admission_pipeline = None
        plan_pipeline = None
        if config.worker_page_placement and config.worker_placement_fast_path:
            if not config.conserve_pool:
                # A peer-fetched request's static warm set is decode-owned
                # and, with no writeback path, pinned in the worker LRU for
                # the request's lifetime; it is every resident prompt page of
                # this layer, so admission could never find a victim.
                if not config.peer_fetch_enabled:
                    from vllm.v1.unified_kv.worker_placement import (
                        get_admission_pipeline,
                    )

                    admission_pipeline = get_admission_pipeline(ukv.worker_lru)
            elif (
                not nvls_hot_wb_active
                and getattr(pf_session, "ready", False)
                and not getattr(pf_session, "is_multi_producer", False)
            ):
                from vllm.v1.unified_kv.worker_placement import (
                    get_conserve_admission_pipeline,
                )

                plan_pipeline = get_conserve_admission_pipeline(ukv.worker_lru)
        arena = provider.arena
        step_page_bound, staging_units = _staging_claim(
            arena, ukv, topk_indices.shape[1], page_block
        )
        # With row-masked fetches (copy_mode 9) only the pages admission may
        # install need to be staged whole: the hot planner only ever takes
        # the hot_max_swaps hottest misses, the LRU planner any of them.
        if nvls_hot_wb_active:
            full_pages_per_request = config.hot_max_swaps
        elif plan_pipeline is None and admission_pipeline is None:
            full_pages_per_request = 0
        elif config.eviction_policy == "hot" and config.hot_max_swaps > 0:
            full_pages_per_request = config.hot_max_swaps
        else:
            full_pages_per_request = -1

        step_row_bound = _step_row_bound(
            arena, ukv, topk_indices.shape[1], page_block, full_pages_per_request
        )
        reservation = None
        front = None
        grouping = None
        pages_cap = min(_MAX_GROUPING_PAGES, topk_indices.numel())
        if (
            FUSED_GROUPING
            and plan_pipeline is not None
            and ukv.worker_lru is not None
            and topk_indices.shape[0] == ukv.token_to_req.numel()
            and pages_cap > 0
        ):
            from vllm.v1.unified_kv.worker_placement import _wants_token_counts

            grouping = (num_decodes, pages_cap, _wants_token_counts(ukv.worker_lru))
        try:
            if FUSED_PUBLISH and hasattr(provider, "reserve_publish"):
                page_stride = page_stride_for(block_table.shape[1])
                active_words = 0
                if page_stride is not None and ukv.seq_lens_cpu and num_decodes > 0:
                    max_seq = max(ukv.seq_lens_cpu[:num_decodes])
                    # Guard against off-by-one/speculative draft tokens and
                    # clamp to page_stride.
                    max_pages = min(
                        block_table.shape[1],
                        (max_seq + page_block - 1) // page_block + 2,
                    )
                    cand_words = max(1, (max_pages + 31) // 32)
                    if cand_words < page_stride // 32:
                        active_words = cand_words
                reservation = provider.reserve_publish(
                    req_ids=req_id_per_token[:num_tokens],
                    topk_indices=topk_indices,
                    page_stride=page_stride,
                    request_ids=ukv.request_ids,
                    request_generations=ukv.request_generations,
                    token_request_ids=ukv.token_request_ids,
                    token_request_generations=ukv.token_request_generations,
                    full_pages_per_request=full_pages_per_request,
                    step_page_bound=step_page_bound,
                    staging_units=staging_units,
                    active_words=active_words,
                    **(
                        {}
                        if step_row_bound is None
                        else {"step_row_bound": step_row_bound}
                    ),
                    **({} if grouping is None else {"grouping": grouping}),
                )
        except PeerFetchUnavailable as exc:
            return self._ineligible(context, exc)
        # Skip page_out/local_out/remote_out stores in detect_mark when no
        # downstream consumer (admission without fused grouping, stats, or
        # debug assertions) reads them.
        from vllm.v1.unified_kv.split_attention import _ASSERT_DISJOINT_COVER

        need_detect_pages = (
            not _SKIP_UNUSED_DETECT_PAGES
            or self._stats_enabled
            or _ASSERT_DISJOINT_COVER
            or (
                ukv.worker_lru is not None
                and (plan_pipeline is not None or admission_pipeline is not None)
                and grouping is None
            )
        )
        try:
            if reservation is not None and GRAPH_FRONT and not self._stats_enabled:
                # The detect_mark and publish_and_map launches become the
                # first nodes of this layer's segment graph.
                reservation.deferred = True
                miss, local_indices, local_lens, launch, written = detect_split_launch(
                    self._detect_ws,
                    topk_indices,
                    block_table,
                    ukv.token_to_req,
                    ukv.is_valid,
                    page_block,
                    token_buffer_args,
                    candidates,
                    reservation,
                    write_pages=need_detect_pages,
                )
                # Route A: single-kernel cooperative detect + publish + O(1) map.
                # Eligible when page_block == 16, bitmask_only (no grouping,
                # no selected_counts/widening), uniform rows_per_req in {1,2,3}
                # with request r owning rows [r*k, (r+1)*k), token-addressed
                # staging, no page_out consumers, and cooperative launch
                # occupancy allows num_requests.
                use_dpm = False
                dpm_rows_per_req = (
                    num_tokens // reservation.num_requests
                    if reservation.num_requests > 0
                    and num_tokens % reservation.num_requests == 0
                    else 0
                )
                if (
                    DETECT_PUBLISH_MAP
                    and page_block == 16
                    and not need_detect_pages
                    and reservation.row_masks
                    and not reservation.counts
                    and reservation.grouping_pages_cap == 0
                    and (reservation.full_pages_per_request <= 0 or nvls_hot_wb_active)
                    and dpm_rows_per_req in (1, 2, 3)
                    and getattr(reservation.session, "token_rows", False)
                    and hasattr(reservation.session._ext, "can_detect_publish_map")
                    and provider._rows_are_uniform_ordinals(
                        reservation.identity, dpm_rows_per_req
                    )
                ):
                    raw_active_pages = (
                        reservation.active_words * 32
                        if reservation.active_words > 0
                        else reservation.acc.page_stride
                    )
                    from vllm.v1.unified_kv.full_step_graph import (
                        _bucket_dpm_active_pages,
                    )

                    dpm_active_pages = _bucket_dpm_active_pages(
                        raw_active_pages, reservation.acc.page_stride
                    )
                    tb_slots = (
                        int(token_buffer_args[0].shape[2])
                        if token_buffer_args is not None
                        else 0
                    )
                    can_dpm = (
                        reservation.session._ext.can_detect_publish_map(
                            reservation.num_requests,
                            dpm_active_pages,
                            token_buffer_args is not None,
                            tb_slots,
                            dpm_rows_per_req,
                        )
                        if dpm_rows_per_req > 1
                        else reservation.session._ext.can_detect_publish_map(
                            reservation.num_requests,
                            dpm_active_pages,
                            token_buffer_args is not None,
                            tb_slots,
                        )
                    )
                    if can_dpm:
                        dpm_flags = 0
                        if (
                            _DPM_DEAD_STORE_PRUNE
                            and FUSED_PUBLISH_CHECK_EVERY == 0
                            and _SPLIT_STATS_EVERY == 0
                            and _SINGLE_PASS_CHECK_EVERY == 0
                            and _MISS_RECORDER is None
                        ):
                            if plan_pipeline is None and admission_pipeline is None:
                                dpm_flags |= _DPM_FLAG_SKIP_PLAN_OUT
                            if (
                                _SINGLE_PASS
                                and _single_pass_available()
                                and _kernel_takes_topk_length(topk_indices.device)
                                and hasattr(
                                    reservation.session, "completion_wait_words"
                                )
                                and reservation.session.completion_wait_words()
                                is not None
                            ):
                                dpm_flags |= _DPM_FLAG_SKIP_TAIL_FILL
                            if (
                                token_buffer_args is not None
                                and os.environ.get("UNIFIED_KV_LOG_MISS_STATS", "0")
                                != "1"
                            ):
                                dpm_flags |= _DPM_FLAG_SKIP_TB_STATS
                        hot_wb_kwargs: dict[str, Any] | None = None
                        if nvls_hot_wb_active:
                            hot_ws = reservation.session.get_hot_wb_workspace(
                                max_pages=int(block_table.shape[1]),
                            )
                            from vllm.v1.unified_kv.full_step_graph import (
                                is_full_step_capturing,
                            )

                            if not is_full_step_capturing() and (
                                reservation.layer_index == 0
                                or hot_ws._host_step == 0
                            ):
                                prompt_pages_list = [
                                    int(p)
                                    for p in (
                                        getattr(ukv, "prompt_logical_pages", None) or ()
                                    )
                                ] or None
                                hot_ws.prepare_step(
                                    prefill_request_ids=[
                                        int(x)
                                        for x in reservation.prefill_request_ids.tolist()
                                    ],
                                    request_generations=getattr(
                                        ukv, "request_generations", None
                                    ),
                                    prompt_logical_pages=prompt_pages_list,
                                    fallback_pages=int(block_table.shape[1]),
                                    advance_step=True,
                                )
                            hot_wb_kwargs = hot_ws.dpm_hot_wb_kwargs(
                                layer_index=reservation.layer_index,
                                num_requests=reservation.num_requests,
                                hot_max_swaps=config.hot_max_swaps,
                                hot_threshold=config.hot_threshold,
                                hot_decay=config.hot_decay,
                                protected_sink_pages=2,
                            )
                        reservation.detect_publish_map_args = {
                            "block_table": block_table,
                            "token_to_req": ukv.token_to_req,
                            "mask_out": miss.is_remote_u8,
                            "global_out": local_indices,
                            "len_out": local_lens,
                            "candidates": candidates,
                            "token_buffer_args": token_buffer_args,
                            "active_pages": dpm_active_pages,
                            "flags": dpm_flags,
                            "hot_wb_kwargs": hot_wb_kwargs,
                        }
                        use_dpm = True
                if use_dpm:
                    # The single-kernel DPM executes detect+publish+map inside
                    # fused_launch.launch(); front.launch() is a no-op while
                    # front.tensors/scalars keep all detect/tokbuf layouts in
                    # the segment graph cache key.
                    launch = lambda: None  # noqa: E731
                front = self._front_detect(
                    launch,
                    written,
                    topk_indices,
                    block_table,
                    ukv,
                    token_buffer_args,
                    candidates,
                    reservation,
                    page_block,
                    write_pages=need_detect_pages,
                )
            else:
                miss, local_indices, local_lens = self._detect(
                    topk_indices,
                    block_table,
                    ukv.token_to_req,
                    ukv.is_valid,
                    page_block,
                    token_buffer_args,
                    candidates,
                    reservation,
                )
            use_lengths = _kernel_takes_topk_length(topk_indices.device)
            if _MISS_RECORDER is not None and front is None:
                from vllm.v1.unified_kv.staging_registry import (
                    staging_provider_names,
                )

                _MISS_RECORDER.observe_layer(
                    self.layer_name,
                    staging_provider_names,
                    topk_indices,
                    miss.is_remote,
                    ukv,
                    page_block,
                    block_table=block_table,
                )

            claimed = (
                arena.next_span(staging_units)
                if step_page_bound is not None
                else (getattr(arena, "next_partition", 0),)
            )
            for partition in claimed:
                if admission_pipeline is not None:
                    admission_pipeline.drain(partition)
                if plan_pipeline is not None:
                    # Parked writebacks of the partitions this fetch claims
                    # still read their staging slots; retiring them is also
                    # what releases them.
                    plan_pipeline.retire_staging_partition(partition)
            if plan_pipeline is None and bg_copy_worker is not None:
                bg_copy_worker.wait_event_on_current_stream()
            token_buffer = get_token_buffer()
            if token_buffer is not None:
                # The previous split layer's side-stream fill still reads its
                # staging partition.
                token_buffer.join_fill()

            prepared = provider.submit(
                req_ids=req_id_per_token[:num_tokens],
                is_valid=ukv.is_valid,
                topk_indices=topk_indices,
                is_remote=miss.is_remote,
                storage_block_size=page_block,
                request_ids=ukv.request_ids,
                request_generations=ukv.request_generations,
                token_request_ids=ukv.token_request_ids,
                token_request_generations=ukv.token_request_generations,
                full_pages_per_request=full_pages_per_request,
                step_page_bound=step_page_bound,
                staging_units=staging_units,
                **(
                    {} if step_row_bound is None else {"step_row_bound": step_row_bound}
                ),
                **({} if reservation is None else {"reservation": reservation}),
            )
        except PeerFetchUnavailable as exc:
            if reservation is not None:
                reservation.discard()
            return self._ineligible(context, exc)
        except BaseException:
            if reservation is not None:
                reservation.discard()
            raise

        if self._log_ticket_kind:
            ticket_kind = type(getattr(prepared, "ticket", None)).__name__
            if ticket_kind not in self._ticket_kinds:
                self._ticket_kinds.add(ticket_kind)
                logger.info(
                    "UKV split fetch path on %s: %s", self.layer_name, ticket_kind
                )
        admits = ukv.worker_lru is not None and getattr(
            prepared, "compact_slots", False
        )
        async_pipeline = admission_pipeline if admits else None
        admission_plan = None

        def submit_admission():
            if plan_pipeline is not None and admits:
                if bg_copy_worker is None:
                    raise RuntimeError(
                        "Unified KV conservation requires the native writeback "
                        "copy worker."
                    )
                from vllm.v1.unified_kv.worker_placement import (
                    get_prepared_writeback_layer,
                )

                # Victims go to scratch and are written back to the producer;
                # the plan overlaps attention and its copies wait for arm().
                return plan_pipeline.submit_writeback(
                    prepared=prepared,
                    provider=provider,
                    writeback_worker=bg_copy_worker,
                    metadata=ukv,
                    persistent_kv_cache=kv_cache,
                    page_ids=miss.page_ids,
                    remote_pages=miss.remote_pages,
                    token_to_req=ukv.token_to_req,
                    is_valid=ukv.is_valid,
                    layer_name=self.layer_name,
                    group_idx=ukv.group_idx,
                    request_ids=ukv.request_ids,
                    request_generations=ukv.request_generations,
                    prompt_lens=ukv.prompt_lens,
                    access_steps=ukv.seq_lens_cpu,
                    tokens_per_page=page_block,
                    num_requests=num_decodes,
                    block_table_cpu=ukv.block_table_cpu,
                    block_table_row_lens=ukv.block_table_row_lens,
                    row_index_map=ukv.row_index_map,
                    prepared_step=get_prepared_writeback_layer(
                        self.layer_name, ukv, provider, kv_cache
                    ),
                    fused_grouping=getattr(prepared, "fused_grouping", None),
                )
            elif async_pipeline is not None:
                async_pipeline.submit(
                    prepared=prepared,
                    provider=provider,
                    page_ids=miss.page_ids,
                    remote_pages=miss.remote_pages,
                    token_to_req=ukv.token_to_req,
                    is_valid=ukv.is_valid,
                    persistent_kv_cache=kv_cache,
                    layer_name=self.layer_name,
                    group_idx=ukv.group_idx,
                    num_requests=num_decodes,
                    request_ids=ukv.request_ids,
                    request_generations=ukv.request_generations,
                    prompt_lens=ukv.prompt_lens,
                    access_steps=ukv.seq_lens_cpu,
                    block_table_cpu=ukv.block_table_cpu,
                    block_table_gpu=ukv.block_table_gpu,
                    block_table_row_lens=ukv.block_table_row_lens,
                    row_index_map=ukv.row_index_map,
                    tokens_per_page=page_block,
                    staging_slot_base=getattr(prepared, "staging_slot_base", 0),
                    staging_partition=getattr(prepared, "staging_partition", 0),
                    mirror_requests=ukv.mirror_requests,
                )
            return None

        admission_submit = submit_admission if front is not None else None
        try:
            if admission_submit is None:
                admission_plan = submit_admission()
        except PeerFetchFault as fault:
            self._abandon(prepared, provider, async_pipeline, bg_copy_worker)
            if context is not None:
                context.additional_kwargs[UKV_PEER_FETCH_FAULT_CTX_KEY] = (
                    fault.fault_code,
                    fault.fault_detail,
                )
            return None
        except BaseException:
            self._abandon(prepared, provider, async_pipeline, bg_copy_worker)
            raise
        return _SplitFetch(
            context=context,
            provider=provider,
            kv_cache=kv_cache,
            topk_indices=topk_indices,
            block_table=block_table,
            page_block=page_block,
            ukv=ukv,
            token_buffer_args=token_buffer_args,
            candidates=candidates,
            miss=miss,
            local_indices=local_indices,
            local_lens=local_lens,
            use_lengths=use_lengths,
            bg_copy_worker=bg_copy_worker,
            prepared=prepared,
            async_pipeline=async_pipeline,
            admission_plan=admission_plan,
            front=front,
            admission_submit=admission_submit,
        )

    def _front_detect(
        self,
        launch: Callable[[], None],
        written: tuple[torch.Tensor, ...],
        topk_indices: torch.Tensor,
        block_table: torch.Tensor,
        ukv,
        token_buffer_args: tuple | None,
        candidates: torch.Tensor | None,
        reservation: PublishReservation,
        page_block: int,
        write_pages: bool = True,
    ) -> _FrontDetect:
        """The detect_mark launch with everything its capture bakes in.

        The step's metadata views are re-read each step; the persistent
        buffers' layout is recomputed only when one of them changes.
        """
        acc = reservation.acc
        persistent = (
            *written,
            acc.bitmap,
            acc.selected,
            acc.row_mask_acc,
            acc.selected_counts,
        )
        if candidates is not None:
            persistent += (candidates,)
        if token_buffer_args is not None:
            persistent += (*token_buffer_args[:5], token_buffer_args[6])
        ids = tuple(map(id, persistent))
        memo = self._front_layout
        if memo is None or memo[0] != ids:
            memo = (ids, tensor_layout(persistent, ()))
            self._front_layout = memo
        step_tensors = (
            topk_indices,
            block_table,
            ukv.token_to_req,
            ukv.is_valid,
            reservation.token_to_request,
        )
        if token_buffer_args is not None:
            step_tensors += (token_buffer_args[5],)
        scalars = (
            "detect_mark",
            page_block,
            reservation.num_requests,
            acc.page_stride,
            reservation.flush_all,
            reservation.row_masks,
            reservation.counts,
            reservation.grouping_pages_cap,
            write_pages,
            None if token_buffer_args is None else token_buffer_args[7:],
        ) + memo[1]
        return _FrontDetect(launch, step_tensors, scalars)

    def _check_remote_triton(
        self,
        q_padded: torch.Tensor,
        local_cache: torch.Tensor,
        local_indices: torch.Tensor,
        local_lengths: torch.Tensor | None,
        prepared,
        remote_lengths: torch.Tensor | None,
        merged: torch.Tensor,
        num_heads: int,
    ) -> None:
        """UNIFIED_KV_MLA_REMOTE_TRITON_CHECK: every N-th layer step, rerun
        the FlashMLA remote pass and merge and log the largest difference."""
        self._triton_checks += 1
        if self._triton_checks % REMOTE_ATTN_TRITON_CHECK_EVERY:
            return
        local = self._attend(q_padded, local_cache, local_indices, local_lengths)
        remote = self._attend(
            q_padded, prepared.staging_cache, prepared.remote_indices, remote_lengths
        )
        want = fused_merge_and_sink(*local, *remote, None)[:, :, :num_heads].float()
        diff = (merged[:, :, :num_heads].float() - want).abs().amax(-1)
        # Relative to each (token, head) output vector: both paths round to
        # bf16 (the FlashMLA one twice), about 2**-8 of the vector's scale.
        rel = diff / want.abs().amax(-1).clamp(min=1e-6)
        logger.info(
            "UKV remote Triton check %s step=%d max|diff|=%.3e max_rel=%.2e "
            "over_2^-6=%d/%d",
            self.layer_name,
            self._triton_checks,
            diff.max().item(),
            rel.max().item(),
            int((rel > 2**-6).sum().item()),
            rel.numel(),
        )

    def _check_single_pass(
        self,
        q_padded: torch.Tensor,
        local_cache: torch.Tensor,
        local_indices: torch.Tensor,
        local_lengths: torch.Tensor | None,
        prepared,
        remote_lengths: torch.Tensor | None,
        merged: torch.Tensor,
        num_heads: int,
    ) -> None:
        """UNIFIED_KV_MLA_SINGLE_PASS_CHECK: every N-th layer step, rerun the
        two-pass path (the fetch has landed by now) and log the difference."""
        self._single_checks = getattr(self, "_single_checks", 0) + 1
        if self._single_checks % _SINGLE_PASS_CHECK_EVERY:
            return
        local = self._attend(q_padded, local_cache, local_indices, local_lengths)
        remote = self._attend(
            q_padded, prepared.staging_cache, prepared.remote_indices, remote_lengths
        )
        want = fused_merge_and_sink(*local, *remote, None)[:, :, :num_heads].float()
        diff = (merged[:, :, :num_heads].float() - want).abs().amax(-1)
        # Relative to each (token, head) output vector; the two-pass path
        # rounds both passes to bf16 before merging.
        rel = diff / want.abs().amax(-1).clamp(min=1e-6)
        logger.info(
            "UKV single-pass check %s step=%d max|diff|=%.3e max_rel=%.2e "
            "over_2^-6=%d/%d",
            self.layer_name,
            self._single_checks,
            diff.max().item(),
            rel.max().item(),
            int((rel > 2**-6).sum().item()),
            rel.numel(),
        )

    def _ineligible(self, context, exc: PeerFetchUnavailable) -> None:
        logger.error(
            "Unified KV peer fetch ineligible on %s after READY: %s",
            self.layer_name,
            exc,
        )
        if context is not None:
            context.additional_kwargs[UKV_PEER_FETCH_FAULT_CTX_KEY] = (
                UKV_FAULT_HOST_INELIGIBLE,
                0,
            )

    def _finish(
        self, q: torch.Tensor, fetch: _SplitFetch, io: SegmentIO | None = None
    ) -> torch.Tensor | None:
        (
            context,
            provider,
            kv_cache,
            topk_indices,
            block_table,
            page_block,
            ukv,
            token_buffer_args,
            candidates,
            miss,
            local_indices,
            local_lens,
            use_lengths,
            bg_copy_worker,
            prepared,
            async_pipeline,
            admission_plan,
            front,
            admission_submit,
        ) = fetch
        num_heads = q.shape[1]
        fused_launch = getattr(prepared, "fused_launch", None)
        fill = None
        post_done = False
        try:
            if self._local_cache is None or self._local_cache[0] is not kv_cache:
                self._local_cache = (kv_cache, kv_cache.view(torch.uint8))
            local_cache = self._local_cache[1]
            local_lengths = local_lens if use_lengths else None
            remote_lengths = prepared.remote_lens if use_lengths else None
            result = None
            session = getattr(prepared.ticket, "session", None)
            protocol = (
                getattr(session, "_control_ptr", None),
                getattr(session, "_request_ptr", None),
            )
            if (
                self._stats_enabled
                or not getattr(prepared.ticket, "supports_in_graph_wait", False)
                or None in protocol
            ):
                from vllm.v1.unified_kv.full_step_graph import (
                    get_full_step_capture_context,
                )

                full_ctx = get_full_step_capture_context()
                if full_ctx is not None:
                    full_ctx.mark_invalid(
                        f"layer {self.layer_name} fell back to non-in-graph wait"
                    )
                if front is not None:
                    front.launch()
                    fused_launch.launch()
                if full_ctx is not None:
                    kv_fn = full_ctx.take_deferred_kv_update(self.layer_name)
                    if kv_fn is not None:
                        kv_fn()
                if io is not None:
                    io.pre()
                q_padded = self._padded_q(q)
                local_out, local_lse = self._attend(
                    q_padded, local_cache, local_indices, local_lengths
                )
                provider.wait_stream(prepared)
                remote_out, remote_lse = self._attend(
                    q_padded,
                    prepared.staging_cache,
                    prepared.remote_indices,
                    remote_lengths,
                )
                merged = fused_merge_and_sink(
                    local_out, local_lse, remote_out, remote_lse, None
                )
                if self._stats_enabled:
                    self._log_split_stats(
                        local_indices, prepared, remote_lse, topk_indices, miss, ukv
                    )
            else:
                # One segment: local attention overlaps the fetch, the in-stream
                # spin (it reads the current fetch sequence from the request
                # block) orders the remote pass behind the bytes, and the merge
                # lands in a persistent buffer. The caller's Q absorption and
                # V up-projection, and an inline fill, ride along.
                cfg = get_unified_kv_config()
                mla_bs_chan = None
                mla_bs_starts: list[int] | None = None
                mla_bs_tok_start = 0
                mla_bs_tok_end = int(q.shape[0])
                mla_bs_h_group = num_heads
                if (
                    cfg.mla_batch_split
                    and q.dim() == 3
                    and q.dtype == torch.bfloat16
                    and q.shape[0] >= cfg.mla_batch_split_min_tokens
                    and (q.shape[1] * q.shape[2]) % 8 == 0
                ):
                    from vllm.v1.unified_kv.mla_batch_split import (
                        batch_to_head_a2a,
                        compute_mla_shard_starts,
                        ensure_mla_a2a_channel_from_config,
                        head_to_batch_a2a,
                    )

                    cand_chan = ensure_mla_a2a_channel_from_config(cfg)
                    if cand_chan is not None:
                        T_tot = int(q.shape[0])
                        h_group = num_heads * cand_chan.world_size
                        if h_group in (64, 128) and cand_chan.can_fit(
                            T_tot, num_heads, int(q.shape[2])
                        ):
                            mla_bs_chan = cand_chan
                            (
                                mla_bs_starts,
                                mla_bs_tok_start,
                                mla_bs_tok_end,
                            ) = compute_mla_shard_starts(
                                T_tot, cand_chan.world_size, cand_chan.rank
                            )
                            mla_bs_h_group = h_group

                if mla_bs_chan is not None:
                    mla_bs_t_r = mla_bs_tok_end - mla_bs_tok_start
                    T_tot = int(q.shape[0])
                    q_padded = mla_bs_chan.q_view(
                        mla_bs_t_r, mla_bs_h_group, int(q.shape[2])
                    )
                    merged = mla_bs_chan.out_view(mla_bs_t_r, mla_bs_h_group, 512)
                    result = mla_bs_chan.res_view(T_tot, num_heads, 512)
                    att_local_indices = local_indices.view(T_tot, -1)[
                        mla_bs_tok_start:mla_bs_tok_end
                    ]
                    att_local_lengths = (
                        local_lengths[mla_bs_tok_start:mla_bs_tok_end]
                        if local_lengths is not None
                        else None
                    )
                    att_remote_indices = prepared.remote_indices.view(T_tot, -1)[
                        mla_bs_tok_start:mla_bs_tok_end
                    ]
                    att_remote_lengths = (
                        remote_lengths[mla_bs_tok_start:mla_bs_tok_end]
                        if remote_lengths is not None
                        else None
                    )
                else:
                    mla_bs_t_r = int(q.shape[0])
                    q_padded = self._padded_q(q, copy=io is None)
                    merged, result = self._out_views(q_padded, num_heads)
                    att_local_indices = local_indices
                    att_local_lengths = local_lengths
                    att_remote_indices = prepared.remote_indices
                    att_remote_lengths = remote_lengths

                if (
                    _SEGMENT_FILL
                    and token_buffer_args is not None
                    and candidates is None
                ):
                    fill = self._fill_args(
                        token_buffer_args,
                        topk_indices,
                        miss,
                        prepared,
                        block_table,
                        ukv,
                        local_cache,
                        page_block,
                    )
                # Both passes, the wait and the merge as one FlashMLA launch
                # (UNIFIED_KV_MLA_SINGLE_PASS).
                single_wait = None
                staging = prepared.staging_cache
                if (
                    _SINGLE_PASS
                    and use_lengths
                    and _single_pass_available()
                    and hasattr(session, "completion_wait_words")
                    and staging.dim() == 3
                    and staging.shape[2] == 656
                    and staging.stride(1) == 656
                ):
                    single_wait = session.completion_wait_words()
                    if single_wait is not None and mla_bs_t_r > 0:
                        # Pre-initialize the shared FlashMLA full-width schedule
                        # BEFORE segment graph capture begins (so no metadata
                        # allocation happens inside capture and the captured
                        # call always passes real local_lengths).
                        meta = _shared_sched_meta(
                            q_padded.shape[0],
                            q_padded.shape[2],
                            att_local_indices.shape[-1],
                            q_padded.device,
                            att_remote_indices.shape[-1],
                        )
                        if not meta.have_initialized:
                            dummy_idx = torch.full(
                                (q_padded.shape[0], 1, att_local_indices.shape[-1]),
                                -1,
                                dtype=torch.int32,
                                device=q_padded.device,
                            )
                            dummy_extra_idx = (
                                dummy_idx
                                if att_remote_indices.shape[-1]
                                == att_local_indices.shape[-1]
                                else torch.full(
                                    (
                                        q_padded.shape[0],
                                        1,
                                        att_remote_indices.shape[-1],
                                    ),
                                    -1,
                                    dtype=torch.int32,
                                    device=q_padded.device,
                                )
                            )
                            dummy_zero = torch.zeros(
                                q_padded.shape[0],
                                dtype=torch.int32,
                                device=q_padded.device,
                            )
                            flash_mla_with_kvcache(
                                q=q_padded,
                                k_cache=local_cache.unsqueeze(-2),
                                block_table=None,
                                cache_seqlens=None,
                                head_dim_v=512,
                                tile_scheduler_metadata=meta,
                                is_fp8_kvcache=True,
                                indices=dummy_idx,
                                softmax_scale=self.softmax_scale,
                                topk_length=None,
                                extra_k_cache=staging.unsqueeze(-2),
                                extra_indices_in_kvcache=dummy_extra_idx,
                                extra_topk_length=dummy_zero,
                                out=merged,
                                extra_kv_wait=None,
                            )
                # The remote pass and the merge as one Triton launch
                # (UNIFIED_KV_MLA_REMOTE_TRITON); its scratch is shared by
                # every layer of this shape.
                remote_scratch = None
                if (
                    mla_bs_chan is None
                    and single_wait is None
                    and REMOTE_ATTN_TRITON
                    and remote_attn_supports(num_heads, prepared.staging_cache)
                ):
                    remote_scratch = remote_attn_scratch(
                        q.device,
                        q_padded.shape[0],
                        num_heads,
                        remote_attn_config(q_padded.shape[0]),
                    )

                from vllm.v1.unified_kv.full_step_graph import (
                    FullStepLayerRecord,
                    _build_partition_table,
                    get_full_step_capture_context,
                )

                full_ctx = get_full_step_capture_context()
                hot_wb_cfg = cfg
                hot_wb_in_seg = bool(
                    hot_wb_cfg.nvls_hot_wb
                    and hot_wb_cfg.conserve_pool
                    and hot_wb_cfg.hot_max_swaps > 0
                    and session is not None
                    and getattr(session, "nvls_hot_wb_ready", False)
                    and fused_launch is not None
                    and fused_launch.single_node_dpm
                )

                def segment() -> None:
                    overlap_io = (
                        (
                            _OVERLAP_Q_ABSORB
                            or (full_ctx is not None and _OVERLAP_Q_ABSORB_ENV != "0")
                        )
                        and front is not None
                        and io is not None
                    )
                    if overlap_io:
                        assert front is not None and io is not None
                        main_stream = _current_stream(q.device.index)
                        side_stream, fork_ev, join_ev = _q_absorb_handles(
                            q.device.index
                        )
                        fork_ev.record(main_stream)
                        side_stream.wait_event(fork_ev)
                        front.launch()
                        fused_launch.launch()
                        kv_fn = (
                            full_ctx.take_deferred_kv_update(self.layer_name)
                            if full_ctx is not None
                            else None
                        )
                        with torch.cuda.stream(side_stream):
                            if kv_fn is not None:
                                kv_fn()
                            io.pre()
                            if mla_bs_chan is None:
                                self._padded_q(q)
                            join_ev.record(side_stream)
                        main_stream.wait_event(join_ev)
                    else:
                        if front is not None:
                            front.launch()
                            fused_launch.launch()
                        if full_ctx is not None:
                            kv_fn = full_ctx.take_deferred_kv_update(self.layer_name)
                            if kv_fn is not None:
                                kv_fn()
                        if io is not None:
                            io.pre()
                            if mla_bs_chan is None:
                                self._padded_q(q)
                    hot_wb_join_ev = None
                    hot_wb_cur_payload = None
                    if hot_wb_in_seg:
                        assert session is not None and fused_launch is not None
                        hot_ws = session.get_hot_wb_workspace(
                            max_pages=int(block_table.shape[1]),
                        )
                        cur_layer_idx = int(fused_launch.reservation.layer_index)
                        hot_wb_cur_payload = {
                            "ws": hot_ws,
                            "layer_index": cur_layer_idx,
                            "kv_cache": local_cache,
                            "block_table": block_table,
                            "session": session,
                            "num_requests": int(fused_launch.reservation.num_requests),
                            "hot_max_swaps": int(hot_wb_cfg.hot_max_swaps),
                            "wb_ctas_override": int(hot_wb_cfg.nvls_hot_wb_ctas),
                        }
                        if full_ctx is not None:
                            main_s = _current_stream(q.device.index)
                            ev_dpm, ev_wb = hot_ws.events_for_layer(cur_layer_idx)
                            ev_dpm.record(main_s)
                            prev_wb = full_ctx.take_pending_hot_wb()
                            if prev_wb is not None:
                                hot_ws.wb_stream.wait_event(ev_dpm)
                                with torch.cuda.stream(hot_ws.wb_stream):
                                    hot_ws.launch_swap_and_push(
                                        layer_index=prev_wb["layer_index"],
                                        kv_cache=prev_wb["kv_cache"],
                                        block_table=prev_wb["block_table"],
                                        session=prev_wb["session"],
                                        num_requests=prev_wb["num_requests"],
                                        hot_max_swaps=prev_wb["hot_max_swaps"],
                                        wb_ctas_override=prev_wb["wb_ctas_override"],
                                    )
                                    ev_wb.record(hot_ws.wb_stream)
                                hot_wb_join_ev = ev_wb
                            full_ctx.set_pending_hot_wb(hot_wb_cur_payload)
                    from vllm.v1.unified_kv.nvls_p2p_bcast import join_nvls_p2p_bcast

                    join_nvls_p2p_bcast(q.device.index)
                    if hot_wb_join_ev is not None:
                        # Zero-wave-quantization window: run 1-CTA wait_completion
                        # concurrently with wb_stream(L-1), then join wb_stream
                        # strictly BEFORE launching 78-SM FlashMLA_L!
                        session.wait_completion_in_stream()
                        _current_stream(q.device.index).wait_event(hot_wb_join_ev)
                    if mla_bs_chan is not None:
                        assert mla_bs_starts is not None
                        head_to_batch_a2a(mla_bs_chan, q, mla_bs_starts)
                    if mla_bs_t_r > 0:
                        if single_wait is not None:
                            self._attend_single(
                                q_padded,
                                local_cache,
                                att_local_indices,
                                att_local_lengths,
                                staging,
                                att_remote_indices,
                                att_remote_lengths,
                                single_wait,
                                merged,
                            )
                        else:
                            local = self._attend(
                                q_padded,
                                local_cache,
                                att_local_indices,
                                att_local_lengths,
                            )
                            if hot_wb_join_ev is None:
                                session.wait_completion_in_stream()
                            if remote_scratch is not None:
                                remote_attn_merge(
                                    q_padded,
                                    prepared.staging_cache,
                                    prepared.remote_indices,
                                    prepared.remote_lens,
                                    *local,
                                    merged,
                                    self.softmax_scale,
                                    num_heads,
                                )
                            else:
                                remote = self._attend(
                                    q_padded,
                                    prepared.staging_cache,
                                    att_remote_indices,
                                    att_remote_lengths,
                                )
                                fused_merge_and_sink(
                                    *local, *remote, None, out=merged
                                )
                    else:
                        if hot_wb_join_ev is None:
                            session.wait_completion_in_stream()
                    if (
                        hot_wb_in_seg
                        and full_ctx is None
                        and hot_wb_cur_payload is not None
                    ):
                        # Per-layer segment/eager fallback: FlashMLA_L has
                        # finished reading kv_cache[L] and staging[L], so run
                        # layer L's swap+push inline in the same stream/graph.
                        hot_wb_cur_payload["ws"].launch_swap_and_push(
                            layer_index=hot_wb_cur_payload["layer_index"],
                            kv_cache=hot_wb_cur_payload["kv_cache"],
                            block_table=hot_wb_cur_payload["block_table"],
                            session=hot_wb_cur_payload["session"],
                            num_requests=hot_wb_cur_payload["num_requests"],
                            hot_max_swaps=hot_wb_cur_payload["hot_max_swaps"],
                            wb_ctas_override=hot_wb_cur_payload["wb_ctas_override"],
                        )
                    if mla_bs_chan is not None:
                        assert mla_bs_starts is not None
                        batch_to_head_a2a(
                            mla_bs_chan, merged, num_heads, 512, mla_bs_starts
                        )
                    if fill is not None:
                        detect_kernel_module().tokbuf_fill(*fill[0], **fill[1])
                    if io is not None:
                        io.post(result)

                tensors = (
                    q_padded,
                    local_cache,
                    local_indices,
                    local_lens,
                    prepared.staging_cache,
                    prepared.remote_indices,
                    prepared.remote_lens,
                    merged,
                )
                scalars = (
                    protocol,
                    self.softmax_scale,
                    use_lengths,
                    fill is not None,
                    io is not None,
                    remote_scratch is not None,
                    single_wait,
                    mla_bs_chan is not None,
                    mla_bs_tok_start,
                    mla_bs_tok_end,
                    mla_bs_h_group,
                )
                if fill is not None:
                    scalars += self._fill_layout(*fill)
                if io is not None:
                    tensors += (q, *io.tensors)
                elif mla_bs_chan is not None:
                    tensors += (q, result)
                if remote_scratch is not None:
                    tensors += remote_scratch
                before_replay = None
                if front is not None:
                    tensors += front.tensors
                    fused_ids = tuple(map(id, fused_launch.tensors))
                    fused_memo = self._fused_layout
                    if fused_memo is None or fused_memo[0] != fused_ids:
                        fused_memo = (
                            fused_ids,
                            tensor_layout(fused_launch.tensors, ()),
                        )
                        self._fused_layout = fused_memo
                    scalars += front.scalars + fused_launch.scalars + fused_memo[1]
                    before_replay = fused_launch.before_replay
                if full_ctx is not None:
                    if (
                        front is None
                        or fused_launch is None
                        or not fused_launch.single_node_dpm
                        or single_wait is None
                    ):
                        full_ctx.mark_invalid(
                            f"layer {self.layer_name} not on DPM+SINGLE_PASS path"
                        )
                    segment()
                    if full_ctx.invalid_reason is None:
                        full_ctx.layers.append(
                            FullStepLayerRecord(
                                layer_name=self.layer_name,
                                layer_index=fused_launch.reservation.layer_index,
                                provider=provider,
                                session=session,
                                arena=provider.arena,
                                page_ids_capacity=int(fused_launch.update[3]),
                                max_miss_pages=int(fused_launch.update[2]),
                                staging_units=1,
                                partition_table=_build_partition_table(
                                    provider, q.device, page_block
                                ),
                            )
                        )
                else:
                    self._segment_graphs.run(segment, tensors, scalars, before_replay)
                if front is not None and fused_launch.check is not None:
                    fused_launch.check()
                prepared.ticket.mark_ordered_in_graph()
                post_done = io is not None
                if (
                    single_wait is not None
                    and _SINGLE_PASS_CHECK_EVERY
                    and mla_bs_chan is None
                ):
                    self._check_single_pass(
                        q_padded,
                        local_cache,
                        local_indices,
                        local_lengths,
                        prepared,
                        remote_lengths,
                        merged,
                        num_heads,
                    )
                if remote_scratch is not None and REMOTE_ATTN_TRITON_CHECK_EVERY:
                    self._check_remote_triton(
                        q_padded,
                        local_cache,
                        local_indices,
                        local_lengths,
                        prepared,
                        remote_lengths,
                        merged,
                        num_heads,
                    )

            if admission_submit is not None:
                # Its grouping reads this layer's detect, now on the stream.
                admission_plan = admission_submit()
            if token_buffer_args is not None and fill is None:
                # Stream-ordered after the remote pass (the staged bytes have
                # landed) and before the consumed edge that lets the staging
                # partition be reused.
                self._fill_token_buffer(
                    token_buffer_args,
                    topk_indices=topk_indices,
                    candidates=candidates,
                    miss=miss,
                    prepared=prepared,
                    block_table=block_table,
                    ukv=ukv,
                    local_cache=local_cache,
                    page_block=page_block,
                )

            if getattr(prepared, "consumed_event", None) is not None:
                if async_pipeline is not None:
                    async_pipeline.signal_consumed(prepared)
                elif not isinstance(
                    getattr(provider, "arena", None), WorkerStagingWorkspace
                ):
                    prepared.consumed_event.record(_current_stream(q.get_device()))
            provider.wait_host(prepared)
            if admission_plan is not None:
                # Parks the writeback until the next fetch reuses this staging
                # partition; that retirement releases it.
                admission_plan.arm()
                if getattr(prepared, "admission_plan_discard", None) is None:
                    provider.release_after_current_stream(prepared)
            elif async_pipeline is None:
                # Without admission the misses stay remote and are fetched
                # again on their next selection. Every staging reader is on
                # this stream, or (the side-stream fill) joined into it before
                # the next split layer publishes.
                from vllm.v1.unified_kv.full_step_graph import (
                    is_full_step_capturing,
                )

                if is_full_step_capturing() and isinstance(
                    getattr(provider, "arena", None), WorkerStagingWorkspace
                ):
                    provider.arena.release_event(
                        prepared.namespace_id, prepared.fetch_epoch
                    )
                    prepared.released = True
                else:
                    provider.release_after_current_stream(
                        prepared, stream_ordered_reuse=True
                    )
        except PeerFetchFault as fault:
            self._abandon(prepared, provider, async_pipeline, bg_copy_worker)
            if context is not None:
                context.additional_kwargs[UKV_PEER_FETCH_FAULT_CTX_KEY] = (
                    fault.fault_code,
                    fault.fault_detail,
                )
            return None
        except BaseException:
            self._abandon(prepared, provider, async_pipeline, bg_copy_worker)
            raise
        if result is None:
            result = merged.squeeze(1)[:, :num_heads]
        if io is not None and not post_done:
            io.post(result)
        return result

    @staticmethod
    def _abandon(prepared, provider, async_pipeline, bg_copy_worker) -> None:
        """Retire every reader of a failed layer's staging, then release it."""
        # A retained native writeback guard forbids recycling the arena, so
        # discarding it must precede the abort below.
        plan_discard = getattr(prepared, "admission_plan_discard", None)
        if plan_discard is not None:
            plan_discard()
        fused_launch = getattr(prepared, "fused_launch", None)
        if fused_launch is not None:
            # A front detect_mark that ran without its publish_and_map.
            fused_launch.reservation.discard()
        try:
            if async_pipeline is not None:
                async_pipeline.discard()
            token_buffer = get_token_buffer()
            if token_buffer is not None:
                # A fill still to run or join reads the staging partition.
                token_buffer.discard_deferred_fork_fill()
                token_buffer.drain_fill()
        finally:
            if bg_copy_worker is not None:
                # A partial accept may have queued jobs not yet on the GPU.
                bg_copy_worker.drain()
            torch.accelerator.synchronize()
            provider.abort(prepared)
