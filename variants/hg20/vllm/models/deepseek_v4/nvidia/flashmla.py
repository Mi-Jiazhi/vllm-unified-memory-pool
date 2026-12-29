# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
from collections import Counter, OrderedDict
from typing import TYPE_CHECKING, cast

import regex as re
import torch

from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    eager_break_during_capture,
)
from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.models.deepseek_v4.attention import DeepseekV4Attention
from vllm.models.deepseek_v4.common.eager_graph import _max_capture_tokens
from vllm.models.deepseek_v4.common.ops import (
    combine_topk_swa_indices,
    compute_global_topk_indices_and_lens,
    dequantize_and_gather_k_cache,
    dequantize_and_gather_k_cache_two_source,
    swa_scratch,
)
from vllm.models.deepseek_v4.nvidia.ops.o_proj import (
    compute_fp8_einsum_recipe,
    deep_gemm_fp8_o_proj,
)
from vllm.models.deepseek_v4.sparse_mla import (
    DeepseekV4FlashMLABackend,
    DeepseekV4FlashMLAMetadata,
)
from vllm.v1.attention.ops.flashmla import (
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
    get_mla_metadata,
)
from vllm.v1.unified_kv.config import get_unified_kv_config
from vllm.v1.unified_kv.detect_kernel import detect_kernel_module
from vllm.v1.unified_kv.miss_detection import (
    MissDetectionResult,
    detect_remote_pages,
)
from vllm.v1.unified_kv.miss_record import get_miss_recorder
from vllm.v1.unified_kv.peer_fetch import (
    UKV_FAULT_HOST_INELIGIBLE,
    UKV_FAULT_HOST_WRITEBACK_DRAIN_TIMEOUT,
    UKV_PEER_FETCH_FAULT_CTX_KEY,
    PeerFetchFault,
    PeerFetchUnavailable,
    backend_publish_enabled,
)
from vllm.v1.unified_kv.replacement import PendingRemapKey, publish_archive_swaps
from vllm.v1.unified_kv.split_attention import (
    assert_disjoint_cover,
    fused_merge_and_sink,
    mask_compact_and_resolve_global,
)
from vllm.v1.unified_kv.token_buffer import (
    get_token_buffer,
    register_token_buffer_layer,
)
from vllm.v1.unified_kv.worker_placement import (
    EARLY_INPUTS_READY,
    accept_worker_remaps,
    admit_worker_pages,
    get_conserve_admission_pipeline,
    get_prepared_writeback_layer,
)
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

# Diagnostic state for the one-line-per-layer block-table identity probe.
# Resolved once: the check sits on the per-layer admission submit path.
_BT_PROBE_ENABLED = bool(os.environ.get("UNIFIED_KV_ADMISSION_TRACE"))
_BT_PROBE_SEEN: set[tuple[str, int]] = set()
_BT_PROBE_PTRS: set[int] = set()

# Debug-only device asserts on the decode hot path; see split_attention.py.
_ASSERT_PAGE_RANGE = os.environ.get("UNIFIED_KV_ASSERT_PAGE_RANGE", "0") == "1"

# Debug-only steady-state miss trace. At configured decode steps of a full
# batch, each traced CSA layer records its per-request miss token ids (raw
# selector coordinates), miss logical page ids, and the GPU time of the local
# attention segment (CUDA events around the local-head run) into a JSONL file.
# Off unless UNIFIED_KV_MISS_TRACE_STEADY=1; the .tolist() dumps synchronize
# the stream, so it is only for offline diagnosis, never for benchmarking.
# (The plain UNIFIED_KV_MISS_TRACE=<path> variable below belongs to the
# complementary decode-selection trace; the two tools stay separable.)
_MISS_TRACE_ENABLED = os.environ.get("UNIFIED_KV_MISS_TRACE_STEADY", "0") == "1"
_MISS_TRACE_STEPS_RAW = os.environ.get("UNIFIED_KV_MISS_TRACE_STEPS", "5").strip()
_MISS_TRACE_STEPS = (
    None
    if _MISS_TRACE_STEPS_RAW == "*"
    else frozenset(
        int(part) for part in _MISS_TRACE_STEPS_RAW.split(",") if part.strip()
    )
)
_MISS_TRACE_LAYERS = frozenset(
    int(part)
    for part in os.environ.get("UNIFIED_KV_MISS_TRACE_LAYERS", "16").split(",")
    if part.strip()
)
# Minimum decode batch size to trace; skips the bs=1 peer-fetch warmup
# traffic so the step counter tracks the measured batch's decode steps.
_MISS_TRACE_MIN_BS = int(os.environ.get("UNIFIED_KV_MISS_TRACE_MIN_BS", "2"))
_MISS_TRACE_FILE = os.environ.get(
    "UNIFIED_KV_MISS_TRACE_FILE", "/tmp/ukv_miss_trace.jsonl"
)
_LAYER_ID_RE = re.compile(r"layers\.(\d+)\.")

# Startup-time graph-path switches, latched at import like the trace knobs
# above: these are launch-time env vars, and re-reading them on every decode
# step costs several microseconds of host time on the host-bound fused path.
_FUSED_SPLIT_GRAPH_ENABLED = os.environ.get("UNIFIED_KV_FUSED_SPLIT_GRAPH", "1") == "1"
_REMOTE_TAIL_GRAPH_MODE = os.environ.get("UNIFIED_KV_REMOTE_TAIL_GRAPH", "1")
# Run _remote_tail directly on staging_cache (single-cache MODEL1) instead of
# pairing a dummy zero-length SWA cache with extra_k_cache=staging_cache,
# avoiding the wasted 64-token padded SWA block per query token.
_REMOTE_TAIL_SINGLE_CACHE = (
    os.environ.get("UNIFIED_KV_REMOTE_TAIL_SINGLE_CACHE", "1") == "1"
)
# Capture detect + mark + publish + map into the fused split CUDA graph so each
# sparse MLA layer issues one graph launch instead of 4 eager launches + 1 graph.
_DSV4_GRAPH_FRONT = os.environ.get("UNIFIED_KV_DSV4_GRAPH_FRONT", "1") == "1"
_FRONT_FUSED_POOL: dict[int, object] = {}
_FRONT_FUSED_MAX_ENTRIES = 64
# A C4A decode step whose rows hold no non-resident page skips the split
# dataflow and runs the single-pass FlashMLA call.
_ZERO_REMOTE_FAST_PATH = os.environ.get("UNIFIED_KV_ZERO_REMOTE_FAST_PATH", "1") == "1"

# The fused segment's 13 inputs are all address-verified persistent buffers;
# the staged-flags list is constant, so build it once.
_FUSED_STAGED = (False,) * 13

# One-time-per-process observability for the fused split path. The single
# fused CUDA graph (local attention + in-graph completion wait + remote
# attention + control snapshot) is the default decode path; these latches
# make its activation (or silent degradation to the split two-graph path)
# visible in the engine log without per-step overhead.
_fused_split_path_state = {"active": False, "degraded": False}


def _log_fused_split_default_path(
    module: "DeepseekV4FlashMLAAttention",
    fused: bool,
    ticket,
    miss_trace,
    bucket: int,
) -> None:
    if fused:
        if not _fused_split_path_state["active"]:
            _fused_split_path_state["active"] = True
            logger.info(
                "Unified KV fused split single-graph path active "
                "(prefix=%s, bucket=%d): local attention, in-graph "
                "completion wait, and remote attention replay as one "
                "CUDA graph; the fault read is deferred past the remote "
                "pass.",
                module.prefix,
                bucket,
            )
        return
    if _fused_split_path_state["degraded"] or miss_trace is not None:
        return
    if _FUSED_SPLIT_GRAPH_ENABLED is False or (_REMOTE_TAIL_GRAPH_MODE != "1"):
        return  # explicitly disabled; not a degradation
    if not getattr(ticket, "supports_in_graph_wait", False):
        return  # old extension: expected capability fallback
    graph = getattr(module, "_fused_split_graph", None)
    if graph is None:
        reason = (
            "the fused segment was never captured (peer-fetch session "
            "absent during the startup capture phase)"
        )
    elif getattr(ticket, "session", None) is not getattr(
        module, "_fused_session", None
    ):
        reason = "the ticket's session differs from the captured session"
    else:
        return  # oversized bucket: by-design eager fallback
    _fused_split_path_state["degraded"] = True
    logger.warning(
        "Unified KV fused split single-graph path (default) unavailable: "
        "%s; falling back to split graphs for prefix=%s.",
        reason,
        module.prefix,
    )


def _miss_trace_layer_id(prefix: str) -> int | None:
    match = _LAYER_ID_RE.search(prefix)
    return int(match.group(1)) if match else None


def _append_miss_trace(record: dict) -> None:
    record["pid"] = os.getpid()
    try:
        with open(_MISS_TRACE_FILE, "a") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError:
        pass


# Debug-only decode miss trace: when UNIFIED_KV_MISS_TRACE names a JSONL path,
# every live CSA decode step appends the layer's selected top-k token indices
# plus the detect's remote mask to a binary sidecar. Inert (one import-time
# env read) when unset; see _trace_decode_miss.
_MISS_TRACE_PATH = os.environ.get("UNIFIED_KV_MISS_TRACE") or None
_MISS_TRACE_LAYER_STEPS: dict[str, int] = {}
_MISS_TRACE_FAILED = False
# Replay recorder (UNIFIED_KV_MISS_RECORD_DIR); see miss_record.py.
_MISS_RECORDER = get_miss_recorder()


def _trace_decode_miss(
    layer_prefix: str,
    topk_indices: torch.Tensor,
    split_miss: "MissDetectionResult",
    swa_metadata: "DeepseekSparseSWAMetadata",
    num_decodes: int,
    block_size: int,
) -> None:
    """Append one layer's decode top-k selection and remote mask to the trace.

    Debug-only (UNIFIED_KV_MISS_TRACE). The selector's token-granular indices
    and the residency test's per-entry remote flag are the only two artifacts
    from which "selected token index" and "miss token index" are recoverable
    (global resolution downstream destroys the distinction), so both are
    snapshotted here: int32 indices and a uint8 mask land in the ``.bin``
    sidecar, the JSONL record carries offsets and row identity.
    """
    global _MISS_TRACE_FAILED
    if _MISS_TRACE_FAILED:
        return
    try:
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        step = _MISS_TRACE_LAYER_STEPS.get(layer_prefix, 0)
        _MISS_TRACE_LAYER_STEPS[layer_prefix] = step + 1
        trace_file = os.path.abspath(_MISS_TRACE_PATH)
        raw_file = trace_file + ".bin"
        os.makedirs(os.path.dirname(trace_file), exist_ok=True)
        indices = topk_indices.detach().to("cpu").contiguous().to(torch.int32)
        remote = split_miss.is_remote.detach().to("cpu").contiguous().to(torch.uint8)
        token_to_req = swa_metadata.token_to_req_indices
        if token_to_req is not None:
            ttr = token_to_req.detach().to("cpu").to(torch.int32).reshape(-1).tolist()
        else:
            ttr = list(range(indices.shape[0]))
        req_ids = list(getattr(swa_metadata, "unified_kv_request_ids", None) or [])
        indices_bytes = indices.numpy().tobytes(order="C")
        mask_bytes = remote.numpy().tobytes(order="C")
        with open(raw_file, "ab") as output:
            indices_offset = output.tell()
            output.write(indices_bytes)
            mask_offset = output.tell()
            output.write(mask_bytes)
        record = {
            "kind": "decode_miss",
            "layer_name": layer_prefix,
            "token_step": step,
            "num_decodes": int(num_decodes),
            "num_actual_tokens": len(ttr),
            "token_to_req": ttr,
            "request_ids": [str(r) for r in req_ids],
            "storage_block_size": int(block_size),
            "shape": list(indices.shape),
            "indices_offset_bytes": indices_offset,
            "mask_offset_bytes": mask_offset,
            "indices_nbytes": len(indices_bytes),
        }
        with open(trace_file, "a", encoding="utf-8") as output:
            output.write(json.dumps(record, separators=(",", ":")) + "\n")
    except Exception:  # noqa: BLE001 - a debug trace must never kill decode
        _MISS_TRACE_FAILED = True
        logger.exception(
            "UKV miss trace write failed for %s; trace disabled", layer_prefix
        )


if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata


def _decode_rows_resident(
    attn_metadata: DeepseekV4FlashMLAMetadata, num_decodes: int
) -> bool:
    """Whether the host block table proves every decode page resident.

    Local block ids are non-negative and the remote sentinel is negative.
    Cells past a row's length may hold stale ids, which can only turn the
    answer into a conservative ``False``. The caller must have applied the
    layer's pending block-table patches first.
    """
    host = getattr(attn_metadata, "unified_kv_block_table_cpu", None)
    row_lens = getattr(attn_metadata, "unified_kv_block_table_row_lens", None)
    if (
        not isinstance(host, torch.Tensor)
        or not isinstance(row_lens, torch.Tensor)
        or host.device.type != "cpu"
        or num_decodes <= 0
    ):
        return False
    width = int(row_lens.numpy()[:num_decodes].max())
    if width <= 0:
        return True
    arr = host.numpy()
    # Fast path for partial residency: remote sentinels (-1) typically appear
    # within the first few columns of row 0, avoiding a full O(num_decodes*width)
    # scan on every sparse layer.
    probe = 16 if width > 16 else width
    if int(arr[0, :probe].min()) < 0:
        return False
    return all(int(arr[r, :width].min()) >= 0 for r in range(num_decodes))


def _detect_split_and_resolve_local(
    topk_indices: torch.Tensor,
    swa_metadata: "DeepseekSparseSWAMetadata",
    attn_metadata: DeepseekV4FlashMLAMetadata,
    num_decodes: int,
    block_size: int,
    is_valid: torch.Tensor,
    detect_graph=None,
    detect_workspace: dict | None = None,
    token_buffer_layer: int = -1,
):
    """Detect remote pages and resolve the local set to global slots.

    One fused triton launch covers miss detection, remote masking + stable
    compaction, and the block-table global-slot resolution — the detect
    gather and the slot resolution read the same block-table row at the same
    pages, so the fusion drops a launch, a gather, and the Python-side row
    collect. Falls back to the staged chain permanently on any failure.

    With a token buffer and a ``token_buffer_layer`` ordinal, a selected
    token on a non-resident page that the buffer holds resolves to its buffer
    slot and counts as local; only the CUDA extension implements this.

    Returns ``(miss, global_local, local_lens)``.
    """
    num_decode_tokens = topk_indices.shape[0]
    token_to_req = swa_metadata.token_to_req_indices
    num_actual = token_to_req.shape[0]

    detect_ext = detect_kernel_module()
    token_buffer = get_token_buffer() if token_buffer_layer >= 0 else None
    if token_buffer is not None and not token_buffer.active(num_decodes):
        token_buffer = None
    if token_buffer is not None and (
        detect_ext is None or detect_workspace is None or not topk_indices.is_cuda
    ):
        raise RuntimeError(
            "The Unified KV token buffer requires the CUDA detect extension path."
        )
    if detect_ext is not None and detect_workspace is not None and topk_indices.is_cuda:
        # Single fused CUDA kernel: padding rows are masked by is_valid
        # in-kernel and token_to_req stays actual-sized, so the padded-replay
        # preprocessing below is unnecessary on this path — no cat, no clone,
        # and every call is one launch regardless of bucket or padding.
        width = topk_indices.shape[1]
        ws_key = (num_decode_tokens, width, topk_indices.device.index)
        bufs = detect_workspace.get(ws_key)
        if bufs is None:
            i32 = dict(dtype=torch.int32, device=topk_indices.device)
            bufs = (
                torch.empty((num_decode_tokens, width), **i32),  # page_ids
                torch.empty((num_decode_tokens, width), **i32),  # local_pages
                torch.empty((num_decode_tokens, width), **i32),  # remote_pages
                torch.empty(
                    (num_decode_tokens, width),
                    dtype=torch.uint8,
                    device=topk_indices.device,
                ),  # is_remote
                torch.empty((num_decode_tokens, width), **i32),  # global_local
                torch.empty(num_decode_tokens, **i32),  # local_lens
            )
            detect_workspace[ws_key] = bufs
        page_ids, local_pages, remote_pages, is_remote_u8, glo, lens = bufs
        detect_args = (
            topk_indices,
            attn_metadata.block_table[:num_decodes],
            token_to_req,
            is_valid,
            page_ids,
            local_pages,
            remote_pages,
            is_remote_u8,
            glo,
            lens,
            block_size,
        )
        if token_buffer is not None:
            tables = token_buffer.tables()
            directory_args = (
                tables.tags,
                tables.last,
                tables.score,
                tables.blocks,
                tables.row_ids,
                swa_metadata.seq_lens,
                tables.stats,
                token_buffer_layer,
                tables.policy,
                tables.log2_decay,
                token_buffer.candidates(token_buffer_layer, num_decode_tokens, width)
                if token_buffer.saves_candidates
                else None,
            )
            deferred = token_buffer.take_deferred_fill()
            if deferred is None:
                detect_ext.detect_compact_global_tokbuf(*detect_args, *directory_args)
            else:
                # The previous CSA layer's fill shares this launch.
                detect_ext.detect_fill_tokbuf(
                    *detect_args, *directory_args, *deferred.merged_args
                )
                deferred.record_consumed()
        else:
            detect_ext.detect_compact_global(*detect_args)
        miss = MissDetectionResult(
            local_pages=local_pages,
            remote_pages=remote_pages,
            page_ids=page_ids,
            is_remote=is_remote_u8.view(torch.bool),
        )
        assert_disjoint_cover(miss.page_ids, miss.local_pages, miss.remote_pages)
        return miss, glo, lens

    padded_replay = num_actual < num_decode_tokens
    if padded_replay:
        # Padded CUDA-graph replay: the runner pads num_decode_tokens to
        # the captured batch size while token_to_req_indices only holds
        # actual tokens. Pad with req 0 (the req_id_per_token zero-fill
        # convention); the padded tokens have is_valid == False and are
        # skipped by every downstream consumer.
        token_to_req = torch.cat(
            [
                token_to_req,
                token_to_req.new_zeros(num_decode_tokens - num_actual),
            ]
        )
        # Stale indexer rows must stay out of detect: force the padding
        # sentinel so page ids are in range and select nothing remote.
        topk_indices = topk_indices.clone()
        topk_indices[num_actual:] = -1
    token_to_req = token_to_req[:num_decode_tokens]
    # Decode tokens' req indices are in [0, num_decodes); prefill tokens
    # occupy rows num_decodes: and are never present here.
    block_table = attn_metadata.block_table[:num_decodes]

    def _chained():
        miss = detect_remote_pages(
            topk_indices,
            block_table[token_to_req],
            storage_block_size=block_size,
        )
        global_local, local_lens = mask_compact_and_resolve_global(
            topk_indices,
            miss.is_remote,
            token_to_req,
            block_table,
            block_size,
            is_valid,
        )
        return (
            miss.page_ids,
            miss.local_pages,
            miss.remote_pages,
            miss.is_remote,
            global_local,
            local_lens,
        )

    if detect_graph is not None:
        # Graphed path: the fused kernel is captured per bucket; its outputs
        # are graph-pool tensors, consumed within the step (submit, and the
        # admission worker's D2H, both drained before the next replay of
        # this layer). All inputs are address-stable runner/builder buffers
        # — a padded replay produces a fresh token_to_req and simply falls
        # back to eager via the address check.
        from vllm.v1.unified_kv.split_triton_kernels import (
            detect_compact_global_triton,
        )

        (
            page_ids,
            local_pages,
            remote_pages,
            is_remote_mask,
            global_local,
            local_lens,
        ) = detect_graph.run(
            num_decode_tokens,
            [topk_indices, block_table, token_to_req, is_valid],
            lambda t, bt, t2r, iv: detect_compact_global_triton(
                t, bt, t2r, iv, block_size
            ),
            staged=[False, False, False, False],
        )
    else:
        from vllm.v1.unified_kv.split_triton_kernels import (
            run_detect_compact_global,
        )

        (
            page_ids,
            local_pages,
            remote_pages,
            is_remote_mask,
            global_local,
            local_lens,
        ) = run_detect_compact_global(
            topk_indices,
            block_table,
            token_to_req,
            is_valid,
            block_size,
            _chained,
        )
    # A selected page beyond the table is an upstream bug, not a miss.
    # torch._assert_async costs ~100us of host dispatch per call, so the
    # fail-closed range check is a debug guard like assert_disjoint_cover
    # (the kernel clamps the gather, so an upstream bug cannot become an
    # illegal access either way).
    if _ASSERT_PAGE_RANGE:
        torch._assert_async(
            (page_ids < block_table.shape[1]).all(),
            "Unified KV miss detection selected a logical page outside the "
            "block-table width.",
        )
    miss = MissDetectionResult(
        local_pages=local_pages,
        remote_pages=remote_pages,
        page_ids=page_ids,
        is_remote=is_remote_mask,
    )
    if padded_replay:
        # Keep padded rows out of the remote CSR so the attention-side
        # compaction stays aligned with the provider's arena layout,
        # which skips is_valid == False tokens.
        miss.is_remote[num_actual:] = False
    assert_disjoint_cover(miss.page_ids, miss.local_pages, miss.remote_pages)
    return miss, global_local, local_lens


# Shared local-pass output buffers, keyed by (device, heads). Layers run
# strictly sequentially within a step, so one buffer per shape serves all
# CSA layers: the local pass writes it via out= and the remote-tail segment
# reads it as a verified stable input (no staging copy).
_LOCAL_OUT_BUFS: dict = {}


def _local_out_buf(device, heads: int, dtype, min_tokens: int = 0) -> torch.Tensor:
    """Persistent local-head output workspace, sized for the caller's batch.

    The capture bound is not an upper bound on the decode batch: batches above
    it stay eager (see ``EagerSegmentGraph.run``) but still need a full-size
    output tensor. Sizing this buffer by the capture bound alone made every
    caller's ``[:n]`` slice silently return fewer than ``n`` rows once the
    decode batch passed it, which FlashMLA reports as "out must have shape
    (b, s_q, h_q, d_v)" rather than as an index error -- decode died at 65
    concurrent requests with the default bound of 64.

    Entries are bucketed by row count instead of grown in place: a captured
    segment bakes in its buffer's address, so the capture-sized entry must
    never be reallocated. Oversized eager batches get their own power-of-two
    entries, which caps the number of distinct allocations at log2(max batch).
    """
    capture_rows = _max_capture_tokens()
    needed = max(capture_rows, int(min_tokens))
    rows = capture_rows if needed <= capture_rows else 1 << (needed - 1).bit_length()
    key = (device, heads, dtype, rows)
    buf = _LOCAL_OUT_BUFS.get(key)
    if buf is None:
        buf = torch.empty((rows, 1, heads, 512), dtype=dtype, device=device)
        _LOCAL_OUT_BUFS[key] = buf
    return buf


def _pad_request_sequences(swa_metadata, num_decodes, compress_ratio=1):
    """Pad per-request python sequences to the (padded) decode count.

    Under padded CUDA-graph replay ``num_decodes`` is the captured batch size
    while the metadata's per-request tuples only cover actual requests. Padded
    tokens are ``is_valid == False`` and contribute no pages, so the None/0
    entries are never dereferenced beyond the existing None-request skip.
    """
    request_ids = tuple(swa_metadata.unified_kv_request_ids or ())
    request_generations = getattr(swa_metadata, "unified_kv_request_generations", None)
    prompt_lens = getattr(swa_metadata, "unified_kv_prompt_lens", None)
    seq_lens_cpu = getattr(swa_metadata, "unified_kv_seq_lens_cpu", None)
    cache = None
    if is_forward_context_available():
        context = get_forward_context()
        step_token = getattr(context, "_unified_kv_step_token", None)
        if step_token is None:
            step_token = object()
            context._unified_kv_step_token = step_token
        state = context.additional_kwargs.get("unified_kv_decode_request_sequences")
        if state is None or state[0] is not step_token:
            state = (step_token, {})
            context.additional_kwargs["unified_kv_decode_request_sequences"] = state
        cache = state[1]
        key = (
            num_decodes,
            compress_ratio,
            request_ids,
            tuple(request_generations) if request_generations is not None else None,
            tuple(prompt_lens) if prompt_lens is not None else None,
            tuple(seq_lens_cpu) if seq_lens_cpu is not None else None,
        )
        cached = cache.get(key)
        if cached is not None:
            return cached
    if len(request_ids) < num_decodes:
        pad = num_decodes - len(request_ids)
        request_ids = request_ids + (None,) * pad
        if request_generations is not None:
            request_generations = tuple(request_generations) + (0,) * pad
        if prompt_lens is not None:
            prompt_lens = tuple(prompt_lens) + (0,) * pad
        if seq_lens_cpu is not None:
            seq_lens_cpu = tuple(seq_lens_cpu) + (0,) * pad
    if prompt_lens is not None and compress_ratio != 1:
        prompt_lens = tuple(
            (int(length) + compress_ratio - 1) // compress_ratio
            for length in prompt_lens
        )
    result = request_ids, request_generations, prompt_lens, seq_lens_cpu
    if cache is not None:
        cache[key] = result
    return result


_staging_rows_memo: tuple | None = None


def _padded_token_to_req(token_to_req: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """``token_to_req`` padded to a padded CUDA-graph replay's token count.

    Pads with req 0 (the req_id_per_token zero-fill convention); padded tokens
    are is_valid == False and are skipped by detect, the fetch, and admission.
    Every SWA group of a step holds the same token->request map in its own
    buffer, so the forward context keeps one padded copy for all CSA layers.
    """
    extra = get_forward_context().additional_kwargs
    key = (token_to_req.shape[0], num_tokens, token_to_req.device)
    cached = extra.get("unified_kv_padded_token_to_req")
    if cached is not None and cached[0] == key:
        return cached[1]
    padded = torch.cat(
        [token_to_req, token_to_req.new_zeros(num_tokens - token_to_req.shape[0])]
    )
    extra["unified_kv_padded_token_to_req"] = (key, padded)
    return padded


def _step_staging_rows_bound(
    seq_lens_cpu, rows_per_request, topk, page_block, compress_ratio, full_pages
) -> int:
    """step_staging_rows_bound over the compressed lengths, once per step:
    every CSA layer of a step passes the same per-step tuple."""
    global _staging_rows_memo
    key = (rows_per_request, topk, page_block, compress_ratio, full_pages)
    memo = _staging_rows_memo
    if memo is not None and memo[0] is seq_lens_cpu and memo[1] == key:
        return memo[2]
    from vllm.v1.unified_kv.staging_provider import step_staging_rows_bound

    bound = step_staging_rows_bound(
        [-(-int(n) // compress_ratio) for n in seq_lens_cpu],
        rows_per_request,
        topk,
        page_block,
        # Every page whole (-1) widens all of them.
        full_pages if full_pages >= 0 else rows_per_request * topk,
    )
    _staging_rows_memo = (seq_lens_cpu, key, bound)
    return bound


_miss_pages_memo: tuple | None = None


def _step_miss_page_bound(
    seq_lens_cpu, rows_per_request, topk, page_block, compress_ratio
) -> int:
    """step_miss_page_bound over the compressed lengths, once per step: the
    page-addressed counterpart of _step_staging_rows_bound. CUDA graph
    padding requests have length 0, so the arena only has to cover the real
    ones."""
    global _miss_pages_memo
    key = (rows_per_request, topk, page_block, compress_ratio)
    memo = _miss_pages_memo
    if memo is not None and memo[0] is seq_lens_cpu and memo[1] == key:
        return memo[2]
    from vllm.v1.unified_kv.staging_provider import step_miss_page_bound

    bound = step_miss_page_bound(
        [-(-int(n) // compress_ratio) for n in seq_lens_cpu],
        rows_per_request,
        topk,
        page_block,
    )
    _miss_pages_memo = (seq_lens_cpu, key, bound)
    return bound


class DeepseekV4FlashMLAAttention(DeepseekV4Attention):
    """FlashMLA sparse MLA attention layer for DeepSeek V4 (CUDA)."""

    backend_cls = DeepseekV4FlashMLABackend

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._einsum_recipe, self._tma_aligned_scales = compute_fp8_einsum_recipe()
        # Resolved lazily from the staging registry on first use. None keeps the
        # split-attention remote pass failing closed until the worker registers
        # a provider.
        self._remote_staging_provider = None
        self._staging_provider_resolved = False
        # Only CSA (compress_ratio == 4) layers when Unified KV split attention
        # is enabled run the detect/fetch/admission path and must break out of
        # the decode cudagraph; HCA (128), ratio-0, and non-UKV layers record
        # into the full decode graph.
        self._ukv_split_layer = (
            self.compress_ratio == 4 and get_unified_kv_config().split_attention_enabled
        )
        # Directory ordinal of this layer in the token buffer.
        self._token_buffer_layer = (
            register_token_buffer_layer(self.prefix) if self._ukv_split_layer else -1
        )
        # Remote-tail segment graph (remote flash_mla + merge + output
        # write) and its persistent dummy inputs; created lazily.
        self._remote_tail_graph = None
        self._remote_tail_scratch = None
        # Per-bucket slices of the persistent scratch (address-stable views;
        # building them per call costs ~4us of host time on the fused path).
        self._scratch_slices: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._local_head_graph = None
        self._detect_graph = None
        # Fused one-graph split segment (local head + completion spin +
        # remote tail + control snapshot). The spin/snapshot launches bake
        # one session's raw protocol pointers at capture, so the segment is
        # bound to that session and only replays for its fetches.
        self._fused_split_graph = None
        self._fused_split_fn = None
        self._fused_session = None
        self._front_fused_graphs: OrderedDict[tuple, torch.cuda.CUDAGraph] = (
            OrderedDict()
        )
        self._front_fused_seen: OrderedDict[tuple, int] = OrderedDict()
        # Per-(tokens, width) output workspaces for the fused detect kernel;
        # per-module so one layer's buffers are never shared with another.
        self._detect_ws: dict = {}
        # Debug miss-trace step counter (full-batch decode steps only).
        self._miss_trace_step = 0
        self._miss_trace_armed = False

    def _resolve_staging_provider(self) -> None:
        """Look up the provider from the build-time registry once.

        Absence is not an error here: the split-attention remote pass asserts on
        the resolved provider, so a missing registration fails closed at the
        point of use rather than during model construction.
        """
        if self._staging_provider_resolved:
            return
        if get_unified_kv_config().split_attention_enabled:
            from vllm.v1.unified_kv.staging_registry import (
                get_staging_provider,
                has_staging_provider,
            )

            layer_name = self.prefix
            if has_staging_provider(layer_name):
                self._remote_staging_provider = get_staging_provider(layer_name)
        # Only latch a successful resolution: startup passes can run before
        # the registry is populated (profile_cudagraph_memory precedes
        # registration), and a latched miss would disable the provider for
        # the process's lifetime.
        if self._remote_staging_provider is not None:
            self._staging_provider_resolved = True

    def _o_proj(self, o: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return deep_gemm_fp8_o_proj(
            o,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.wo_a,
            self.wo_b,
            n_groups=self.n_local_groups,
            heads_per_group=self.n_local_heads // self.n_local_groups,
            nope_dim=self.nope_head_dim,
            rope_dim=self.rope_head_dim,
            o_lora_rank=self.o_lora_rank,
            einsum_recipe=self._einsum_recipe,
            tma_aligned_scales=self._tma_aligned_scales,
        )

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        # FP8 decode kernel only supports h_q = 64 or 128.
        if num_heads > 128:
            raise ValueError(
                f"DeepseekV4 FlashMLA does not support {num_heads} heads "
                "(FP8 decode kernel requires h_q in {64, 128})."
            )
        return 64 if num_heads <= 64 else 128

    @eager_break_during_capture(always=True, attr="_ukv_split_layer")
    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        assert output.shape == q.shape, (
            f"output buffer shape {output.shape} must match q shape {q.shape}"
        )
        assert output.dtype == q.dtype, (
            f"output buffer dtype {output.dtype} must match q dtype {q.dtype}"
        )

        # Get SWA and indexer metadata from forward context
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata

        # A capture-time execution of this eager segment (FULL decode capture
        # runs with dict metadata but no live producer to fetch from) takes
        # the same hollow path as a dummy run; the recorded callable replays
        # the real work at runtime.
        capturing = (
            BreakableCUDAGraphCapture.current() is not None and self._ukv_split_layer
        )
        if attn_metadata is None or capturing:
            # Warmup dummy run: no real metadata. Reserve the same bf16
            # gather workspace _forward_prefill would; the dequantize / topk
            # / sparse_fwd kernels are skipped this step.
            swa_only = self.compress_ratio <= 1
            N = (
                0
                if swa_only
                else (self.max_model_len + self.compress_ratio - 1)
                // self.compress_ratio
            )
            M = N + self.window_size + self.max_num_batched_tokens
            current_workspace_manager().get_simultaneous(
                ((self.PREFILL_CHUNK_SIZE, M, q.shape[-1]), torch.bfloat16),
            )
            output.zero_()
            if capturing:
                self._maybe_capture_remote_tail(q, output)
                self._maybe_capture_fused_split(q, output)
            return

        assert isinstance(attn_metadata, dict)
        flashmla_metadata = cast(
            DeepseekV4FlashMLAMetadata | None, attn_metadata.get(self.prefix)
        )
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        swa_only = self.compress_ratio <= 1
        # SWA-only layers (compress_ratio <= 1) don't have their own KV cache
        # allocation, so self.kv_cache may be empty after profiling cleanup.
        self_kv_cache = self.kv_cache if not swa_only else None
        swa_kv_cache = self.swa_cache_layer.kv_cache

        # Split prefill and decode
        num_decodes = swa_metadata.num_decodes
        num_prefills = swa_metadata.num_prefills
        num_decode_tokens = swa_metadata.num_decode_tokens

        if num_prefills > 0:
            self._forward_prefill(
                q=q[num_decode_tokens:],
                positions=positions[num_decode_tokens:],
                compressed_k_cache=self_kv_cache,
                swa_k_cache=swa_kv_cache,
                output=output[num_decode_tokens:],
                attn_metadata=flashmla_metadata,
                swa_metadata=swa_metadata,
            )
        if num_decodes > 0:
            self._forward_decode(
                q=q[:num_decode_tokens],
                kv_cache=self_kv_cache,
                swa_metadata=swa_metadata,
                attn_metadata=flashmla_metadata,
                swa_only=swa_only,
                output=output[:num_decode_tokens],
            )

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,  # Only used when compress_ratio > 1
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
        output: torch.Tensor,
    ) -> None:
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        topk_indices = None
        topk_lens = None
        split_miss = None
        global_local = None
        local_lens = None
        if not swa_only:
            assert attn_metadata is not None
            assert swa_metadata.is_valid_token is not None
            block_size = attn_metadata.block_size // self.compress_ratio
            is_valid = swa_metadata.is_valid_token[:num_decode_tokens]
            if self.compress_ratio == 4:
                # C4A: local indices differ per layer (filled by Indexer).
                assert self.topk_indices_buffer is not None
                is_profile = (
                    get_forward_context().is_profile
                    if is_forward_context_available()
                    else False
                )
                # Startup passes (memory profile, capture-memory estimation,
                # graph capture) run the model before the fetch path is armed
                # and with dummy residency; the remote split must stay off
                # there or it would demand a staging provider that does not
                # exist yet.
                in_startup_pass = is_profile
                if not in_startup_pass:
                    # A live decode step has real attention metadata and must
                    # take the split path whenever partial residency is
                    # enabled. The global cudagraph monitor flag is not a
                    # reliable startup discriminator: it can remain enabled
                    # while the first request is already being executed,
                    # which would send remote block-table sentinels through
                    # the ordinary FlashMLA path and cause an illegal access.
                    in_startup_pass = BreakableCUDAGraphCapture.current() is not None
                if self._split_attention_enabled() and not in_startup_pass:
                    self._resolve_staging_provider()
                    token_buffer = get_token_buffer()
                    if token_buffer is not None:
                        # The previous CSA layer's side-stream fill still reads
                        # its staging partition; this layer's fetch may be the
                        # next to claim one.
                        token_buffer.join_fill()
                    # Barrier for the background block-table patch worker:
                    # patches deferred by earlier layers' admissions must be
                    # applied — Python mirror, numpy row, and the GPU write
                    # enqueued on this stream — before this layer's miss
                    # detect reads the block table.
                    from vllm.v1.unified_kv.patch_worker import flush_patches

                    flush_patches()
                    if (
                        is_forward_context_available()
                        and get_forward_context().additional_kwargs.get(
                            UKV_PEER_FETCH_FAULT_CTX_KEY
                        )
                    ):
                        # A prior layer already deferred a fault this step.
                        # Skip this layer's drain too: the bounded wait would
                        # re-spend the full timeout per remaining layer while
                        # the step is already doomed, turning one producer
                        # stall into a multi-minute silent hang.
                        if token_buffer is not None:
                            token_buffer.drain_fill()
                        return
                    # Retire pending writebacks BEFORE the miss detect runs:
                    # detect marks pages by current D residency, so a page
                    # whose swap is still in flight reads as remote; a fetch
                    # issued from that stale view names a row the producer
                    # already released to us (UKV_FAULT_ROW_OWNED_BY_DECODE).
                    # Committing first makes the detect input truthful.
                    pending_coordinator = getattr(
                        self._remote_staging_provider,
                        "pending_remap_coordinator",
                        lambda: None,
                    )()
                    if pending_coordinator is not None:
                        try:
                            # Per-layer barrier: this layer's previous-step
                            # writeback must have landed on the producer
                            # (and its background backup/overwrite/publish
                            # thunks finished) before this step's detect
                            # reads the block table. Other layers' pending
                            # writebacks do not block — page namespaces are
                            # per-layer.
                            self._remote_staging_provider.drain_pending_remaps(
                                wait=True, layer_name=self.prefix
                            )
                        except Exception as error:
                            # A writeback fault or an expired bounded wait
                            # leaves victims overwritten but uncommitted;
                            # decode must not continue with those stale
                            # mappings. Defer the abort exactly like a fetch
                            # fault: record it, skip this layer, and let
                            # gpu_model_runner raise on every rank together
                            # after the forward pass.
                            logger.exception(
                                "UKV writeback drain failed on %s",
                                self.prefix,
                            )
                            fault_code = getattr(
                                error,
                                "fault_code",
                                UKV_FAULT_HOST_WRITEBACK_DRAIN_TIMEOUT,
                            )
                            fault_detail = getattr(error, "fault_detail", 0)
                            get_forward_context().additional_kwargs[
                                UKV_PEER_FETCH_FAULT_CTX_KEY
                            ] = (
                                fault_code,
                                fault_detail,
                            )
                            return
                    if _ZERO_REMOTE_FAST_PATH and _decode_rows_resident(
                        attn_metadata, num_decodes
                    ):
                        # Detect, publish, admission and the remote pass
                        # would all be empty; the single-pass call below
                        # reads the same, now fully local, block table.
                        if token_buffer is not None:
                            token_buffer.drain_fill()
                    elif self._try_forward_decode_graph_front(
                        q=q,
                        kv_cache=kv_cache,
                        swa_metadata=swa_metadata,
                        attn_metadata=attn_metadata,
                        num_decodes=num_decodes,
                        num_decode_tokens=num_decode_tokens,
                        block_size=block_size,
                        is_valid=is_valid,
                        output=output,
                    ):
                        return
                    else:
                        if os.environ.get("UNIFIED_KV_DETECT_TRACE"):
                            # Layer 2 faults dominate, so trace it every step;
                            # other layers only on their first few detects.
                            count = getattr(self, "_detect_trace_count", 0)
                            if self.prefix == "model.layers.2.attn" or count < 4:
                                self._detect_trace_count = count + 1
                                bt_rows = attn_metadata.block_table[:num_decodes].cpu()
                                req_ids = getattr(
                                    swa_metadata, "unified_kv_request_ids", None
                                )
                                dump = []
                                for pos in range(bt_rows.shape[0]):
                                    nn = (
                                        (bt_rows[pos] >= 0).nonzero().flatten().tolist()
                                    )
                                    rid = (
                                        req_ids[pos]
                                        if req_ids is not None and pos < len(req_ids)
                                        else None
                                    )
                                    dump.append(
                                        (
                                            pos,
                                            rid[-8:] if rid else None,
                                            nn[:48],
                                            len(nn),
                                        )
                                    )
                                logger.warning(
                                    "UKV detect trace %s: resident=%s",
                                    self.prefix,
                                    dump,
                                )
                        (
                            split_miss,
                            global_local,
                            local_lens,
                        ) = _detect_split_and_resolve_local(
                            self.topk_indices_buffer[:num_decode_tokens],
                            swa_metadata,
                            attn_metadata,
                            num_decodes,
                            block_size,
                            is_valid,
                            detect_graph=self._detect_graph_for(),
                            detect_workspace=self._detect_ws,
                            token_buffer_layer=getattr(self, "_token_buffer_layer", -1),
                        )
                        # The admission worker's grouping D2H reads only what
                        # detect just produced, so arm its ordering edge here
                        # rather than letting submit() record one behind the
                        # peer-fetch publish kernels (~46us of unrelated GPU work
                        # per layer). A marked layer that never reaches submit()
                        # costs nothing: the event ring reuses the slot.
                        self._mark_admission_inputs_ready(attn_metadata)
                        if _MISS_RECORDER is not None:
                            _MISS_RECORDER.observe(
                                self,
                                self.topk_indices_buffer[:num_decode_tokens],
                                split_miss.is_remote,
                                swa_metadata,
                                block_size,
                            )
                        if _MISS_TRACE_PATH is not None:
                            _trace_decode_miss(
                                self.prefix,
                                self.topk_indices_buffer[:num_decode_tokens],
                                split_miss,
                                swa_metadata,
                                num_decodes,
                                block_size,
                            )
                        # Partial residency always uses the fixed split dataflow.
                        # Avoid reading a device-side remote count into Python:
                        # zero-remote events naturally produce zero remote lengths.
                        topk_indices = None
                        topk_lens = None
                if split_miss is None:
                    global_indices, topk_lens = compute_global_topk_indices_and_lens(
                        self.topk_indices_buffer[:num_decode_tokens],
                        swa_metadata.token_to_req_indices,
                        attn_metadata.block_table[:num_decodes],
                        block_size,
                        is_valid,
                    )
                    topk_indices = global_indices.view(num_decode_tokens, 1, -1)
            else:
                # C128A: pre-computed during metadata build.
                topk_indices = attn_metadata.c128a_global_decode_topk_indices
                topk_lens = attn_metadata.c128a_decode_topk_lens

        swa_indices = swa_metadata.decode_swa_indices
        swa_lens = swa_metadata.decode_swa_lens

        # We treat queries in the same seq as different queries
        # and later we only attend by generated indices.
        # q arrives pre-padded to self.padded_heads by the outer wrapper.
        q = q.unsqueeze(1)

        # Prepare SWA cache (num_blocks, swa_block_size, 1, head_bytes)
        # Use unsqueeze to preserve strides (handles padded blocks correctly)
        swa_cache = self.swa_cache_layer.kv_cache.unsqueeze(-2)
        # Keep the original persistent 3-D cache for same-step admission copies.
        # Attention receives only an unsqueezed view of that cache.
        persistent_kv_cache = kv_cache
        if kv_cache is not None:
            kv_cache = kv_cache.unsqueeze(-2)
        if (
            persistent_kv_cache is not None
            and self._remote_staging_provider is not None
        ):
            finalize = getattr(
                self._remote_staging_provider,
                "finalize_replacement_transactions",
                None,
            )
            if finalize is not None:
                finalize(persistent_kv_cache)

        # One FlashMLASchedMeta per layer type, shared across all same-type
        # layers within this decode step. The first forward call per type
        # triggers the in-kernel planner (allocating tile_scheduler_metadata
        # and num_splits via PyTorch's graph-aware allocator so CUDA graph
        # capture reuses the same addresses on replay); subsequent same-type
        # layers see have_initialized=True and skip the planner.
        if self.compress_ratio <= 1:
            tile_metadata = swa_metadata.tile_sched_swaonly
        elif self.compress_ratio == 4:
            tile_metadata = swa_metadata.tile_sched_c4a
        elif self.compress_ratio == 128:
            tile_metadata = swa_metadata.tile_sched_c128a
        else:
            raise ValueError(
                f"Unsupported compress_ratio={self.compress_ratio}; "
                "expected 1, 4, or 128."
            )
        assert tile_metadata is not None, (
            "swa_metadata missing tile_sched entry for "
            f"compress_ratio={self.compress_ratio}; "
            "DeepseekSparseSWAMetadataBuilder.build_tile_scheduler did not "
            "allocate one for this layer type."
        )

        if split_miss is not None:
            # Unified KV split attention: remote pages are not resident, so the
            # single flash_mla_with_kvcache call cannot consume the full top-k
            # (its global resolution would read the remote sentinel). Run the
            # local pass now and defer the remote pass to _forward_decode_split.
            self._forward_decode_split(
                q=q,
                swa_cache=swa_cache,
                kv_cache=kv_cache,
                persistent_kv_cache=persistent_kv_cache,
                swa_metadata=swa_metadata,
                attn_metadata=attn_metadata,
                split_miss=split_miss,
                num_decodes=num_decodes,
                num_decode_tokens=num_decode_tokens,
                block_size=block_size,
                topk_indices=self.topk_indices_buffer[:num_decode_tokens],
                global_local=global_local,
                local_lens=local_lens,
                tile_metadata=swa_metadata.tile_sched_c4a,
                output=output,
            )
            return

        out, _ = flash_mla_with_kvcache(
            q=q,
            k_cache=swa_cache,
            block_table=None,
            head_dim_v=512,
            tile_scheduler_metadata=tile_metadata,
            cache_seqlens=None,
            is_fp8_kvcache=True,
            indices=swa_indices,
            topk_length=swa_lens,
            softmax_scale=self.scale,
            attn_sink=self.attn_sink,
            extra_k_cache=kv_cache if not swa_only else None,
            extra_indices_in_kvcache=topk_indices,
            extra_topk_length=topk_lens,
            out=output.unsqueeze(1),
        )

    @staticmethod
    def _validate_admission_command(command, identity):
        from vllm.v1.unified_kv.admission import AdmissionCommand

        if command is None:
            return None
        if not isinstance(command, AdmissionCommand):
            raise TypeError("Unified KV admission lookup returned malformed command.")
        if command.identity != identity:
            raise ValueError(
                "Unified KV admission command identity does not match the staging page."
            )
        if command.replacement_phase not in ("prepare", "commit", "rollback"):
            raise ValueError("Unified KV admission command has invalid phase.")
        if (
            isinstance(command.target_block_id, bool)
            or not isinstance(command.target_block_id, int)
            or command.target_block_id < 0
            or isinstance(command.staged_version, bool)
            or not isinstance(command.staged_version, int)
            or command.staged_version < 0
        ):
            raise ValueError("Unified KV admission command is malformed.")
        return command

    def _lookup_admission_command(self, identity):
        lookup = getattr(
            self._remote_staging_provider, "lookup_admission_command", None
        )
        if lookup is None:
            return None
        return self._validate_admission_command(lookup(identity), identity)

    def _lookup_admission_commands(self, identities):
        lookup = getattr(
            self._remote_staging_provider, "lookup_admission_commands", None
        )
        if lookup is None:
            return tuple(
                self._lookup_admission_command(identity) for identity in identities
            )
        commands = tuple(lookup(identities))
        return tuple(
            self._validate_admission_command(command, identity)
            for command, identity in zip(commands, identities, strict=True)
        )

    def _record_install_result(self, command) -> None:
        from vllm.v1.unified_kv.admission import AdmissionResult

        victim = command.victim_logical_page_id
        replacement = victim is not None
        result = AdmissionResult(
            request_id=command.request_id,
            namespace_id=command.namespace_id,
            layer_name=command.layer_name,
            logical_page_id=command.logical_page_id,
            action="install",
            copy_completed=True,
            target_block_id=command.target_block_id,
            victim_logical_page_id=victim,
            fetch_epoch=command.staging_fetch_epoch,
            staged_version=command.staged_version,
            victim_version=command.victim_version,
            staged_score=command.staged_score,
            victim_score=command.victim_score,
            worker_step=0,
            victim_fetch_epoch=command.victim_fetch_epoch,
            victim_request_id=command.victim_request_id,
            victim_request_generation=command.victim_request_generation,
            replacement_phase="copied" if replacement else "committed",
        )
        self._remote_staging_provider.record_admission_result(result)

    @staticmethod
    def _resolve_page_slots(prepared):
        """Page-to-slot table, tolerating providers without deferred resolution.

        The compact peer-fetch path leaves the page list on the device until a
        host consumer asks, so this is the only place that materializes it. Test
        doubles that build the table eagerly keep working unchanged.
        """
        resolve = getattr(prepared, "resolve_page_slots", None)
        if resolve is not None:
            return resolve()
        return prepared.page_slots

    def _emit_staged_candidate(self, prepared, page_key) -> None:
        """Publish a retained page to the provider's candidate callback."""
        provider = self._remote_staging_provider
        callback = None
        for name in (
            "emit_staged_candidate",
            "record_staged_candidate",
            "emit_candidate",
            "record_candidate",
        ):
            callback = getattr(provider, name, None)
            if callback is not None:
                break
        if callback is None:
            return

        candidate = page_key
        candidates = getattr(provider, "retained_candidates", None)
        if candidates is not None:
            for entry in candidates(prepared.fetch_epoch):
                key = entry.key
                if (
                    key.request_id == page_key.request_id
                    and key.logical_page_id == page_key.logical_page_id
                    and key.fetch_epoch == prepared.fetch_epoch
                ):
                    candidate = entry
                    break
        callback(candidate)

    def _consume_retained_admissions(
        self,
        persistent_kv_cache: torch.Tensor | None,
        *,
        exclude_keys: frozenset[tuple[str, int]] = frozenset(),
    ) -> None:
        provider = self._remote_staging_provider
        if provider is None or persistent_kv_cache is None:
            return
        retained_candidates = getattr(provider, "retained_candidates", None)
        if retained_candidates is None:
            return
        for candidate in retained_candidates():
            key = candidate.key
            if (key.request_id, key.logical_page_id) in exclude_keys:
                continue
            identity = (
                key.request_id,
                key.namespace_id,
                key.request_generation,
                self.prefix,
                key.logical_page_id,
                key.fetch_epoch,
            )
            command = self._lookup_admission_command(identity)
            if command is None:
                continue
            provider.copy_retained_page_to_persistent(
                persistent_kv_cache,
                command.target_block_id,
                request_id=key.request_id,
                logical_page_id=key.logical_page_id,
                fetch_epoch=key.fetch_epoch,
                request_generation=key.request_generation,
            )
            self._record_install_result(command)
            # The retained copy is a device-side transfer; fence it before
            # returning the arena slot to the provider.
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream())
            event.synchronize()
            if not provider.release_retained_page(
                key.request_id,
                key.logical_page_id,
                key.fetch_epoch,
                key.request_generation,
            ):
                raise RuntimeError("Retained Unified KV staging page disappeared.")

    def _split_attention_enabled(self) -> bool:
        """Whether this layer participates in Unified KV split attention.

        Split attention exists only to serve non-resident pages, so it is active
        only under a partial warm policy. It is gated on ``compress_ratio == 4``
        at the call site: C128A/HCA and SWA-only layers never split.
        """
        return get_unified_kv_config().split_attention_enabled

    def _detect_and_split_remote_pages(
        self,
        topk_indices: torch.Tensor,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata,
        num_decodes: int,
        block_size: int,
        is_valid: torch.Tensor,
    ):
        """Run miss detection on the raw per-layer top-k.

        Thin wrapper over :func:`_detect_split_and_resolve_local` kept for
        unit tests that bind this method directly.
        """
        miss, _, _ = _detect_split_and_resolve_local(
            topk_indices,
            swa_metadata,
            attn_metadata,
            num_decodes,
            block_size,
            is_valid,
        )
        return miss

    def _detect_graph_for(self):
        if self._detect_graph is None:
            from vllm.models.deepseek_v4.common.eager_graph import (
                EagerSegmentGraph,
            )

            self._detect_graph = EagerSegmentGraph(f"ukv-detect:{self.prefix}")
        return self._detect_graph

    def _mark_admission_inputs_ready(self, attn_metadata) -> None:
        """Arm the admission worker's grouping-D2H ordering edge here.

        That D2H reads only the miss-detection outputs, so its edge belongs
        right after detect. ``submit`` records one otherwise, but by then the
        peer-fetch publish kernels are queued ahead of it and the worker waits
        out GPU work it has no dependency on.

        The guards mirror the ones :meth:`_forward_decode_split` uses to
        resolve the pipeline, so a layer marks only when the same layer's
        ``submit`` will claim the mark.
        """
        if not EARLY_INPUTS_READY:
            return
        config = get_unified_kv_config()
        if not config.worker_page_placement or not getattr(
            config, "worker_placement_fast_path", False
        ):
            return
        worker_lru = getattr(attn_metadata, "unified_kv_worker_lru", None)
        if worker_lru is None:
            return
        from vllm.v1.unified_kv.worker_placement import get_admission_pipeline

        if config.conserve_pool:
            session = getattr(self._remote_staging_provider, "_peer_fetch", None)
            if session is None or not getattr(session, "ready", False):
                return
            coordinator_for = getattr(
                self._remote_staging_provider, "pending_remap_coordinator", None
            )
            if (
                coordinator_for is not None
                and getattr(coordinator_for(), "_native_writeback_ledger", None)
                is not None
            ):
                return
            pipeline = get_conserve_admission_pipeline(worker_lru)
        else:
            pipeline = get_admission_pipeline(worker_lru)
        if pipeline is not None:
            pipeline.mark_inputs_ready(self.prefix)

    def _local_head(
        self,
        local_indices: torch.Tensor,
        local_lens: torch.Tensor,
        q: torch.Tensor,
        swa_lens: torch.Tensor,
        swa_indices: torch.Tensor,
        kv_cache: torch.Tensor,
        swa_cache: torch.Tensor,
    ):
        """Local pass of the split attention: pure device work, graphable.

        Writes the shared local_out buffer via out= so the remote tail reads
        it as a verified stable input; the plan tensors are graph-pool
        allocations recomputed by the recorded planner at replay.
        """
        local_out = _local_out_buf(q.device, q.shape[2], q.dtype, q.shape[0])[
            : q.shape[0]
        ]
        try:
            _, local_lse = flash_mla_with_kvcache(
                q=q,
                k_cache=swa_cache,
                block_table=None,
                head_dim_v=512,
                tile_scheduler_metadata=get_mla_metadata()[0],
                cache_seqlens=None,
                is_fp8_kvcache=True,
                indices=swa_indices,
                topk_length=swa_lens,
                softmax_scale=self.scale,
                attn_sink=None,  # applied once after the merge, never per pass
                extra_k_cache=kv_cache,
                extra_indices_in_kvcache=local_indices,
                extra_topk_length=local_lens,
                out=local_out,
            )
        except Exception:
            if os.environ.get("UNIFIED_KV_FLASH_SHAPE_DEBUG") == "1":
                logger.warning(
                    "UKV local-head flash shape dump: q=%s indices=%s "
                    "swa_lens=%s local_indices=%s local_lens=%s",
                    tuple(q.shape),
                    tuple(swa_indices.shape),
                    tuple(swa_lens.shape),
                    tuple(local_indices.shape),
                    tuple(local_lens.shape),
                )
            raise
        return local_lse

    def _maybe_capture_local_head(self, q: torch.Tensor, bucket: int) -> None:
        """Synthetic capture of the local head during the startup capture
        phase, using the window metadata's persistent builder buffers for
        the stable inputs so live replay passes the address checks."""
        if self._local_head_graph is None:
            from vllm.models.deepseek_v4.common.eager_graph import (
                EagerSegmentGraph,
            )

            self._local_head_graph = EagerSegmentGraph(f"ukv-local-head:{self.prefix}")
        graph = self._local_head_graph
        if graph.has_entry(bucket):
            return
        if _REMOTE_TAIL_GRAPH_MODE == "0":
            return
        forward_context = get_forward_context()
        attn_metadata = getattr(forward_context, "attn_metadata", None)
        if not isinstance(attn_metadata, dict):
            return
        swa_metadata = attn_metadata.get(self.swa_cache_layer.prefix)
        flashmla_metadata = attn_metadata.get(self.prefix)
        if swa_metadata is None or flashmla_metadata is None:
            return
        # Detect segment: every input is an address-stable runner/builder
        # buffer, so the window metadata carries the live addresses.
        detect_graph = self._detect_graph_for()
        if not detect_graph.has_entry(bucket):
            from vllm.v1.unified_kv.split_triton_kernels import (
                detect_compact_global_triton,
            )

            block_size = flashmla_metadata.block_size // self.compress_ratio
            detect_graph.run(
                bucket,
                [
                    self.topk_indices_buffer[:bucket],
                    flashmla_metadata.block_table[:bucket],
                    swa_metadata.token_to_req_indices,
                    swa_metadata.is_valid_token,
                ],
                lambda t, bt, t2r, iv: detect_compact_global_triton(
                    t, bt, t2r, iv, block_size
                ),
                staged=[False, False, False, False],
            )
        if self.kv_cache is None or not self.kv_cache.numel():
            return
        topk_width = self.topk_indices_buffer.shape[-1]
        local_indices = torch.zeros(
            (bucket, 1, topk_width), dtype=torch.int32, device=q.device
        )
        local_lens = torch.zeros(bucket, dtype=torch.int32, device=q.device)
        graph.run(
            bucket,
            [
                local_indices,
                local_lens,
                q.unsqueeze(1),
                swa_metadata.decode_swa_lens,
                swa_metadata.decode_swa_indices,
                self.kv_cache.unsqueeze(-2),
                self.swa_cache_layer.kv_cache.unsqueeze(-2),
            ],
            self._local_head,
            staged=[True, True, True, False, False, False, False],
        )

    def _remote_tail_scratch_for(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Persistent dummy SWA inputs for the remote pass.

        The remote pass suppresses SWA with topk_length == 0, so the indices
        are never read; a self-owned zeros buffer is equivalent to the
        builder's decode_swa_indices and, unlike it, is address-stable for
        the segment graph at both synthetic capture and live replay.
        """
        if self._remote_tail_scratch is None:
            # Bigger buckets never capture (the grapher's own gate), so the
            # scratch only needs to cover capturable sizes.
            cap = _max_capture_tokens()
            zero_lens = torch.zeros(cap, dtype=torch.int32, device=device)
            swa_indices = torch.zeros(
                (cap, 1, self.window_size), dtype=torch.int32, device=device
            )
            out_buf = torch.empty(
                (cap, self.padded_heads, 512),
                dtype=torch.bfloat16,
                device=device,
            )
            self._remote_tail_scratch = (zero_lens, swa_indices, out_buf)
        return self._remote_tail_scratch

    def _fused_scratch_slices_for(
        self, bucket: int, device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Address-stable ``zero_lens``/``swa_indices`` slices for one bucket.

        The scratch tensors are persistent, so the slices are deterministic
        per bucket; caching them keeps per-call view construction off the
        fused replay's host path.
        """
        cached = self._scratch_slices.get(bucket)
        if cached is None:
            zero_lens, swa_indices, _ = self._remote_tail_scratch_for(device)
            cached = (zero_lens[:bucket], swa_indices[:bucket])
            self._scratch_slices[bucket] = cached
        return cached

    def _remote_tail(
        self,
        local_out: torch.Tensor,
        local_lse: torch.Tensor,
        remote_indices: torch.Tensor,
        remote_lens: torch.Tensor,
        q: torch.Tensor,
        zero_lens: torch.Tensor,
        swa_indices: torch.Tensor,
        staging_cache: torch.Tensor,
        swa_cache: torch.Tensor,
        out_buf: torch.Tensor,
        remote_out: torch.Tensor | None = None,
        remote_lse: torch.Tensor | None = None,
    ) -> None:
        if remote_out is not None:
            # merge-only segment: the remote pass ran eagerly outside.
            merged = fused_merge_and_sink(
                local_out, local_lse, remote_out, remote_lse, self.attn_sink
            )
            out_buf.unsqueeze(1).copy_(merged)
            return
        """Remote pass + LSE merge + output write: pure device work.

        Captured per bucket by the EagerSegmentGraph; the tile-scheduler
        plan tensors are graph-pool allocations made at capture and the
        planner kernel recomputes them from the staged lengths at replay.
        """
        # SWA is suppressed via topk_length=0 (zero-width indices are
        # rejected by the kernel, zero lengths are skipped).
        try:
            if _REMOTE_TAIL_SINGLE_CACHE:
                remote_out, remote_lse = flash_mla_with_kvcache(
                    q=q,
                    k_cache=staging_cache.unsqueeze(-2),
                    block_table=None,
                    head_dim_v=512,
                    tile_scheduler_metadata=get_mla_metadata()[0],
                    cache_seqlens=None,
                    is_fp8_kvcache=True,
                    indices=remote_indices,
                    topk_length=remote_lens,
                    softmax_scale=self.scale,
                    attn_sink=None,
                )
            else:
                remote_out, remote_lse = flash_mla_with_kvcache(
                    q=q,
                    k_cache=swa_cache,
                    block_table=None,
                    head_dim_v=512,
                    tile_scheduler_metadata=get_mla_metadata()[0],
                    cache_seqlens=None,
                    is_fp8_kvcache=True,
                    indices=swa_indices,
                    topk_length=zero_lens,
                    softmax_scale=self.scale,
                    attn_sink=None,
                    extra_k_cache=staging_cache.unsqueeze(-2),
                    extra_indices_in_kvcache=remote_indices,
                    extra_topk_length=remote_lens,
                )
        except Exception:
            if os.environ.get("UNIFIED_KV_FLASH_SHAPE_DEBUG") == "1":
                logger.warning(
                    "UKV remote-tail flash shape dump: q=%s swa_indices=%s "
                    "zero_lens=%s remote_indices=%s remote_lens=%s",
                    tuple(q.shape),
                    tuple(swa_indices.shape),
                    tuple(zero_lens.shape),
                    tuple(remote_indices.shape),
                    tuple(remote_lens.shape),
                )
            raise
        merged = fused_merge_and_sink(
            local_out, local_lse, remote_out, remote_lse, self.attn_sink
        )
        # The caller's output buffer moves between the capture-phase window
        # and live replay, so the segment writes a persistent buffer and the
        # caller copies it out eagerly.
        out_buf.unsqueeze(1).copy_(merged)

    def _maybe_capture_remote_tail(self, q: torch.Tensor, output: torch.Tensor) -> None:
        """Synthetic capture of the remote tail during the startup capture
        phase; the split path never runs there on its own."""
        capture = BreakableCUDAGraphCapture.current()
        if capture is None or capture._capturing:
            # Only the capture-model eager windows are usable; other startup
            # passes (e.g. profile_cudagraph_memory) run before the staging
            # providers are registered.
            return
        if self._remote_staging_provider is None:
            self._resolve_staging_provider()
        provider = self._remote_staging_provider
        staging_cache = provider.staging_cache_view() if provider is not None else None
        if staging_cache is None:
            return
        if self._remote_tail_graph is None:
            from vllm.models.deepseek_v4.common.eager_graph import (
                EagerSegmentGraph,
            )

            self._remote_tail_graph = EagerSegmentGraph(
                f"ukv-remote-tail:{self.prefix}"
            )
        graph = self._remote_tail_graph
        bucket = q.shape[0]
        if bucket > _max_capture_tokens():
            # Buckets beyond the capture cap stay eager by design; the
            # synthetic scratch (local_out, remote-tail zeros) is only sized
            # for capturable buckets, so there is no entry to synthesize for
            # larger ones and the kernel would reject the clamped shapes.
            return
        self._maybe_capture_local_head(q, bucket)
        if graph.has_entry(bucket):
            return
        mode = _REMOTE_TAIL_GRAPH_MODE
        if mode == "0":
            return
        zero_lens, swa_indices, out_buf = self._remote_tail_scratch_for(q.device)
        if bucket > zero_lens.shape[0]:
            # The scratch is sized to the capture cap. graph.run would gate
            # this bucket to its eager fallback, but that fallback still runs
            # fn with the scratch slices clamped to the cap, mismatching q.
            return
        if mode == "merge":
            # Bisect mode: capture merge+copy only; the remote pass runs
            # eagerly at live steps and its results arrive as staged inputs.
            num_heads = q.shape[1]
            local_out = torch.zeros(
                (bucket, 1, num_heads, 512), dtype=q.dtype, device=q.device
            )
            local_lse = torch.zeros(
                (bucket, num_heads, 1), dtype=torch.float32, device=q.device
            )
            remote_out = torch.zeros_like(local_out)
            remote_lse = torch.zeros_like(local_lse)
            graph.run(
                bucket,
                [local_out, local_lse, remote_out, remote_lse, out_buf[:bucket]],
                lambda lo, ll, ro, rl, ob: self._remote_tail(
                    lo, ll, None, None, None, None, None, None, None, ob, ro, rl
                ),
                staged=[True, True, True, True, False],
            )
            return
        num_heads = q.shape[1]
        # Same shared buffer the live local pass writes via out=, so the
        # stable-input address check passes at replay.
        local_out = _local_out_buf(q.device, num_heads, q.dtype, bucket)[:bucket]
        local_lse = torch.zeros(
            (bucket, num_heads, 1), dtype=torch.float32, device=q.device
        )
        topk_width = self.topk_indices_buffer.shape[-1]
        remote_indices = torch.zeros(
            (bucket, 1, topk_width), dtype=torch.int32, device=q.device
        )
        # One remote page per token keeps the captured pass non-degenerate;
        # slot 0 of the arena always exists.
        remote_lens = torch.ones(bucket, dtype=torch.int32, device=q.device)
        graph.run(
            bucket,
            [
                local_out,
                local_lse,
                remote_indices,
                remote_lens,
                q.unsqueeze(1),
                zero_lens[:bucket],
                swa_indices[:bucket],
                staging_cache,
                self.swa_cache_layer.kv_cache.unsqueeze(-2),
                out_buf[:bucket],
            ],
            self._remote_tail,
            staged=[False, True, True, True, True, False, False, False, False, False],
        )

    def _fused_split_segment_factory(self, session, flag_slot: int = -1):
        """Build the one-graph split segment bound to one peer-fetch session.

        The completion spin and control snapshot are extension launches whose
        raw pointers (control/request/pinned) are baked into the graph at
        capture; replay correctness relies on the session outliving the
        graphs, which callers guard by identity-checking ``_fused_session``
        against the live ticket's session. Fusing also removes the staging
        copies of the local results: they become graph-internal tensors.

        With backend publish enabled (plan §4), the segment additionally
        spins on this layer's publish flag before the completion spin and
        resets it after the remote tail: the flag is the release handoff
        from the publish thread, whose map kernel rewrites the shared
        remote-index buffers the remote pass reads.
        """
        wait_in_stream = session.wait_completion_in_stream
        snapshot_in_stream = session.snapshot_control_in_stream
        use_flag = flag_slot >= 0 and backend_publish_enabled()

        def segment(
            local_indices,
            local_lens,
            q,
            swa_lens,
            swa_indices,
            kv_cache,
            swa_cache,
            remote_indices,
            remote_lens,
            zero_lens,
            swa_scratch,
            staging_cache,
            out_buf,
        ):
            local_lse = self._local_head(
                local_indices,
                local_lens,
                q,
                swa_lens,
                swa_indices,
                kv_cache,
                swa_cache,
            )
            if use_flag:
                # Backend publish only: wait for the publish thread's
                # release of this layer's publish+map outputs.
                session.spin_publish_flag_in_stream(flag_slot)
            # Device-side wait for this fetch; the request block names it.
            wait_in_stream()
            self._remote_tail(
                _local_out_buf(q.device, q.shape[2], q.dtype, q.shape[0])[: q.shape[0]],
                local_lse,
                remote_indices,
                remote_lens,
                q,
                zero_lens,
                swa_scratch,
                staging_cache,
                swa_cache,
                out_buf,
            )
            if use_flag:
                # The staging bytes are consumed; only now may the next
                # step's publish rewrite this slot's outputs.
                session.reset_publish_flag_in_stream(flag_slot)
            # Tail memcpy node: pinned control snapshot for the host's
            # fault read, stream-ordered behind the spin above.
            snapshot_in_stream()

        return segment

    def _maybe_capture_fused_split(self, q: torch.Tensor, output: torch.Tensor) -> None:
        """Synthetic capture of the fused split segment during the startup
        capture phase; requires a live peer-fetch session whose pointers can
        be baked into the graph."""

        def _skip(reason: str) -> None:
            if os.environ.get("UNIFIED_KV_FUSED_CAPTURE_DEBUG", "0") == "1":
                logger.info("fused split capture skipped (%s): %s", self.prefix, reason)

        capture = BreakableCUDAGraphCapture.current()
        if capture is None or capture._capturing:
            _skip("no eager-break capture window")
            return
        if _REMOTE_TAIL_GRAPH_MODE != "1":
            _skip("remote tail graph disabled")
            return
        if _FUSED_SPLIT_GRAPH_ENABLED is False:
            _skip("fused split graph disabled")
            return
        if self._remote_staging_provider is None:
            self._resolve_staging_provider()
        provider = self._remote_staging_provider
        if provider is None:
            _skip("staging provider unresolved")
            return
        session = getattr(provider, "peer_fetch_session", None)
        if session is None or not getattr(
            session, "supports_in_stream_completion", False
        ):
            _skip("no in-stream-completion peer-fetch session")
            return
        if self._fused_session is not None and self._fused_session is not session:
            # A different session's pointers are already baked; graphs cannot
            # rebind, so the fused path stays off.
            _skip("session rebound after capture")
            return
        forward_context = get_forward_context()
        attn_metadata = getattr(forward_context, "attn_metadata", None)
        if not isinstance(attn_metadata, dict):
            _skip("capture metadata is not a dict")
            return
        swa_metadata = attn_metadata.get(self.swa_cache_layer.prefix)
        if swa_metadata is None:
            _skip("no swa metadata during capture")
            return
        if self.kv_cache is None or not self.kv_cache.numel():
            _skip("kv cache not allocated")
            return
        staging_cache = provider.staging_cache_view()
        if staging_cache is None:
            _skip("no staging cache view")
            return
        from vllm.models.deepseek_v4.common.eager_graph import EagerSegmentGraph

        bucket = q.shape[0]
        if bucket > _max_capture_tokens():
            return
        if self._fused_split_graph is None:
            self._fused_split_graph = EagerSegmentGraph(
                f"ukv-fused-split:{self.prefix}"
            )
        if self._fused_split_graph.has_entry(bucket):
            return
        if self._fused_split_fn is None:
            flag_slot = -1
            bp_ok = self._backend_publish_ok()
            logger.info_once(
                "Unified KV fused capture on %s: backend_publish_ok=%s",
                self.prefix,
                bp_ok,
            )
            if bp_ok:
                # The flag buffer's address is baked into every captured
                # graph, so it must be sized once for all publishing layers
                # before the first capture.
                from vllm.v1.unified_kv.staging_registry import (
                    publish_flag_slot_count,
                )

                session.ensure_publish_flags(publish_flag_slot_count())
                flag_slot = getattr(provider, "publish_flag_slot", -1)
            self._fused_split_fn = self._fused_split_segment_factory(session, flag_slot)
            self._fused_session = session
        zero_lens, swa_indices, out_buf = self._remote_tail_scratch_for(q.device)
        topk_width = self.topk_indices_buffer.shape[-1]
        # Capture with the REAL persistent buffers the live path uses, so
        # every input can be declared stable (address-verified at replay,
        # no staging copy): the detect-workspace buffers behind
        # local_indices/local_lens, the provider's persistent remote-index
        # buffers, and the outer graph's own q/output activation slots.
        ws_key = (bucket, topk_width, q.device.index)
        ws_bufs = self._detect_ws.get(ws_key)
        if ws_bufs is None:
            i32 = dict(dtype=torch.int32, device=q.device)
            ws_bufs = (
                torch.empty((bucket, topk_width), **i32),
                torch.empty((bucket, topk_width), **i32),
                torch.empty((bucket, topk_width), **i32),
                torch.empty((bucket, topk_width), dtype=torch.uint8, device=q.device),
                torch.empty((bucket, topk_width), **i32),
                torch.empty(bucket, **i32),
            )
            self._detect_ws[ws_key] = ws_bufs
        local_indices = ws_bufs[4].view(bucket, 1, topk_width)
        local_lens = ws_bufs[5]
        # Keyed by the compact planner's 2-D topk shape, exactly like the
        # live submit; viewed into the capture's 3-D form (same storage).
        remote_indices, remote_lens = provider.persistent_remote_index_buffers(
            device=q.device,
            dtype=torch.int32,
            topk_shape=(bucket, topk_width),
        )
        # The first (eager warm) run executes for real: zero local pages and
        # one remote page per token keep it non-degenerate without reading
        # uninitialized indices. Live submits overwrite both buffers later.
        local_indices.zero_()
        local_lens.zero_()
        remote_indices.zero_()
        remote_lens.fill_(1)
        remote_indices = remote_indices.view(bucket, 1, topk_width)
        # The completion spin passes trivially here: the session has not
        # published anything during startup, so the request block's sequence
        # still equals the zero-initialized completion sequence. The flag
        # spin, in contrast, would wait out its whole bound: prime the flag
        # so the eager warm run passes it, and let that same run's reset
        # node return the flag to 0 before live steps.
        if self._backend_publish_ok():
            warm_slot = getattr(provider, "publish_flag_slot", -1)
            if warm_slot >= 0:
                session.prime_publish_flag(warm_slot)
        self._fused_split_graph.run(
            bucket,
            [
                local_indices,
                local_lens,
                q.unsqueeze(1),
                swa_metadata.decode_swa_lens,
                swa_metadata.decode_swa_indices,
                self.kv_cache.unsqueeze(-2),
                self.swa_cache_layer.kv_cache.unsqueeze(-2),
                remote_indices,
                remote_lens,
                zero_lens[:bucket],
                swa_indices[:bucket],
                staging_cache,
                output,
            ],
            self._fused_split_fn,
            staged=[False] * 13,
        )

    def _backend_publish_ok(self) -> bool:
        """plan §8 fallback triggers, shared by capture and live submit.

        The graph's flag nodes and the publish path's backend decision must
        agree exactly: a captured spin whose publishes never run on the
        backend thread would wait out its bound every replay, and a backend
        publish whose graph has no spin would leave the flag set (a stale-1
        hazard for the next step). Both call sites therefore consult this
        single predicate.
        """
        if not backend_publish_enabled():
            return False
        vllm_config = getattr(self, "vllm_config", None)
        if vllm_config is None:
            return False
        if vllm_config.parallel_config.pipeline_parallel_size > 1:
            return False
        if getattr(vllm_config.scheduler_config, "async_scheduling", False):
            return False
        from vllm.v1.unified_kv.config import get_unified_kv_config

        return not getattr(get_unified_kv_config(), "conserve_pool", False)

    def _fused_split_prefused(self, num_decode_tokens: int, miss_trace) -> bool:
        """The pre-publish half of the fused-segment eligibility test.

        Publishing is irreversible, so the fused decision must be decidable
        before the submit below. Every input is known at this point: the
        graph-mode constants, this module's capture state, the step's token
        count, and the provider's peer-fetch session identity. The fetch's
        own §14 eligibility is NOT decidable here — a layer whose submit
        falls back to the host path fails the ticket re-check after publish
        and runs the unfused path exactly as before.
        """
        if (
            miss_trace is not None
            or _REMOTE_TAIL_GRAPH_MODE != "1"
            or not _FUSED_SPLIT_GRAPH_ENABLED
            or num_decode_tokens > _max_capture_tokens()
        ):
            return False
        if getattr(self, "_fused_split_graph", None) is None:
            return False
        provider = self._remote_staging_provider
        session = (
            getattr(provider, "peer_fetch_session", None)
            if provider is not None
            else None
        )
        # ``_fused_split_graph is not None`` implies ``_fused_session`` was
        # set alongside it at capture, so the identity check below never
        # collapses to ``None is None``.
        return (
            session is not None
            and session is self._fused_session
            and getattr(session, "supports_in_stream_completion", False)
        )

    def _collect_miss_trace(
        self,
        *,
        split_miss,
        topk_indices: torch.Tensor,
        token_to_req: torch.Tensor,
        is_valid: torch.Tensor,
        request_ids,
        request_generations,
        prompt_lens,
        seq_lens_cpu,
        num_decodes: int,
        num_decode_tokens: int,
        block_size: int,
    ) -> dict:
        """Snapshot one layer's detect output as a JSON-safe record.

        ``miss_token_ids`` are raw selector coordinates (compressed-token
        indices within the request); the token position is that value times
        the compress ratio. Pages are logical page ids (compressed index //
        storage block size).
        """
        toks = topk_indices[:num_decode_tokens].tolist()
        pages = split_miss.page_ids[:num_decode_tokens].tolist()
        remote = split_miss.is_remote[:num_decode_tokens].tolist()
        t2r = token_to_req[:num_decode_tokens].tolist()
        valid = is_valid[:num_decode_tokens].tolist()
        per_request: dict[str, dict] = {}
        for row in range(num_decode_tokens):
            if not valid[row]:
                continue
            req_idx = t2r[row]
            if req_idx >= num_decodes or request_ids[req_idx] is None:
                continue
            entry = per_request.setdefault(
                request_ids[req_idx],
                {
                    "selected_token_ids": set(),
                    "miss_token_ids": set(),
                    "miss_page_ids": set(),
                },
            )
            for tok, page, is_rem in zip(
                toks[row], pages[row], remote[row], strict=True
            ):
                if tok < 0:
                    continue
                entry["selected_token_ids"].add(tok)
                if is_rem:
                    entry["miss_token_ids"].add(tok)
                    entry["miss_page_ids"].add(page)
        requests_out = []
        for req_idx in range(num_decodes):
            request_id = request_ids[req_idx]
            if request_id is None:
                continue
            entry = per_request.get(
                request_id,
                {
                    "selected_token_ids": set(),
                    "miss_token_ids": set(),
                    "miss_page_ids": set(),
                },
            )
            seq_len = int(seq_lens_cpu[req_idx]) if seq_lens_cpu is not None else None
            requests_out.append(
                {
                    "request_id": request_id,
                    "generation": (
                        int(request_generations[req_idx])
                        if request_generations is not None
                        else 0
                    ),
                    "seq_len": seq_len,
                    "prompt_len": (
                        int(prompt_lens[req_idx]) if prompt_lens is not None else None
                    ),
                    "num_selected_token_ids": len(entry["selected_token_ids"]),
                    "miss_token_ids": sorted(entry["miss_token_ids"]),
                    "miss_page_ids": sorted(entry["miss_page_ids"]),
                }
            )
        return {
            "layer": self.prefix,
            "layer_id": _miss_trace_layer_id(self.prefix),
            "step": self._miss_trace_step,
            "num_decodes": num_decodes,
            "num_decode_tokens": num_decode_tokens,
            "block_size": block_size,
            "topk_width": topk_indices.shape[-1],
            "device": topk_indices.device.index,
            "requests": requests_out,
        }

    def _fill_token_buffer(
        self,
        *,
        topk_indices: torch.Tensor,
        split_miss,
        prepared,
        attn_metadata: DeepseekV4FlashMLAMetadata,
        swa_metadata: "DeepseekSparseSWAMetadata",
        num_decodes: int,
        num_decode_tokens: int,
        is_valid: torch.Tensor,
        persistent_kv_cache: torch.Tensor | None,
        block_size: int,
        allow_defer: bool,
    ) -> tuple[torch.cuda.Stream | None, bool]:
        """Copy this step's still-missing tokens into the token buffer.

        Returns ``(fill_stream, deferred)``: the side stream the fill was
        forked onto, and whether it was deferred into the next CSA layer's
        detect launch, which then also records ``prepared.consumed_event``.
        Both are falsy when the fill ran (or was skipped) on the current
        stream. ``allow_defer`` is False when a consumer may wait on the
        consumed edge before the next layer runs.
        """
        token_buffer = get_token_buffer()
        layer = getattr(self, "_token_buffer_layer", -1)
        if (
            token_buffer is None
            or not token_buffer.active(num_decodes)
            or layer < 0
            or persistent_kv_cache is None
        ):
            return None, False
        tables = token_buffer.tables()
        if token_buffer.saves_candidates:
            topk_indices = token_buffer.candidates(
                layer, num_decode_tokens, topk_indices.shape[-1]
            )
        # token_to_req stays actual-sized: the kernel reads it only for valid
        # rows, and the padded-replay concatenation is a stream-local temporary.
        args = (
            topk_indices,
            split_miss.is_remote.view(torch.uint8),
            prepared.remote_indices.reshape(num_decode_tokens, -1),
            prepared.remote_lens,
            attn_metadata.block_table[:num_decodes],
            swa_metadata.token_to_req_indices,
            is_valid,
            persistent_kv_cache,
            prepared.staging_cache,
            block_size,
            tables.tags,
            tables.last,
            tables.score,
            tables.blocks,
            tables.row_ids,
            swa_metadata.seq_lens,
            tables.stats,
            layer,
            tables.policy,
            tables.log2_decay,
        )
        ext = detect_kernel_module()
        if allow_defer and token_buffer.defers_fill(layer):
            token_buffer.defer_fill(
                ext, args, getattr(prepared, "consumed_event", None)
            )
            return None, True
        if token_buffer.forks_fill(layer):
            ext.tokbuf_fill(
                *args,
                *token_buffer.fork_handles(layer, ext),
                value_bytes=tables.value_bytes,
                scale_bytes=tables.scale_bytes,
            )
            token_buffer.fill_forked(layer, args)
            return token_buffer.fill_stream, False
        ext.tokbuf_fill(
            *args, value_bytes=tables.value_bytes, scale_bytes=tables.scale_bytes
        )
        return None, False

    def _try_forward_decode_graph_front(
        self,
        *,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata,
        num_decodes: int,
        num_decode_tokens: int,
        block_size: int,
        is_valid: torch.Tensor,
        output: torch.Tensor,
    ) -> bool:
        """One-graph C4A split decode: detect+publish+map+local+wait+remote+snapshot.

        Captures the entire per-layer UKV miss-handling & split-attention chain
        into a single CUDA graph keyed by persistent buffer addresses and updates
        per-round fetch_seq / partition pointers in-place via
        cuGraphExecKernelNodeSetParams (~2us). Returns False to fall back to the
        standard eager-front path when any precondition is not met.
        """
        if (
            not _DSV4_GRAPH_FRONT
            or not _FUSED_SPLIT_GRAPH_ENABLED
            or _REMOTE_TAIL_GRAPH_MODE != "1"
            or _MISS_RECORDER is not None
            or _MISS_TRACE_PATH is not None
            or os.environ.get("UNIFIED_KV_DETECT_TRACE")
            or os.environ.get("UNIFIED_KV_MISS_TRACE")
            or self._remote_staging_provider is None
            or kv_cache is None
            or num_decode_tokens <= 0
            or num_decode_tokens > _max_capture_tokens()
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        provider = self._remote_staging_provider
        if not hasattr(provider, "prepare_token_graph_publish"):
            return False
        detect_ext = detect_kernel_module()
        topk_indices = self.topk_indices_buffer[:num_decode_tokens]
        if detect_ext is None or not topk_indices.is_cuda:
            return False
        if get_forward_context().additional_kwargs.get(UKV_PEER_FETCH_FAULT_CTX_KEY):
            return True

        tb_layer = getattr(self, "_token_buffer_layer", -1)
        token_buffer = get_token_buffer() if tb_layer >= 0 else None
        if token_buffer is not None and not token_buffer.active(num_decodes):
            token_buffer = None
        if token_buffer is not None and token_buffer.defers_fill(tb_layer):
            return False

        unified_kv_config = get_unified_kv_config()
        worker_placement = unified_kv_config.worker_page_placement
        worker_lru = getattr(attn_metadata, "unified_kv_worker_lru", None)
        worker_row = getattr(attn_metadata, "unified_kv_worker_row", None)
        worker_patch = getattr(attn_metadata, "unified_kv_worker_patch", None)
        worker_group_idx = getattr(attn_metadata, "unified_kv_group_idx", None)
        persistent_kv_cache = kv_cache
        if worker_placement and (
            worker_lru is None
            or worker_row is None
            or worker_patch is None
            or worker_group_idx is None
            or getattr(swa_metadata, "unified_kv_request_ids", None) is None
            or getattr(swa_metadata, "seq_lens", None) is None
        ):
            return False

        admission_pipeline = None
        plan_pipeline = None
        fast_path = getattr(
            unified_kv_config, "worker_placement_fast_path", False
        ) or getattr(unified_kv_config, "conserve_pool", False)
        if worker_placement and fast_path and not unified_kv_config.conserve_pool:
            from vllm.v1.unified_kv.worker_placement import get_admission_pipeline

            admission_pipeline = get_admission_pipeline(worker_lru)
        elif (
            worker_placement
            and getattr(unified_kv_config, "worker_placement_fast_path", False)
            and unified_kv_config.conserve_pool
        ):
            session = getattr(provider, "_peer_fetch", None)
            if session is not None and getattr(session, "ready", False):
                plan_pipeline = get_conserve_admission_pipeline(worker_lru)
        from vllm.v1.unified_kv.writeback_worker import get_bg_copy_worker

        _bg_copy_worker = get_bg_copy_worker()
        if admission_pipeline is not None:
            arena = getattr(provider, "arena", None)
            admission_pipeline.drain(getattr(arena, "next_partition", 0))
        if plan_pipeline is not None:
            arena = getattr(provider, "arena", None)
            plan_pipeline.retire_staging_partition(getattr(arena, "next_partition", 0))
        if _bg_copy_worker is not None and plan_pipeline is None:
            _bg_copy_worker.wait_event_on_current_stream()

        # Allocate persistent detect workspace buffers for this (tokens, width).
        width = topk_indices.shape[1]
        ws_key = (num_decode_tokens, width, topk_indices.device.index)
        bufs = self._detect_ws.get(ws_key)
        if bufs is None:
            i32 = dict(dtype=torch.int32, device=topk_indices.device)
            bufs = (
                torch.empty((num_decode_tokens, width), **i32),  # page_ids
                torch.empty((num_decode_tokens, width), **i32),  # local_pages
                torch.empty((num_decode_tokens, width), **i32),  # remote_pages
                torch.empty(
                    (num_decode_tokens, width),
                    dtype=torch.uint8,
                    device=topk_indices.device,
                ),  # is_remote
                torch.empty((num_decode_tokens, width), **i32),  # global_local
                torch.empty(num_decode_tokens, **i32),  # local_lens
            )
            self._detect_ws[ws_key] = bufs
        page_ids, local_pages, remote_pages, is_remote_u8, glo, local_lens = bufs
        is_remote_bool = is_remote_u8.view(torch.bool)
        split_miss = MissDetectionResult(
            local_pages=local_pages,
            remote_pages=remote_pages,
            page_ids=page_ids,
            is_remote=is_remote_bool,
        )

        prepared_step = get_prepared_writeback_layer(
            self.prefix, attn_metadata, provider, persistent_kv_cache
        )
        request_ids, request_generations, prompt_lens, seq_lens_cpu = (
            prepared_step.request_sequences
            if prepared_step is not None
            else _pad_request_sequences(swa_metadata, num_decodes, self.compress_ratio)
        )
        hot_max_swaps = getattr(unified_kv_config, "hot_max_swaps", 0)
        full_pages_per_request = (
            hot_max_swaps
            if (
                plan_pipeline is not None
                and getattr(unified_kv_config, "eviction_policy", "lru") == "hot"
                and hot_max_swaps > 0
            )
            else -1
        )
        req_ids = attn_metadata.req_id_per_token[:num_decode_tokens]
        step_row_bound = None
        step_page_bound = None
        if seq_lens_cpu is not None and getattr(
            unified_kv_config, "token_staging", False
        ):
            step_row_bound = _step_staging_rows_bound(
                seq_lens_cpu,
                num_decode_tokens // max(num_decodes, 1),
                width,
                block_size,
                self.compress_ratio,
                full_pages_per_request,
            )
        elif seq_lens_cpu is not None:
            step_page_bound = _step_miss_page_bound(
                seq_lens_cpu,
                num_decode_tokens // max(num_decodes, 1),
                width,
                block_size,
                self.compress_ratio,
            )

        try:
            prepared, spec = provider.prepare_token_graph_publish(
                req_ids=req_ids,
                is_valid=is_valid,
                topk_indices=topk_indices,
                is_remote=is_remote_bool,
                storage_block_size=block_size,
                request_ids=swa_metadata.unified_kv_request_ids,
                request_generations=getattr(
                    swa_metadata, "unified_kv_request_generations", None
                ),
                token_request_ids=getattr(
                    swa_metadata, "unified_kv_token_request_ids", None
                ),
                token_request_generations=getattr(
                    swa_metadata, "unified_kv_token_request_generations", None
                ),
                full_pages_per_request=full_pages_per_request,
                step_page_bound=step_page_bound,
                step_row_bound=step_row_bound,
            )
        except PeerFetchUnavailable as exc:
            logger.error(
                "Unified KV peer fetch ineligible on %s after READY: %s",
                self.prefix,
                exc,
            )
            get_forward_context().additional_kwargs[UKV_PEER_FETCH_FAULT_CTX_KEY] = (
                UKV_FAULT_HOST_INELIGIBLE,
                0,
            )
            return True
        if prepared is None or spec is None:
            return False

        try:
            swa_cache = self.swa_cache_layer.kv_cache.unsqueeze(-2)
            kv_cache_4d = kv_cache.unsqueeze(-2)
            q_4d = q.unsqueeze(1)
            local_indices = glo.view(num_decode_tokens, 1, -1)
            bt_decode = attn_metadata.block_table[:num_decodes]
            detect_t2r = swa_metadata.token_to_req_indices
            swa_lens = swa_metadata.decode_swa_lens
            swa_indices = swa_metadata.decode_swa_indices
            zero_slice, swa_scratch = self._fused_scratch_slices_for(
                num_decode_tokens, q.device
            )
            # Pre-allocate persistent local_out before any capture begins.
            local_out_buf = _local_out_buf(
                q.device, q_4d.shape[2], q_4d.dtype, num_decode_tokens
            )[:num_decode_tokens]
            spec.ensure_scratch()

            detect_args = (
                topk_indices,
                bt_decode,
                detect_t2r,
                is_valid,
                page_ids,
                local_pages,
                remote_pages,
                is_remote_u8,
                glo,
                local_lens,
                block_size,
            )
            tb_ptrs: tuple[int, ...] = ()
            directory_args: tuple | None = None
            if token_buffer is not None:
                tables = token_buffer.tables()
                cand_buf = (
                    token_buffer.candidates(tb_layer, num_decode_tokens, width)
                    if token_buffer.saves_candidates
                    else None
                )
                directory_args = (
                    tables.tags,
                    tables.last,
                    tables.score,
                    tables.blocks,
                    tables.row_ids,
                    swa_metadata.seq_lens,
                    tables.stats,
                    tb_layer,
                    tables.policy,
                    tables.log2_decay,
                    cand_buf,
                )
                tb_ptrs = (
                    tables.tags.data_ptr(),
                    tables.last.data_ptr(),
                    tables.score.data_ptr(),
                    tables.blocks.data_ptr(),
                    tables.row_ids.data_ptr(),
                    swa_metadata.seq_lens.data_ptr(),
                    tables.stats.data_ptr(),
                    0 if cand_buf is None else cand_buf.data_ptr(),
                    tb_layer,
                )

            session = spec.session
            graph_key = (
                num_decode_tokens,
                num_decodes,
                id(session),
                spec.shape_key,
                topk_indices.data_ptr(),
                bt_decode.data_ptr(),
                bt_decode.stride(0),
                detect_t2r.data_ptr(),
                detect_t2r.shape[0],
                is_valid.data_ptr(),
                q.data_ptr(),
                output.data_ptr(),
                swa_lens.data_ptr(),
                swa_indices.data_ptr(),
                kv_cache.data_ptr(),
                swa_cache.data_ptr(),
                prepared.staging_cache.data_ptr(),
                local_out_buf.data_ptr(),
                zero_slice.data_ptr(),
                swa_scratch.data_ptr(),
                *(t.data_ptr() for t in spec.stable_tensors),
                *tb_ptrs,
            )

            def _run_body() -> None:
                if directory_args is not None:
                    detect_ext.detect_compact_global_tokbuf(
                        *detect_args, *directory_args
                    )
                else:
                    detect_ext.detect_compact_global(*detect_args)
                spec.launch()
                local_lse = self._local_head(
                    local_indices,
                    local_lens,
                    q_4d,
                    swa_lens,
                    swa_indices,
                    kv_cache_4d,
                    swa_cache,
                )
                session.wait_completion_in_stream()
                self._remote_tail(
                    local_out_buf,
                    local_lse,
                    prepared.remote_indices.view(num_decode_tokens, 1, -1),
                    prepared.remote_lens,
                    q_4d,
                    zero_slice,
                    swa_scratch,
                    prepared.staging_cache,
                    swa_cache,
                    output,
                )
                session.snapshot_control_in_stream()

            front_graphs = getattr(self, "_front_fused_graphs", None)
            if front_graphs is None:
                front_graphs = OrderedDict()
                self._front_fused_graphs = front_graphs
            front_seen = getattr(self, "_front_fused_seen", None)
            if front_seen is None:
                front_seen = OrderedDict()
                self._front_fused_seen = front_seen
            graph = front_graphs.get(graph_key)
            if graph is not None:
                front_graphs.move_to_end(graph_key)
                spec.update_graph(graph)
                graph.replay()
            else:
                seen = front_seen.get(graph_key, 0) + 1
                front_seen[graph_key] = seen
                front_seen.move_to_end(graph_key)
                if len(front_seen) > 256:
                    front_seen.popitem(last=False)
                if seen >= 2:
                    if len(front_graphs) >= _FRONT_FUSED_MAX_ENTRIES:
                        front_graphs.popitem(last=False)
                    dev_idx = q.device.index
                    pool = _FRONT_FUSED_POOL.get(dev_idx)
                    if pool is None:
                        pool = torch.cuda.graph_pool_handle()
                        _FRONT_FUSED_POOL[dev_idx] = pool
                    current = torch.cuda.current_stream()
                    cap_stream = (
                        torch.cuda.Stream() if current.cuda_stream == 0 else current
                    )
                    new_graph = torch.cuda.CUDAGraph(keep_graph=True)
                    begun = False
                    with torch.cuda.stream(cap_stream):
                        try:
                            new_graph.capture_begin(
                                pool=pool, capture_error_mode="thread_local"
                            )
                            begun = True
                            _run_body()
                            new_graph.capture_end()
                        except Exception:
                            if begun:
                                new_graph.capture_end()
                            raise
                    new_graph.instantiate()
                    spec.bind_graph(new_graph)
                    front_graphs[graph_key] = new_graph
                    logger.info_once(
                        "Unified KV DSv4 graph-front fused path active on %s "
                        "(bucket=%d, num_decodes=%d): detect+publish+map+split_attn "
                        "replayed in 1 CUDA graph launch.",
                        self.prefix,
                        num_decode_tokens,
                        num_decodes,
                    )
                    new_graph.replay()
                else:
                    _run_body()

            fused_ticket = getattr(prepared, "ticket", None)
            if fused_ticket is not None:
                fused_ticket.mark_ordered_in_graph()
                fused_ticket.arm_snapshot()

            # Schedule admission/writeback now that detect+publish+remote are queued.
            token_to_req = swa_metadata.token_to_req_indices
            if token_to_req.shape[0] < num_decode_tokens:
                token_to_req = _padded_token_to_req(token_to_req, num_decode_tokens)
            token_to_req = token_to_req[:num_decode_tokens]

            async_admission = (
                admission_pipeline is not None
                and persistent_kv_cache is not None
                and getattr(prepared, "compact_slots", False)
            )
            plan_only = (
                plan_pipeline is not None
                and persistent_kv_cache is not None
                and getattr(prepared, "compact_slots", False)
            )
            admission_plan = None
            if async_admission or plan_only:
                bt_cpu = getattr(attn_metadata, "unified_kv_block_table_cpu", None)
                bt_gpu = getattr(attn_metadata, "unified_kv_block_table_gpu", None)
                bt_row_lens = getattr(
                    attn_metadata, "unified_kv_block_table_row_lens", None
                )
                row_index_map = getattr(attn_metadata, "unified_kv_row_index_map", None)
                mirror_requests = getattr(
                    attn_metadata, "unified_kv_mirror_requests", None
                )
                if (
                    bt_cpu is None
                    or (async_admission and bt_gpu is None)
                    or bt_row_lens is None
                    or row_index_map is None
                    or mirror_requests is None
                ):
                    raise RuntimeError(
                        "Unified KV async admission is missing block-table metadata."
                    )
                admission_kwargs = dict(
                    page_ids=split_miss.page_ids,
                    remote_pages=split_miss.remote_pages,
                    token_to_req=token_to_req,
                    is_valid=is_valid,
                    layer_name=self.prefix,
                    group_idx=worker_group_idx,
                    request_ids=request_ids,
                    request_generations=request_generations,
                    prompt_lens=prompt_lens,
                    num_requests=num_decodes,
                    access_steps=(
                        seq_lens_cpu
                        if seq_lens_cpu is not None
                        else swa_metadata.seq_lens[:num_decodes].tolist()
                    ),
                    tokens_per_page=block_size,
                    block_table_cpu=bt_cpu,
                    block_table_row_lens=bt_row_lens,
                    row_index_map=row_index_map,
                )
                if plan_only:
                    pending = provider.pending_remap_coordinator()
                    if pending is None:
                        raise RuntimeError(
                            "conserved plan requires pending coordinator"
                        )
                    if getattr(pending, "_native_writeback_ledger", None) is not None:
                        admission_plan = plan_pipeline.submit_writeback(
                            **admission_kwargs,
                            provider=provider,
                            writeback_worker=_bg_copy_worker,
                            metadata=attn_metadata,
                            persistent_kv_cache=persistent_kv_cache,
                            prepared=prepared,
                            prepared_step=prepared_step,
                        )
                    else:
                        from vllm.v1.unified_kv.warm_pins import warm_pin_keys

                        admission_plan = plan_pipeline.submit_plan(
                            **admission_kwargs,
                            pending_remap_keys=set(pending.pinned_page_keys)
                            | warm_pin_keys(
                                layer_name=self.prefix, group_idx=worker_group_idx
                            ),
                        )
                else:
                    admission_pipeline.submit(
                        **admission_kwargs,
                        provider=provider,
                        persistent_kv_cache=persistent_kv_cache,
                        staging_slot_base=getattr(prepared, "staging_slot_base", 0),
                        staging_partition=getattr(prepared, "staging_partition", 0),
                        block_table_gpu=bt_gpu,
                        mirror_requests=mirror_requests,
                    )

            fill_stream, fill_deferred = None, False
            if token_buffer is not None:
                fill_stream, fill_deferred = self._fill_token_buffer(
                    topk_indices=topk_indices,
                    split_miss=split_miss,
                    prepared=prepared,
                    attn_metadata=attn_metadata,
                    swa_metadata=swa_metadata,
                    num_decodes=num_decodes,
                    num_decode_tokens=num_decode_tokens,
                    is_valid=is_valid,
                    persistent_kv_cache=persistent_kv_cache,
                    block_size=block_size,
                    allow_defer=False,
                )
            fill_pending = fill_stream is not None or fill_deferred

            if getattr(prepared, "consumed_event", None) is not None and not (
                fill_deferred
            ):
                if async_admission:
                    if fill_stream is None:
                        admission_pipeline.signal_consumed(prepared)
                    else:
                        with torch.cuda.stream(fill_stream):
                            admission_pipeline.signal_consumed(prepared)
                else:
                    prepared.consumed_event.record(
                        fill_stream or torch.cuda.current_stream()
                    )

            wait_host = getattr(provider, "wait_host", None)
            if wait_host is not None:
                wait_host(prepared)
            else:
                provider.wait(prepared)

            if worker_placement and getattr(
                unified_kv_config, "worker_placement_fast_path", False
            ):
                if async_admission:
                    return True
                self._admit_worker_pages_fast(
                    prepared=prepared,
                    persistent_kv_cache=persistent_kv_cache,
                    swa_metadata=swa_metadata,
                    attn_metadata=attn_metadata,
                    split_miss=split_miss,
                    num_decodes=num_decodes,
                    block_size=block_size,
                    token_to_req=token_to_req,
                    is_valid=is_valid,
                    worker_lru=worker_lru,
                    worker_row=worker_row,
                    worker_patch=worker_patch,
                    worker_group_idx=worker_group_idx,
                    admission_plan=admission_plan,
                )
                if getattr(prepared, "admission_plan_discard", None) is None:
                    if fill_pending:
                        get_token_buffer().drain_fill()
                    provider.release_after_current_stream(prepared)
                return True
            if fill_pending:
                get_token_buffer().drain_fill()
            provider.release_after_current_stream(prepared)
            return True
        except PeerFetchFault as fault:
            plan_discard = getattr(prepared, "admission_plan_discard", None)
            if plan_discard is not None:
                plan_discard()
            try:
                if (
                    admission_pipeline is not None
                    and persistent_kv_cache is not None
                    and getattr(prepared, "compact_slots", False)
                ):
                    admission_pipeline.discard()
            finally:
                if unified_kv_config.conserve_pool and _bg_copy_worker is not None:
                    _bg_copy_worker.drain()
                torch.accelerator.synchronize()
                provider.abort(prepared)
            get_forward_context().additional_kwargs[UKV_PEER_FETCH_FAULT_CTX_KEY] = (
                fault.fault_code,
                fault.fault_detail,
            )
            return True
        except BaseException:
            plan_discard = getattr(prepared, "admission_plan_discard", None)
            if plan_discard is not None:
                plan_discard()
            try:
                if (
                    admission_pipeline is not None
                    and persistent_kv_cache is not None
                    and getattr(prepared, "compact_slots", False)
                ):
                    admission_pipeline.discard()
            finally:
                if unified_kv_config.conserve_pool and _bg_copy_worker is not None:
                    _bg_copy_worker.drain()
                torch.accelerator.synchronize()
                provider.abort(prepared)
            raise

    def _forward_decode_split(
        self,
        *,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        kv_cache: torch.Tensor | None,
        persistent_kv_cache: torch.Tensor | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata,
        split_miss,
        num_decodes: int,
        num_decode_tokens: int,
        block_size: int,
        topk_indices: torch.Tensor,
        global_local: torch.Tensor,
        local_lens: torch.Tensor,
        tile_metadata,
        output: torch.Tensor,
    ) -> None:
        """Local pass + remote pass + LSE merge for one C4A layer.

        The remote pass needs staging bytes that only exist after a fetch. The
        fetch path is injected through ``_remote_staging_provider``; while it is
        None the remote pass fails closed rather than reading garbage. The wait
        is split: the stream is ordered behind the fetch before the remote pass
        is enqueued, and the host-blocking fault observation runs after it.
        """

        assert self._remote_staging_provider is not None, (
            "Unified KV split attention reached a non-empty remote set but no "
            "remote staging provider is installed. Wire the fetch path before "
            "enabling partial warm policies, or a remote page would be read as "
            "garbage."
        )

        if get_forward_context().additional_kwargs.get(UKV_PEER_FETCH_FAULT_CTX_KEY):
            # A prior layer already faulted this step. The step is doomed
            # regardless, so skip the redundant fetch and leave `output`
            # untouched rather than risk retriggering the terminal fault.
            return

        unified_kv_config = get_unified_kv_config()
        worker_placement = unified_kv_config.worker_page_placement
        worker_lru = getattr(attn_metadata, "unified_kv_worker_lru", None)
        worker_row = getattr(attn_metadata, "unified_kv_worker_row", None)
        worker_patch = getattr(attn_metadata, "unified_kv_worker_patch", None)
        worker_group_idx = getattr(attn_metadata, "unified_kv_group_idx", None)
        if worker_placement:
            worker_metadata = {
                "unified_kv_worker_lru": worker_lru,
                "unified_kv_worker_row": worker_row,
                "unified_kv_worker_patch": worker_patch,
                "unified_kv_group_idx": worker_group_idx,
                "unified_kv_request_ids": getattr(
                    swa_metadata, "unified_kv_request_ids", None
                ),
                "seq_lens": getattr(swa_metadata, "seq_lens", None),
                "persistent_kv_cache": persistent_kv_cache,
            }
            missing = [name for name, value in worker_metadata.items() if value is None]
            if missing:
                raise RuntimeError(
                    "Unified KV worker page placement metadata is missing: "
                    + ", ".join(missing)
                )

        token_to_req = swa_metadata.token_to_req_indices
        if token_to_req.shape[0] < num_decode_tokens:
            token_to_req = _padded_token_to_req(token_to_req, num_decode_tokens)
        token_to_req = token_to_req[:num_decode_tokens]
        is_valid = swa_metadata.is_valid_token[:num_decode_tokens]
        req_ids = attn_metadata.req_id_per_token[:num_decode_tokens]
        prepared_step = get_prepared_writeback_layer(
            self.prefix,
            attn_metadata,
            self._remote_staging_provider,
            persistent_kv_cache,
        )
        (
            request_ids,
            request_generations,
            prompt_lens,
            seq_lens_cpu,
        ) = (
            prepared_step.request_sequences
            if prepared_step is not None
            else _pad_request_sequences(swa_metadata, num_decodes, self.compress_ratio)
        )

        # Local pass inputs: remote-masked, compacted, and globally resolved
        # by the fused detect launch in _forward_decode.
        local_indices = global_local.view(num_decode_tokens, 1, -1)

        miss_trace = None
        if (
            _MISS_TRACE_ENABLED
            and num_decodes >= _MISS_TRACE_MIN_BS
            and _miss_trace_layer_id(self.prefix) in _MISS_TRACE_LAYERS
        ):
            self._miss_trace_step += 1
            if not self._miss_trace_armed:
                self._miss_trace_armed = True
                _append_miss_trace(
                    {
                        "event": "armed",
                        "layer": self.prefix,
                        "device": topk_indices.device.index,
                    }
                )
            if _MISS_TRACE_STEPS is None or self._miss_trace_step in _MISS_TRACE_STEPS:
                miss_trace = self._collect_miss_trace(
                    split_miss=split_miss,
                    topk_indices=topk_indices,
                    token_to_req=token_to_req,
                    is_valid=is_valid,
                    request_ids=request_ids,
                    request_generations=request_generations,
                    prompt_lens=prompt_lens,
                    seq_lens_cpu=seq_lens_cpu,
                    num_decodes=num_decodes,
                    num_decode_tokens=num_decode_tokens,
                    block_size=block_size,
                )
                miss_trace["local_attn_ms"] = None
                miss_trace["events"] = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )

        # Submit the remote READ before local attention. Completion is a
        # device event: the stream is ordered behind it (wait_stream) before
        # the remote pass is enqueued, while the host-blocking fault read
        # (wait_host) is deferred past that launch — the stream ordering
        # alone protects the reader, and the fault still precedes delivery
        # of the step's output.
        #
        # The previous layer's deferred admission must finish before this
        # fetch claims the staging arena: drain waits for its copies, patches
        # the block table, and releases the arena.
        admission_pipeline = None
        plan_pipeline = None
        admission_plan = None
        async_admission = False
        fast_path = getattr(
            unified_kv_config, "worker_placement_fast_path", False
        ) or getattr(unified_kv_config, "conserve_pool", False)
        if worker_placement and fast_path and not unified_kv_config.conserve_pool:
            from vllm.v1.unified_kv.worker_placement import (
                get_admission_pipeline,
            )

            admission_pipeline = get_admission_pipeline(worker_lru)
        elif (
            worker_placement
            and getattr(unified_kv_config, "worker_placement_fast_path", False)
            and unified_kv_config.conserve_pool
        ):
            session = getattr(self._remote_staging_provider, "_peer_fetch", None)
            if session is not None and getattr(session, "ready", False):
                plan_pipeline = get_conserve_admission_pipeline(worker_lru)
                coordinator_for = getattr(
                    self._remote_staging_provider, "pending_remap_coordinator", None
                )
                native_writeback = (
                    coordinator_for is not None
                    and getattr(coordinator_for(), "_native_writeback_ledger", None)
                    is not None
                )
                if (
                    plan_pipeline is not None
                    and EARLY_INPUTS_READY
                    and not native_writeback
                ):
                    # Include any padded token-to-request write in the reference path.
                    plan_pipeline.mark_inputs_ready(self.prefix)
        if os.environ.get("UNIFIED_KV_DRAIN_DEBUG") == "1":
            print(
                f"ukv-drain {self.prefix}: "
                f"pipeline={'Y' if admission_pipeline is not None else 'N'} "
                f"worker_placement={worker_placement} fast_path={fast_path} "
                f"worker_lru={'Y' if worker_lru is not None else 'N'}",
                flush=True,
            )
        if admission_pipeline is not None:
            # With a double-buffered workspace this layer's fetch claims the
            # partition last used two layers back, so the drain only waits
            # for that older admission, not the previous layer's.
            arena = getattr(self._remote_staging_provider, "arena", None)
            admission_pipeline.drain(getattr(arena, "next_partition", 0))
        if plan_pipeline is not None:
            # Same boundary for the native writeback path: its admissions are
            # armed and left running, and the partition this fetch is about to
            # claim is the only one whose readers must have retired. The arena
            # also refuses to re-own a partition whose event was not released,
            # so this call is what releases it.
            arena = getattr(self._remote_staging_provider, "arena", None)
            plan_pipeline.retire_staging_partition(getattr(arena, "next_partition", 0))
        # The background writeback-copy worker's deferred overwrite may still
        # read a staged source slot; order the main stream after its newest
        # submitted job before this fetch claims (and overwrites) the arena.
        from vllm.v1.unified_kv.writeback_worker import get_bg_copy_worker

        _bg_copy_worker = get_bg_copy_worker()
        if _bg_copy_worker is not None and plan_pipeline is None:
            # Only the partition this fetch is about to claim can be
            # overwritten, and on the native writeback path the
            # retire_staging_partition above is already that partition's wait
            # and release. A still-parked writeback reads some other
            # partition, which this fetch never touches, and the arena fails
            # closed (begin_event raises on an owned partition) rather than
            # handing one out early. On the ledger path this call expands to a
            # host-blocking wait over every tracked task of every layer, which
            # would undo the deferral for all partitions but one.
            _bg_copy_worker.wait_event_on_current_stream()
        # B-0: the fused-segment decision is computed BEFORE the
        # irreversible publish; the post-publish check below only re-verifies
        # that the returned ticket belongs to the captured session (it cannot
        # when the submit fell back to the host-mediated path).
        prefused = self._fused_split_prefused(num_decode_tokens, miss_trace)
        # plan §5.1 hard precondition: a backend-published fetch is only ever
        # consumed through the fused graph's flag spin, so the publish thread
        # serves exactly the prefused layers; everyone else publishes inline.
        backend_publish = prefused and self._backend_publish_ok()
        # With row-masked fetches (copy_mode 9) only the pages admission may
        # install need to be staged whole. Only the conserved plan's native
        # planner admits by the whole-page flags, and the hot planner only
        # ever takes the hot_max_swaps hottest misses; every other admission
        # path copies any miss page, so there each is staged whole.
        hot_max_swaps = getattr(unified_kv_config, "hot_max_swaps", 0)
        if (
            plan_pipeline is not None
            and getattr(unified_kv_config, "eviction_policy", "lru") == "hot"
            and hot_max_swaps > 0
        ):
            full_pages_per_request = hot_max_swaps
        else:
            full_pages_per_request = -1
        submit_kwargs = dict(
            req_ids=req_ids,
            is_valid=is_valid,
            topk_indices=topk_indices,
            is_remote=split_miss.is_remote,
            storage_block_size=block_size,
            request_ids=swa_metadata.unified_kv_request_ids,
            # None lets submit apply its own zero-generation default; a
            # (0,)*len(...) default here would be constructed per layer even
            # when the attribute exists (getattr evaluates its default
            # eagerly).
            request_generations=getattr(
                swa_metadata, "unified_kv_request_generations", None
            ),
            token_request_ids=getattr(
                swa_metadata, "unified_kv_token_request_ids", None
            ),
            token_request_generations=getattr(
                swa_metadata, "unified_kv_token_request_generations", None
            ),
            backend_publish=backend_publish,
            full_pages_per_request=full_pages_per_request,
        )
        if seq_lens_cpu is not None and getattr(
            unified_kv_config, "token_staging", False
        ):
            submit_kwargs["step_row_bound"] = _step_staging_rows_bound(
                seq_lens_cpu,
                num_decode_tokens // max(num_decodes, 1),
                topk_indices.shape[-1],
                block_size,
                self.compress_ratio,
                full_pages_per_request,
            )
        elif seq_lens_cpu is not None:
            # One workspace partition holds any event here (the registry
            # refuses finer staging units), so no staging_units claim.
            submit_kwargs["step_page_bound"] = _step_miss_page_bound(
                seq_lens_cpu,
                num_decode_tokens // max(num_decodes, 1),
                topk_indices.shape[-1],
                block_size,
                self.compress_ratio,
            )
        try:
            prepared = self._remote_staging_provider.submit(**submit_kwargs)
        except TypeError as exc:
            # Keep small unit-test providers and third-party staging adapters
            # source-compatible while the optional per-step metadata fields
            # are rolled out.  The production provider accepts all fields.
            if "unexpected keyword argument" not in str(exc):
                raise
            submit_kwargs.pop("request_generations", None)
            submit_kwargs.pop("token_request_ids", None)
            submit_kwargs.pop("token_request_generations", None)
            submit_kwargs.pop("backend_publish", None)
            submit_kwargs.pop("full_pages_per_request", None)
            submit_kwargs.pop("step_row_bound", None)
            submit_kwargs.pop("step_page_bound", None)
            # A provider that predates the field cannot publish on the
            # backend thread anyway; drop the P-domain intent with it.
            backend_publish = False
            prepared = self._remote_staging_provider.submit(**submit_kwargs)
        except PeerFetchUnavailable as exc:
            # Strict mode (session READY): an eligibility failure aborts the
            # step through the TP fault consensus instead of silently
            # degrading to the host path. Leave `output` untouched — the
            # step is discarded; later layers skip via the fault flag.
            logger.error(
                "Unified KV peer fetch ineligible on %s after READY: %s",
                self.prefix,
                exc,
            )
            get_forward_context().additional_kwargs[UKV_PEER_FETCH_FAULT_CTX_KEY] = (
                UKV_FAULT_HOST_INELIGIBLE,
                0,
            )
            return
        try:
            page_fetch_epoch_map = getattr(prepared, "page_fetch_epoch_map", None)
            if page_fetch_epoch_map is None:
                page_fetch_epoch_map = {}

            # Only ordinary admission owns automatic copy/patch/commit.
            async_admission = (
                admission_pipeline is not None
                and persistent_kv_cache is not None
                and getattr(prepared, "compact_slots", False)
            )
            plan_only = (
                plan_pipeline is not None
                and persistent_kv_cache is not None
                and getattr(prepared, "compact_slots", False)
            )
            if async_admission or plan_only:
                bt_cpu = getattr(attn_metadata, "unified_kv_block_table_cpu", None)
                bt_gpu = getattr(attn_metadata, "unified_kv_block_table_gpu", None)
                bt_row_lens = getattr(
                    attn_metadata, "unified_kv_block_table_row_lens", None
                )
                row_index_map = getattr(attn_metadata, "unified_kv_row_index_map", None)
                mirror_requests = getattr(
                    attn_metadata, "unified_kv_mirror_requests", None
                )
                if (
                    bt_cpu is None
                    or (async_admission and bt_gpu is None)
                    or bt_row_lens is None
                    or row_index_map is None
                    or mirror_requests is None
                ):
                    raise RuntimeError(
                        "Unified KV async admission requires block table tensors, "
                        "row lengths, row index map, and the request dict."
                    )
                if _BT_PROBE_ENABLED:
                    _key = (self.prefix, worker_group_idx)
                    if _key not in _BT_PROBE_SEEN:
                        _BT_PROBE_SEEN.add(_key)
                        _BT_PROBE_PTRS.add(bt_cpu.data_ptr())
                        gpu_ptr = bt_gpu.data_ptr() if bt_gpu is not None else 0
                        print(
                            f"ukv-btprobe layer={self.prefix} "
                            f"group={worker_group_idx} "
                            f"cpu_ptr={bt_cpu.data_ptr():#x} "
                            f"gpu_ptr={gpu_ptr:#x} "
                            f"| layers={len(_BT_PROBE_SEEN)} "
                            f"distinct_cpu_tables={len(_BT_PROBE_PTRS)}",
                            flush=True,
                        )
                admission_kwargs = dict(
                    prepared=prepared,
                    page_ids=split_miss.page_ids,
                    remote_pages=split_miss.remote_pages,
                    token_to_req=token_to_req,
                    is_valid=is_valid,
                    layer_name=self.prefix,
                    group_idx=worker_group_idx,
                    num_requests=num_decodes,
                    request_ids=request_ids,
                    request_generations=request_generations,
                    prompt_lens=prompt_lens,
                    access_steps=(
                        seq_lens_cpu
                        if seq_lens_cpu is not None
                        else swa_metadata.seq_lens[:num_decodes].tolist()
                    ),
                    tokens_per_page=block_size,
                    block_table_cpu=bt_cpu,
                    block_table_row_lens=bt_row_lens,
                    row_index_map=row_index_map,
                )
                if plan_only:
                    pending = self._remote_staging_provider.pending_remap_coordinator()
                    if pending is None:
                        raise RuntimeError(
                            "conserved plan requires pending coordinator"
                        )
                    if getattr(pending, "_native_writeback_ledger", None) is not None:
                        # The native path derives both pin sets itself: the
                        # ledger scans its in-flight tasks and submit_writeback
                        # reads the warm set. Collecting them here cost a whole
                        # cross-language ledger snapshot per layer for a value
                        # this branch never passes on.
                        admission_plan = plan_pipeline.submit_writeback(
                            **admission_kwargs,
                            provider=self._remote_staging_provider,
                            writeback_worker=_bg_copy_worker,
                            metadata=attn_metadata,
                            persistent_kv_cache=persistent_kv_cache,
                            prepared_step=prepared_step,
                        )
                    else:
                        from vllm.v1.unified_kv.warm_pins import warm_pin_keys

                        admission_plan = plan_pipeline.submit_plan(
                            **admission_kwargs,
                            pending_remap_keys=set(pending.pinned_page_keys)
                            | warm_pin_keys(
                                layer_name=self.prefix, group_idx=worker_group_idx
                            ),
                        )
                else:
                    admission_pipeline.submit(
                        **admission_kwargs,
                        provider=self._remote_staging_provider,
                        persistent_kv_cache=persistent_kv_cache,
                        staging_slot_base=getattr(prepared, "staging_slot_base", 0),
                        staging_partition=getattr(prepared, "staging_partition", 0),
                        block_table_gpu=bt_gpu,
                        mirror_requests=mirror_requests,
                    )
            if miss_trace is not None:
                miss_trace["events"][0].record(torch.cuda.current_stream())

            # Include fused setup in the prepared owner's exception scope.
            fused_ticket = getattr(prepared, "ticket", None)
            fused = (
                prefused
                and getattr(fused_ticket, "session", None) is self._fused_session
                and getattr(fused_ticket, "supports_in_graph_wait", False)
            )
            _log_fused_split_default_path(
                self, fused, fused_ticket, miss_trace, num_decode_tokens
            )
            if fused:
                # Replay (or first eager run) of the fused segment: the
                # in-graph spin node orders the remote pass behind the fetch,
                # and the tail memcpy node queues the pinned control snapshot
                # the fault read below consumes. Every input is a persistent
                # buffer (detect workspace, provider index buffers, the outer
                # graph's q/output slots), so the replay needs no staging
                # copies: addresses are verified per replay and a moved
                # buffer falls back to this eager call.
                zero_slice, swa_slice = self._fused_scratch_slices_for(
                    num_decode_tokens, q.device
                )
                self._fused_split_graph.run(
                    num_decode_tokens,
                    [
                        local_indices,
                        local_lens,
                        q,
                        swa_metadata.decode_swa_lens,
                        swa_metadata.decode_swa_indices,
                        kv_cache,
                        swa_cache,
                        prepared.remote_indices.view(num_decode_tokens, 1, -1),
                        prepared.remote_lens,
                        zero_slice,
                        swa_slice,
                        prepared.staging_cache,
                        output,
                    ],
                    self._fused_split_fn,
                    staged=_FUSED_STAGED,
                )
                fused_ticket.mark_ordered_in_graph()
                fused_ticket.arm_snapshot()
            else:
                local_out = _local_out_buf(
                    q.device, q.shape[2], q.dtype, num_decode_tokens
                )[:num_decode_tokens]
                if self._local_head_graph is None:
                    from vllm.models.deepseek_v4.common.eager_graph import (
                        EagerSegmentGraph,
                    )

                    self._local_head_graph = EagerSegmentGraph(
                        f"ukv-local-head:{self.prefix}"
                    )
                local_lse = self._local_head_graph.run(
                    num_decode_tokens,
                    [
                        local_indices,
                        local_lens,
                        q,
                        swa_metadata.decode_swa_lens,
                        swa_metadata.decode_swa_indices,
                        kv_cache,
                        swa_cache,
                    ],
                    self._local_head,
                    staged=[True, True, True, False, False, False, False],
                )
                if miss_trace is not None:
                    start_ev, end_ev = miss_trace.pop("events")
                    end_ev.record(torch.cuda.current_stream())
                    end_ev.synchronize()
                    miss_trace["local_attn_ms"] = start_ev.elapsed_time(end_ev)
                    _append_miss_trace(miss_trace)
                # Order the stream behind the fetch before enqueueing the
                # remote pass. The host-blocking fault observation and
                # residency bookkeeping are deferred to wait_host below,
                # past the launch: a faulted fetch surfaces after the remote
                # pass — still inside this try — and the doomed step's output
                # is discarded anyway.
                wait_stream = getattr(
                    self._remote_staging_provider, "wait_stream", None
                )
                if wait_stream is not None:
                    wait_stream(prepared)
                else:
                    self._remote_staging_provider.wait(prepared)

                # Remote pass + merge + output write as one captured segment.
                # Fresh per-call tensors (local results, the provider's staging
                # indices) are staged through persistent buffers; everything
                # else is verified stable by address. Buckets never seen during
                # the startup capture phase run eagerly.
                if self._remote_tail_graph is None:
                    from vllm.models.deepseek_v4.common.eager_graph import (
                        EagerSegmentGraph,
                    )

                    self._remote_tail_graph = EagerSegmentGraph(
                        f"ukv-remote-tail:{self.prefix}"
                    )
                zero_lens, swa_indices, out_buf = self._remote_tail_scratch_for(
                    q.device
                )
                if _REMOTE_TAIL_GRAPH_MODE == "merge":
                    # Bisect mode: remote pass eager, only merge+copy captured.
                    if _REMOTE_TAIL_SINGLE_CACHE:
                        remote_out, remote_lse = flash_mla_with_kvcache(
                            q=q,
                            k_cache=prepared.staging_cache.unsqueeze(-2),
                            block_table=None,
                            head_dim_v=512,
                            tile_scheduler_metadata=get_mla_metadata()[0],
                            cache_seqlens=None,
                            is_fp8_kvcache=True,
                            indices=prepared.remote_indices,
                            topk_length=prepared.remote_lens,
                            softmax_scale=self.scale,
                            attn_sink=None,
                        )
                    else:
                        remote_out, remote_lse = flash_mla_with_kvcache(
                            q=q,
                            k_cache=swa_cache,
                            block_table=None,
                            head_dim_v=512,
                            tile_scheduler_metadata=get_mla_metadata()[0],
                            cache_seqlens=None,
                            is_fp8_kvcache=True,
                            indices=swa_indices[:num_decode_tokens],
                            topk_length=zero_lens[:num_decode_tokens],
                            softmax_scale=self.scale,
                            attn_sink=None,
                            extra_k_cache=prepared.staging_cache.unsqueeze(-2),
                            extra_indices_in_kvcache=prepared.remote_indices,
                            extra_topk_length=prepared.remote_lens,
                        )
                    self._remote_tail_graph.run(
                        num_decode_tokens,
                        [
                            local_out,
                            local_lse,
                            remote_out,
                            remote_lse,
                            out_buf[:num_decode_tokens],
                        ],
                        lambda lo, ll, ro, rl, ob: self._remote_tail(
                            lo, ll, None, None, None, None, None, None, None, ob, ro, rl
                        ),
                        staged=[True, True, True, True, False],
                    )
                    output.copy_(out_buf[:num_decode_tokens])
                elif _REMOTE_TAIL_GRAPH_MODE == "0":
                    # Kill switch: run the tail eagerly, writing output directly.
                    self._remote_tail(
                        local_out,
                        local_lse,
                        prepared.remote_indices,
                        prepared.remote_lens,
                        q,
                        zero_lens[:num_decode_tokens],
                        swa_indices[:num_decode_tokens],
                        prepared.staging_cache,
                        swa_cache,
                        output,
                    )
                elif num_decode_tokens > zero_lens.shape[0]:
                    # Beyond the capture cap the grapher stays eager anyway;
                    # write the caller's output directly instead of the buffer.
                    # The scratch is cap-sized, so slicing it would clamp and
                    # mismatch q; the eager path can use the builder's real
                    # SWA index buffer instead (its contents are never read:
                    # topk_length is all zeros) plus an exact-size zero lens.
                    self._remote_tail(
                        local_out,
                        local_lse,
                        prepared.remote_indices,
                        prepared.remote_lens,
                        q,
                        torch.zeros(
                            num_decode_tokens, dtype=torch.int32, device=q.device
                        ),
                        swa_metadata.decode_swa_indices[:num_decode_tokens],
                        prepared.staging_cache,
                        swa_cache,
                        output,
                    )
                    # fall through to admission below
                else:
                    self._remote_tail_graph.run(
                        num_decode_tokens,
                        [
                            local_out,
                            local_lse,
                            prepared.remote_indices,
                            prepared.remote_lens,
                            q,
                            zero_lens[:num_decode_tokens],
                            swa_indices[:num_decode_tokens],
                            prepared.staging_cache,
                            swa_cache,
                            out_buf[:num_decode_tokens],
                        ],
                        self._remote_tail,
                        staged=[
                            False,
                            True,
                            True,
                            True,
                            True,
                            False,
                            False,
                            False,
                            False,
                            False,
                        ],
                    )
                    output.copy_(out_buf[:num_decode_tokens])

            # Buffer the tokens this step still had to fetch. Stream-ordered
            # after the remote pass (the staged bytes have landed) and before
            # the consumed edge that lets the staging partition be reused.
            fill_stream, fill_deferred = None, False
            if get_token_buffer() is not None:
                fill_stream, fill_deferred = self._fill_token_buffer(
                    topk_indices=topk_indices,
                    split_miss=split_miss,
                    prepared=prepared,
                    attn_metadata=attn_metadata,
                    swa_metadata=swa_metadata,
                    num_decodes=num_decodes,
                    num_decode_tokens=num_decode_tokens,
                    is_valid=is_valid,
                    persistent_kv_cache=persistent_kv_cache,
                    block_size=block_size,
                    # The admission worker blocks on the consumed edge.
                    allow_defer=not async_admission,
                )
            fill_pending = fill_stream is not None or fill_deferred

            # Host half of the wait, deferred past the remote-pass launch:
            # observe terminal faults and install the STAGED residency state
            # before any admission/release below. The D2H read completes only
            # after the fetch, so the consumer kernels queued above are never
            # gated on it.
            # Every published fetch needs a consumed edge, including
            # conservation, whose planner never waits for this event. A
            # forked fill is a staging consumer too; its stream already
            # trails the remote pass, so the edge is recorded there. A
            # deferred fill records it when it is launched.
            if getattr(prepared, "consumed_event", None) is not None and not (
                fill_deferred
            ):
                if async_admission:
                    if fill_stream is None:
                        admission_pipeline.signal_consumed(prepared)
                    else:
                        with torch.cuda.stream(fill_stream):
                            admission_pipeline.signal_consumed(prepared)
                else:
                    prepared.consumed_event.record(
                        fill_stream or torch.cuda.current_stream()
                    )
            wait_host = getattr(self._remote_staging_provider, "wait_host", None)
            if wait_host is not None:
                wait_host(prepared)
            else:
                self._remote_staging_provider.wait(prepared)

            # Admission is ordered after attention consumed the staging bytes.
            if worker_placement:
                if getattr(unified_kv_config, "worker_placement_fast_path", False):
                    if async_admission:
                        # The worker thread owns grouping, planning, copies,
                        # and commit; the block-table patch and arena release
                        # happen at the next drain point. Consuming kernels
                        # were already signaled above, so its copies may run.
                        return
                    self._admit_worker_pages_fast(
                        prepared=prepared,
                        persistent_kv_cache=persistent_kv_cache,
                        swa_metadata=swa_metadata,
                        attn_metadata=attn_metadata,
                        split_miss=split_miss,
                        num_decodes=num_decodes,
                        block_size=block_size,
                        token_to_req=token_to_req,
                        is_valid=is_valid,
                        worker_lru=worker_lru,
                        worker_row=worker_row,
                        worker_patch=worker_patch,
                        worker_group_idx=worker_group_idx,
                        admission_plan=admission_plan,
                    )
                    if getattr(prepared, "admission_plan_discard", None) is None:
                        # A deferred native writeback still reads this staging
                        # partition; its retirement releases the space at the
                        # boundary that reuses it.
                        if fill_pending:
                            get_token_buffer().drain_fill()
                        self._remote_staging_provider.release_after_current_stream(
                            prepared
                        )
                    return
                for req_idx in range(num_decodes):
                    request_id = request_ids[req_idx]
                    if request_id is None:
                        continue
                    generation = (
                        request_generations[req_idx]
                        if request_generations is not None
                        else 0
                    )
                    selected = split_miss.page_ids[token_to_req == req_idx].reshape(-1)
                    page_tokens = Counter(
                        int(page) for page in selected.tolist() if int(page) >= 0
                    )
                    selected_pages = sorted(page_tokens)
                    miss_pages = split_miss.remote_pages[
                        token_to_req == req_idx
                    ].reshape(-1)
                    miss_pages = sorted(
                        {int(page) for page in miss_pages.tolist() if int(page) >= 0}
                    )
                    prompt_len = (
                        prompt_lens[req_idx]
                        if prompt_lens is not None
                        else len(worker_row(request_id, generation, worker_group_idx))
                        * block_size
                    )
                    worker_lru.sync_row(
                        request_id=request_id,
                        request_generation=generation,
                        layer_name=self.prefix,
                        group_idx=worker_group_idx,
                        block_row=worker_row(request_id, generation, worker_group_idx),
                        prompt_len=int(prompt_len),
                        tokens_per_page=block_size,
                        access_step=(
                            int(seq_lens_cpu[req_idx])
                            if seq_lens_cpu is not None
                            else int(swa_metadata.seq_lens[req_idx].item())
                        ),
                    )
                    worker_lru.touch(
                        request_id=request_id,
                        request_generation=generation,
                        layer_name=self.prefix,
                        group_idx=worker_group_idx,
                        logical_page_ids=selected_pages,
                        access_step=(
                            int(seq_lens_cpu[req_idx])
                            if seq_lens_cpu is not None
                            else int(swa_metadata.seq_lens[req_idx].item())
                        ),
                    )
                    remaps, _ = worker_lru.plan(
                        request_id=request_id,
                        request_generation=generation,
                        layer_name=self.prefix,
                        group_idx=worker_group_idx,
                        miss_page_ids=miss_pages,
                        selected_page_ids=selected_pages,
                        access_step=(
                            int(seq_lens_cpu[req_idx])
                            if seq_lens_cpu is not None
                            else int(swa_metadata.seq_lens[req_idx].item())
                        ),
                        **(
                            {
                                "selected_token_counts": [
                                    page_tokens[page] for page in selected_pages
                                ]
                            }
                            if getattr(worker_lru, "wants_token_counts", bool)()
                            else {}
                        ),
                    )
                    for remap in remaps:
                        page_key = next(
                            (
                                key
                                for key, _ in self._resolve_page_slots(prepared)
                                if key.request_id == remap.request_id
                                and key.logical_page_id == remap.logical_page_id
                            ),
                            None,
                        )
                        if page_key is None:
                            continue
                        self._remote_staging_provider.copy_staged_page_to_persistent(
                            prepared,
                            persistent_kv_cache,
                            remap.target_block_id,
                            page_key=page_key,
                        )
                        worker_patch(remap)
                    worker_lru.commit(
                        remaps,
                        access_step=(
                            int(seq_lens_cpu[req_idx])
                            if seq_lens_cpu is not None
                            else int(swa_metadata.seq_lens[req_idx].item())
                        ),
                    )
                if fill_pending:
                    get_token_buffer().drain_fill()
                self._remote_staging_provider.release_after_current_stream(prepared)
                return

            # Pages without a command become cross-step candidates; retention is
            # established before the stream fence below.
            reused_retained = set(getattr(prepared, "reused_retained_page_keys", ()))
            fresh_page_keys = []
            retain_page_keys = []
            actionable_page_keys = [
                page_key
                for page_key, _ in self._resolve_page_slots(prepared)
                if page_key not in reused_retained
            ]
            identities = [
                (
                    page_key.request_id,
                    page_key.namespace_id,
                    page_key.request_generation,
                    self.prefix,
                    page_key.logical_page_id,
                    page_fetch_epoch_map.get(page_key, prepared.fetch_epoch),
                )
                for page_key in actionable_page_keys
            ]
            commands = (
                DeepseekV4FlashMLAAttention._lookup_admission_commands(self, identities)
                if persistent_kv_cache is not None
                else (None,) * len(identities)
            )
            for page_key, command in zip(actionable_page_keys, commands, strict=True):
                if page_key in reused_retained:
                    continue
                fresh_page_keys.append(page_key)
                if command is None:
                    retain_page_keys.append(page_key)
                    continue

                # This call runs on the current CUDA stream, after remote
                # attention has consumed the staging bytes.
                if command.victim_logical_page_id is None:
                    self._remote_staging_provider.copy_staged_page_to_persistent(
                        prepared,
                        persistent_kv_cache,
                        command.target_block_id,
                        page_key=page_key,
                    )
                else:
                    self._remote_staging_provider.copy_replacement_page_to_persistent(
                        prepared,
                        persistent_kv_cache,
                        command.target_block_id,
                        page_key=page_key,
                        command=command,
                    )
                self._record_install_result(command)

            if retain_page_keys:
                candidate_batch_enabled = (
                    getattr(
                        self._remote_staging_provider,
                        "_candidate_batch_sink",
                        None,
                    )
                    is not None
                )
                if not candidate_batch_enabled:
                    for page_key in retain_page_keys:
                        retained = self._remote_staging_provider.retain(
                            prepared, page_key=page_key
                        )
                        if retained:
                            self._emit_staged_candidate(prepared, page_key)
                else:
                    retain_pages = self._remote_staging_provider.retain_pages
                    retained = retain_pages(
                        prepared,
                        page_keys=retain_page_keys,
                    )
                    retained_keys = {key for key, _ in retained}
                    emit_many = self._remote_staging_provider.record_staged_candidates
                    emit_many(
                        prepared,
                        [key for key in retain_page_keys if key in retained_keys],
                    )

            self._consume_retained_admissions(
                persistent_kv_cache,
                exclude_keys=frozenset(
                    (key.request_id, key.logical_page_id) for key in fresh_page_keys
                ),
            )
            if fill_pending:
                get_token_buffer().drain_fill()
            self._remote_staging_provider.release_after_current_stream(prepared)
        except PeerFetchFault as fault:
            # A peer-fetch fault is terminal (no fallback), but raising here
            # would skip this rank's remaining collectives for the layer
            # (e.g. the o_proj all-reduce) while sibling TP ranks that didn't
            # fault proceed into them, deadlocking on NCCL. Defer the abort:
            # record it and return normally so every rank stays in lockstep;
            # gpu_model_runner checks this after the full forward pass and
            # raises on every rank together.
            # This must precede every release-finally: failure to retire native
            # reads retains the prepared guard and forbids arena recycling.
            plan_discard = getattr(prepared, "admission_plan_discard", None)
            if plan_discard is not None:
                plan_discard()
            try:
                if async_admission:
                    # Unblock the worker thread; its result is discarded with
                    # the doomed step, and the abort below releases the arena.
                    admission_pipeline.discard()
            finally:
                # The abort must run even when discard rethrows a worker
                # error: a skipped abort leaves the partition owned and the
                # next step's begin_event fails closed with "already owned".
                if unified_kv_config.conserve_pool and _bg_copy_worker is not None:
                    # A partial accept may have queued jobs not yet on the GPU.
                    _bg_copy_worker.drain()
                torch.accelerator.synchronize()
                self._remote_staging_provider.abort(prepared)
            get_forward_context().additional_kwargs[UKV_PEER_FETCH_FAULT_CTX_KEY] = (
                fault.fault_code,
                fault.fault_detail,
            )
        except BaseException:
            # Retirement failure must never enter the arena-release finally.
            plan_discard = getattr(prepared, "admission_plan_discard", None)
            if plan_discard is not None:
                plan_discard()
            try:
                if async_admission:
                    admission_pipeline.discard()
            finally:
                if unified_kv_config.conserve_pool and _bg_copy_worker is not None:
                    _bg_copy_worker.drain()
                torch.accelerator.synchronize()
                self._remote_staging_provider.abort(prepared)
            raise

    def _admit_worker_pages_fast(
        self,
        *,
        prepared,
        persistent_kv_cache: torch.Tensor | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata,
        split_miss,
        num_decodes: int,
        block_size: int,
        token_to_req: torch.Tensor,
        is_valid: torch.Tensor,
        worker_lru,
        worker_row,
        worker_patch,
        worker_group_idx: int,
        admission_plan=None,
    ) -> None:
        """Batched worker-placement admission for one split-attention layer.

        Thin adapter over ``admit_worker_pages``: materializes the per-request
        access steps in one transfer and defers staged-page identity
        resolution until a remap actually needs it.
        """
        provider = self._remote_staging_provider
        coordinator = getattr(provider, "pending_remap_coordinator", lambda: None)()
        if getattr(coordinator, "_native_writeback_ledger", None) is not None:
            if admission_plan is None:
                if prepared.compact_slots:
                    raise RuntimeError(
                        "compact native writeback was not registered early"
                    )
                from vllm.v1.unified_kv.writeback_worker import get_bg_copy_worker

                pipeline = get_conserve_admission_pipeline(worker_lru)
                if pipeline is None:
                    raise RuntimeError(
                        "native writeback requires its admission pipeline"
                    )
                ids, generations, prompts, seq_lens = _pad_request_sequences(
                    swa_metadata,
                    num_decodes,
                )
                if prompts is not None:
                    prompts = tuple(
                        (int(p) + self.compress_ratio - 1) // self.compress_ratio
                        for p in prompts
                    )
                admission_plan = pipeline.submit_writeback(
                    prepared=prepared,
                    provider=provider,
                    writeback_worker=get_bg_copy_worker(),
                    metadata=attn_metadata,
                    persistent_kv_cache=persistent_kv_cache,
                    page_ids=split_miss.page_ids,
                    remote_pages=split_miss.remote_pages,
                    token_to_req=token_to_req,
                    is_valid=is_valid,
                    layer_name=self.prefix,
                    group_idx=worker_group_idx,
                    num_requests=num_decodes,
                    request_ids=ids,
                    request_generations=generations,
                    prompt_lens=prompts,
                    access_steps=(
                        list(seq_lens)
                        if seq_lens is not None
                        else swa_metadata.seq_lens[:num_decodes].tolist()
                    ),
                    tokens_per_page=block_size,
                    block_table_cpu=attn_metadata.unified_kv_block_table_cpu,
                    block_table_row_lens=attn_metadata.unified_kv_block_table_row_lens,
                    row_index_map=attn_metadata.unified_kv_row_index_map,
                )
            if not getattr(admission_plan, "is_native_writeback", False):
                raise RuntimeError("native writeback cannot accept a reference plan")
            # S4 keeps a conservative local retirement and replay barrier.
            admission_plan.arm()
            return

        worker_patch_native = getattr(
            attn_metadata, "unified_kv_worker_patch_native", None
        )

        def resolve_page_keys():
            mapping: dict[tuple[str, int], object] = {}
            for key, _ in self._resolve_page_slots(prepared):
                # First match wins, matching the previous linear scan.
                mapping.setdefault((key.request_id, key.logical_page_id), key)
            return mapping

        def resolve_page_slot_map():
            # (request, page) -> arena slot, for writeback reservations on the
            # host-mediated fetch path (no compact position arithmetic there).
            mapping: dict[tuple[str, int], int] = {}
            for key, slot in self._resolve_page_slots(prepared):
                mapping.setdefault((key.request_id, key.logical_page_id), slot)
            return mapping

        def copy_staged_page(page_key, target_block_id) -> None:
            self._remote_staging_provider.copy_staged_page_to_persistent(
                prepared,
                persistent_kv_cache,
                target_block_id,
                page_key=page_key,
            )

        # The compact peer-fetch layout stages position i into partition slot
        # i with the page list CSR-dense over the batch, so admission
        # resolves remaps to slots arithmetically and copies the whole layer
        # in one pass; neither the page-slot table nor the page-key map is
        # ever materialized on this path.
        compact_slot_copy = None
        if getattr(prepared, "compact_slots", False) and (
            persistent_kv_cache is not None
        ):
            provider = self._remote_staging_provider

            def compact_slot_copy(source_slots, target_block_ids) -> None:
                provider.copy_staging_slots_to_persistent(
                    prepared,
                    persistent_kv_cache,
                    source_slots,
                    target_block_ids,
                )

        pending_handler = None
        pending = getattr(
            self._remote_staging_provider, "pending_remap_coordinator", lambda: None
        )()
        if (
            pending is None
            and get_unified_kv_config().conserve_pool
            and not getattr(self, "_missing_coordinator_warned", False)
        ):
            self._missing_coordinator_warned = True
            cfg = get_unified_kv_config()
            logger.warning(
                "UKV conserve admission WITHOUT pending coordinator: "
                "layer=%s provider=%s conserve=%s placement=%s "
                "fast_path=%s — evictions will bypass writeback!",
                self.prefix,
                type(self._remote_staging_provider).__name__,
                cfg.conserve_pool,
                cfg.page_placement,
                getattr(cfg, "worker_placement_fast_path", None),
            )
        if pending is not None:
            session = getattr(self._remote_staging_provider, "_peer_fetch", None)
            if session is None:
                raise RuntimeError("conserved admission requires peer-fetch session")
            source_cache = prepared.staging_cache
            from vllm.v1.unified_kv.writeback_worker import get_bg_copy_worker

            bg_worker = get_bg_copy_worker()
            native_writeback = getattr(
                bg_worker, "is_native", False
            ) and bg_worker.supports(worker_lru, persistent_kv_cache)
            # One writeback batch per layer admission: the slot is the
            # layer's own descriptor slot, entries/thunks/keys accumulate
            # per remap, and pending_flush publishes them together. The
            # layer index resolves lazily on the first remap — the session's
            # negotiated table can be empty during the pre-READY warmup, and
            # a light warmup produces no remaps at all.
            batch = {
                "layer": None,
                "slot": None,
                "seq": None,
                "entries": [],
                "thunks": [],
                "keys": [],
                "flips": [],
                "source_slots": [],
            }

            def pending_handler(remap, source_slot, access_step):
                # Batched per-layer writeback: this layer's admission round
                # accumulates remaps into ONE descriptor (one slot, one
                # writeback_seq, up to entries_per_desc entries), published
                # by pending_flush() after the planner loop. One descriptor
                # per layer per step is exactly the per-layer barrier's
                # in-flight bound.
                if admission_plan is not None:
                    admission_plan.validate_remap(remap)
                request_id = remap.request_id
                producer_id = self._remote_staging_provider.peer_fetch_request_id(
                    request_id
                )
                if batch["layer"] is None:
                    batch["layer"] = session.layer_index(self.prefix)
                if batch["slot"] is None:
                    reserved = session.reserve_writeback_descriptor(batch["layer"])
                    if reserved is None:
                        # Slot occupancy loses this admission opportunity:
                        # the remap stays transient, B_D keeps Y, and no
                        # writeback is generated. Never an error.
                        return False
                    batch["slot"], batch["seq"] = reserved
                if len(batch["entries"]) >= session.writeback_entries_per_desc:
                    # This round's descriptor is full; the remap stays
                    # transient and retries at the next admission.
                    return False
                descriptor_slot, writeback_seq = batch["slot"], batch["seq"]
                key = PendingRemapKey(
                    request_id=request_id,
                    request_generation=remap.request_generation,
                    layer_name=self.prefix,
                    group_idx=worker_group_idx,
                    incoming_page_id=remap.logical_page_id,
                    victim_page_id=remap.victim_logical_page_id,
                    target_block_id=remap.target_block_id,
                )
                item = pending.reserve(
                    key,
                    required_fetch_seq=int(prepared.fetch_seq or 0),
                    writeback_seq=writeback_seq,
                )
                if item is None:
                    if not batch["entries"]:
                        session.cancel_writeback_descriptor(
                            descriptor_slot, writeback_seq
                        )
                        batch["slot"] = None
                    return False
                try:
                    # Compact slots are relative; noncompact slots are absolute.
                    if compact_slot_copy is not None:
                        source_slot += prepared.staging_slot_base
                    if native_writeback:
                        pending.bind_native_source(
                            key,
                            source_cache=source_cache,
                            source_slot=source_slot,
                            persistent_cache=persistent_kv_cache,
                        )
                    else:
                        backup_victim, overwrite_victim = pending.bind_pending_source(
                            key,
                            source_cache=source_cache,
                            source_slot=source_slot,
                            persistent_cache=persistent_kv_cache,
                        )
                except Exception:
                    # No copy thunk escaped, so this reservation can retire now.
                    # The finally flush still publishes earlier accepted entries.
                    pending.complete(key, success=False)
                    raise
                batch["entries"].append(
                    (
                        producer_id,
                        remap.request_generation,
                        remap.victim_logical_page_id,
                        remap.logical_page_id,
                        item.scratch_slot,
                    )
                )
                if not native_writeback:
                    batch["thunks"].append((backup_victim, overwrite_victim))
                batch["source_slots"].append(source_slot)
                batch["keys"].append(key)
                # The D-side flip is applied at publish time (see
                # publish_job): decode updates its own block table without
                # waiting for the producer's completion.
                batch["flips"].append((remap, access_step))
                return True

            def pending_flush() -> None:
                """Publish the layer's accumulated writeback batch."""
                if batch["slot"] is None:
                    return
                slot, seq = batch["slot"], batch["seq"]
                entries = tuple(batch["entries"])
                keys = tuple(batch["keys"])
                thunks = list(batch["thunks"])
                flips = tuple(batch["flips"])
                # Captured on the main thread: the D-side flips enqueue their
                # GPU writes on the forward stream so they stay stream-ordered
                # ahead of every later reader, exactly like an inline patch.
                flip_stream = (
                    torch.cuda.current_stream() if torch.cuda.is_available() else None
                )
                batch["slot"] = None
                batch["flips"] = []
                if not entries:
                    session.cancel_writeback_descriptor(slot, seq)
                    return
                self._remote_staging_provider.register_pending_descriptor(
                    slot,
                    seq,
                    keys,
                )

                if native_writeback:
                    bg_worker.submit_batch(
                        session=session,
                        coordinator=pending,
                        keys=keys,
                        remaps=[remap for remap, _ in flips],
                        access_steps=[step for _, step in flips],
                        source_slots=batch["source_slots"],
                        source_cache=source_cache,
                        persistent_cache=persistent_kv_cache,
                        metadata=attn_metadata,
                        descriptor_slot=slot,
                        layer_index=batch["layer"],
                        required_fetch_seq=int(prepared.fetch_seq or 0),
                        writeback_seq=seq,
                        entries=entries,
                        worker_lru=worker_lru,
                    )
                    return

                def publish_job() -> None:
                    # Runs either inline or on the background copy worker's
                    # stream: each remap's backup before its overwrite (same
                    # block). The D-side flips follow the overwrite and land
                    # ahead of the publish: decode updates its own block
                    # table without waiting for the producer, and a flip
                    # failure leaves the descriptor unpublished so the
                    # per-layer barrier drain times out into the terminal
                    # fault instead of silently continuing.
                    for backup_victim, overwrite_victim in thunks:
                        backup_victim()
                        overwrite_victim()
                    if flips:
                        by_step: dict[int, list] = {}
                        for flip_remap, flip_access_step in flips:
                            by_step.setdefault(flip_access_step, []).append(flip_remap)
                        if worker_patch_native is not None:
                            # Native path: the mirror update plus the
                            # persistent-table writes run inside the runner
                            # closure; GPU writes land on the forward stream.
                            worker_patch_native(
                                [flip_remap for flip_remap, _ in flips],
                                flip_stream.cuda_stream
                                if flip_stream is not None
                                else 0,
                            )
                        elif flip_stream is not None:
                            with torch.cuda.stream(flip_stream):
                                for flip_remap, _ in flips:
                                    worker_patch(flip_remap)
                        else:
                            for flip_remap, _ in flips:
                                worker_patch(flip_remap)
                        for access_step, remaps in by_step.items():
                            worker_lru.commit(tuple(remaps), access_step=access_step)
                    publish_archive_swaps(keys, seq)
                    session.publish_reserved_writeback(
                        descriptor_slot=slot,
                        layer_index=batch["layer"],
                        required_fetch_seq=int(prepared.fetch_seq or 0),
                        writeback_seq=seq,
                        entries=entries,
                    )
                    import os as _os

                    _wb_trace = _os.environ.get("UNIFIED_KV_WB_TRACE")
                    if _wb_trace:
                        import json as _json
                        import time as _time

                        with open(_wb_trace, "a", encoding="utf-8") as _out:
                            for entry, key in zip(entries, keys, strict=True):
                                _out.write(
                                    _json.dumps(
                                        {
                                            "ts": _time.time(),
                                            "kind": "publish",
                                            "pid": _os.getpid(),
                                            "layer": self.prefix,
                                            "slot": slot,
                                            "seq": seq,
                                            "req": key.request_id,
                                            "producer_id": entry[0],
                                            "gen": entry[1],
                                            "victim": entry[2],
                                            "incoming": entry[3],
                                        },
                                        separators=(",", ":"),
                                    )
                                    + "\n"
                                )
                        if _wb_trace and flips:
                            # kind=commit now marks the D-side flip at
                            # publish time, not the producer-completion
                            # confirm.
                            with open(_wb_trace, "a", encoding="utf-8") as _out:
                                for key in keys:
                                    _out.write(
                                        _json.dumps(
                                            {
                                                "ts": _time.time(),
                                                "kind": "commit",
                                                "pid": _os.getpid(),
                                                "layer": self.prefix,
                                                "slot": slot,
                                                "seq": seq,
                                                "req": key.request_id,
                                                "gen": key.request_generation,
                                                "victim": key.victim_page_id,
                                                "incoming": key.incoming_page_id,
                                                "target": key.target_block_id,
                                            },
                                            separators=(",", ":"),
                                        )
                                        + "\n"
                                    )

                if bg_worker is not None and not getattr(bg_worker, "is_native", False):
                    # Reference executor used by CPU/control-plane tests.
                    # The victim->scratch copies and the publish leave the
                    # decode main thread; the per-layer barrier (drain)
                    # rejoins them before this layer runs again.
                    bg_worker.submit(publish_job)
                else:
                    publish_job()

        if admission_plan is not None:
            if pending_handler is None or compact_slot_copy is None:
                raise RuntimeError(
                    "plan-only acceptance requires conserved compact fetch"
                )
            try:
                results = admission_plan.wait()
                admission_plan.validate_results(
                    results,
                    requests=attn_metadata.unified_kv_mirror_requests,
                    row_index_map=attn_metadata.unified_kv_row_index_map,
                    row_lens=attn_metadata.unified_kv_block_table_row_lens,
                )
                for result in results:
                    accept_worker_remaps(
                        remaps=result.remaps,
                        access_step=result.access_step,
                        pending_remap_handler=pending_handler,
                        compact_slot_base=0,
                    )
            finally:
                pending_flush()
            admission_plan.finish()
            return

        pending_remap_keys = (
            set(pending.pinned_page_keys) if pending is not None else set()
        )
        if get_unified_kv_config().conserve_pool:
            # Static warm pages stay put until the producer ACKs the release;
            # evicting one early would void the ownership claim behind the
            # producer's scatter release.
            from vllm.v1.unified_kv.warm_pins import warm_pin_keys

            pending_remap_keys |= warm_pin_keys(
                layer_name=self.prefix, group_idx=worker_group_idx
            )
        admit_kwargs = dict(
            pending_remap_keys=pending_remap_keys or None,
        )
        assert swa_metadata.seq_lens is not None
        (
            request_ids,
            request_generations,
            prompt_lens,
            seq_lens_cpu,
        ) = _pad_request_sequences(swa_metadata, num_decodes)
        if prompt_lens is not None:
            # The worker LRU's page grid uses compressed tokens (its
            # tokens_per_page is the compressed storage page), so raw prompt
            # token counts must be converted first; otherwise the computed
            # prompt-page boundary overruns into decode-growth pages and the
            # LRU can pick a decode-only page as a swap victim, which the
            # producer's prompt-only row table must reject.
            prompt_lens = tuple(
                (int(p) + self.compress_ratio - 1) // self.compress_ratio
                for p in prompt_lens
            )
        try:
            admit_worker_pages(
                layer_name=self.prefix,
                num_requests=num_decodes,
                request_ids=request_ids,
                request_generations=request_generations,
                prompt_lens=prompt_lens,
                access_steps=(
                    list(seq_lens_cpu)
                    if seq_lens_cpu is not None
                    else swa_metadata.seq_lens[:num_decodes].tolist()
                ),
                page_ids=split_miss.page_ids,
                remote_pages=split_miss.remote_pages,
                token_to_req=token_to_req,
                is_valid=is_valid,
                tokens_per_page=block_size,
                worker_lru=worker_lru,
                worker_row=worker_row,
                worker_patch=worker_patch,
                worker_patch_batch=getattr(
                    attn_metadata, "unified_kv_worker_patch_batch", None
                ),
                group_idx=worker_group_idx,
                resolve_page_keys=resolve_page_keys,
                copy_staged_page=copy_staged_page,
                compact_slot_copy=compact_slot_copy,
                pending_remap_handler=pending_handler,
                resolve_page_slot_map=resolve_page_slot_map,
                **admit_kwargs,
            )
        finally:
            # Publish whatever the planner accumulated, even on failure:
            # reserved-but-unpublished slots would stall the next layer
            # barrier, and already-reserved remaps need their completion.
            if pending is not None:
                pending_flush()

    def _forward_prefill(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,  # Only used when compress_ratio > 1
        swa_k_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
    ) -> None:
        swa_only = attn_metadata is None

        num_prefill_tokens = swa_metadata.num_prefill_tokens
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        # Use pre-computed prefill metadata.
        seq_lens = swa_metadata.prefill_seq_lens
        gather_lens = swa_metadata.prefill_gather_lens
        assert seq_lens is not None
        assert gather_lens is not None

        # Derive prefill-local token offsets from the full query_start_loc_cpu.
        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        query_start_loc = swa_metadata.query_start_loc
        assert query_start_loc_cpu is not None
        assert query_start_loc is not None
        prefill_token_base = query_start_loc_cpu[num_decodes]

        if not swa_only:
            if self.compress_ratio == 4:
                assert self.topk_indices_buffer is not None
                topk_indices = self.topk_indices_buffer[num_decode_tokens:]
                topk_indices = topk_indices[:num_prefill_tokens]
            else:
                # C128A: pre-computed during metadata build.
                assert attn_metadata is not None
                topk_indices = attn_metadata.c128a_prefill_topk_indices
            top_k = topk_indices.shape[-1]
        else:
            # NOTE(woosuk): topk_indices will not be used for SWA-only layers.
            assert self.topk_indices_buffer is not None
            topk_indices = self.topk_indices_buffer[num_decode_tokens:]
            top_k = 0
        chunk_plan = swa_metadata.get_prefill_chunk_plan(
            compress_ratio=self.compress_ratio,
            prefill_chunk_size=self.PREFILL_CHUNK_SIZE,
        )
        assert chunk_plan, "prefill chunk plan must be non-empty when num_prefills > 0"
        workspace_manager = current_workspace_manager()
        for chunk_start, chunk_end, chunk_N, chunk_M in chunk_plan:
            chunk_size = chunk_end - chunk_start
            kv = workspace_manager.get_simultaneous(
                ((chunk_size, chunk_M, q.shape[-1]), torch.bfloat16),
            )[0]
            if not swa_only:
                # Gather compressed KV
                assert attn_metadata is not None
                block_table = attn_metadata.block_table[num_decodes:]
                dequantize_and_gather_k_cache(
                    kv[:chunk_size],
                    compressed_k_cache,
                    seq_lens=seq_lens[chunk_start:chunk_end] // self.compress_ratio,
                    gather_lens=None,
                    block_table=block_table[chunk_start:chunk_end],
                    block_size=attn_metadata.block_size // self.compress_ratio,
                    offset=0,
                )

            # Gather SWA KV
            swa_block_table = swa_metadata.block_table[num_decodes:]
            if swa_metadata.insert_slot_mapping is None:
                dequantize_and_gather_k_cache(
                    kv[:chunk_size],
                    swa_k_cache,
                    seq_lens=seq_lens[chunk_start:chunk_end],
                    gather_lens=gather_lens[chunk_start:chunk_end],
                    block_table=swa_block_table[chunk_start:chunk_end],
                    block_size=swa_metadata.block_size,
                    offset=chunk_N,
                )
            else:
                swa_k_cache_2d = swa_k_cache.view(swa_k_cache.shape[0], -1)
                scratch, _ = swa_scratch(
                    swa_metadata.slot_mapping.shape[0],
                    swa_k_cache_2d.shape[1],
                    swa_k_cache_2d.device,
                    swa_metadata.block_size,
                )
                dequantize_and_gather_k_cache_two_source(
                    kv[:chunk_size],
                    swa_k_cache_2d,
                    scratch,
                    seq_lens=seq_lens[chunk_start:chunk_end],
                    gather_lens=gather_lens[chunk_start:chunk_end],
                    query_start_loc=query_start_loc[
                        num_decodes + chunk_start : num_decodes + chunk_end + 1
                    ],
                    block_table=swa_block_table[chunk_start:chunk_end],
                    block_size=swa_metadata.block_size,
                    offset=chunk_N,
                )

            # Combine the topk indices and SWA indices for gathered KV cache
            query_start = (
                query_start_loc_cpu[num_decodes + chunk_start] - prefill_token_base
            )
            query_end = (
                query_start_loc_cpu[num_decodes + chunk_end] - prefill_token_base
            )

            combined_indices, combined_lens = combine_topk_swa_indices(
                topk_indices[query_start:query_end],
                query_start_loc[
                    num_decodes + chunk_start : num_decodes + chunk_end + 1
                ],
                seq_lens[chunk_start:chunk_end],
                gather_lens[chunk_start:chunk_end],
                self.window_size,
                self.compress_ratio,
                top_k,
                chunk_M,
                chunk_N,
            )
            flash_mla_sparse_fwd(
                q=q[query_start:query_end],
                kv=kv.view(-1, 1, q.shape[-1]),
                indices=combined_indices.unsqueeze(1),
                sm_scale=self.scale,
                attn_sink=self.attn_sink,
                topk_length=combined_lens,
                out=output[query_start:query_end],
            )
