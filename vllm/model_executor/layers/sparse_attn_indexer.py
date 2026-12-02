# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Custom Sparse Attention Indexer layers."""

import json
import os

import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.compilation.layout_graph import LayoutGraphCache
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import (
    fp8_fp4_mqa_logits,
    fp8_fp4_paged_mqa_logits,
    has_deep_gemm,
)
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
)
from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton
from vllm.v1.unified_kv.config import get_unified_kv_config
from vllm.v1.unified_kv.warm_metadata import (
    get_unified_kv_warm_page_collector,
)
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

RADIX_TOPK_WORKSPACE_SIZE = 1024 * 1024

# Replay the decode logits + top-k launches of an eagerly run indexer (e.g. the
# piecewise splitting op under Unified KV) as CUDA graphs keyed by input
# layout, one cache per indexer layer; "0" keeps them eager.
_DECODE_GRAPH = os.environ.get("SPARSE_ATTN_INDEXER_DECODE_GRAPH", "1") == "1"
# On decode-only steps, also replay the k-cache insert and the top-k buffer
# clear inside the decode graph.
_DECODE_STEP_GRAPH = os.environ.get("SPARSE_ATTN_INDEXER_DECODE_STEP_GRAPH", "1") == "1"
_DECODE_GRAPHS: dict[str, LayoutGraphCache] = {}
_DSV4_TOPK_TRACE_DECODE_STEPS: dict[str, int] = {}
_DSV4_TOPK_TRACE_REQUEST_INDICES: dict[str, int] = {}
_DSV4_PER_HEAD_TRACE_DECODE_STEPS: dict[str, int] = {}
_DSV4_PER_HEAD_TRACE_REQUEST_INDICES: dict[str, int] = {}
_DSV4_PER_HEAD_TRACE_HEADERS: set[str] = set()

# MXFP4 layout: 2 values packed per byte, ue8m0 (1-byte) scale per block of 32.
MXFP4_BLOCK_SIZE = 32


_MAIN_LAYER_BY_INDEXER: dict[str, str] = {}


def _csa_layer_name_from_indexer(layer_name: str) -> str:
    """Map an indexer K-cache layer to the main attention cache it selects for.

    DeepSeek V4 registers the attention module itself (the indexer's parent);
    DeepSeek V3.2 registers its main MLA cache one level below, at ``.attn``.
    """
    cached = _MAIN_LAYER_BY_INDEXER.get(layer_name)
    if cached is not None:
        return cached
    marker = ".indexer."
    name = layer_name.split(marker, 1)[0] if marker in layer_name else layer_name
    if not is_forward_context_available():
        return name
    layers = get_forward_context().no_compile_layers
    if name not in layers and f"{name}.attn" in layers:
        name = f"{name}.attn"
    _MAIN_LAYER_BY_INDEXER[layer_name] = name
    return name


def _main_layer_names_from_indexer(layer_name: str) -> tuple[str, ...]:
    """Every main cache this indexer's top-k selects for."""
    from vllm.models.mistral.common.index_sharing import index_group_targets

    targets = index_group_targets(layer_name)
    return targets or (_csa_layer_name_from_indexer(layer_name),)


def _collect_dsv4_prefill_warm_metadata(
    layer_name: str,
    metadata: DeepseekV32IndexerMetadata,
    topk_indices_buffer: torch.Tensor,
) -> None:
    """Capture final-prefill top-k tensors without a device-to-host copy."""
    config = get_unified_kv_config()
    chunk_metadata = metadata.unified_kv_prefill_chunk
    if not config.enabled or config.role == "consumer" or chunk_metadata is None:
        return
    collector = get_unified_kv_warm_page_collector()
    # Models where one indexer selects for several caches (Mistral Large 4's
    # shared indexers and shared KV) declare the mapping; everything else is
    # one indexer per cache.
    for main_layer in _main_layer_names_from_indexer(layer_name):
        collector.observe(
            layer_name=main_layer,
            chunk_metadata=chunk_metadata,
            topk_indices=topk_indices_buffer,
            storage_page_size=config.csa_storage_page_size,
        )


def _trace_dsv4_topk_indices(
    layer_name: str,
    metadata: DeepseekV32IndexerMetadata,
    topk_indices_buffer: torch.Tensor,
    storage_block_size: int,
) -> None:
    """Optionally append DeepSeek V4 per-layer top-k indices to JSONL."""
    trace_path = os.getenv("DSV4_TOPK_TRACE_PATH")
    if not trace_path:
        return
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return

    seq_len = int(metadata.seq_lens.max().item())
    min_seq_len = int(os.getenv("DSV4_TOPK_TRACE_MIN_SEQ_LEN", "0"))
    if seq_len < min_seq_len:
        return

    max_decode_steps = int(os.getenv("DSV4_TOPK_TRACE_MAX_DECODE_STEPS", "20"))
    records: list[dict[str, object]] = []
    if metadata.num_prefill_tokens > 0:
        request_index = _DSV4_TOPK_TRACE_REQUEST_INDICES.get(layer_name, -1)
        if request_index < 0 or _DSV4_TOPK_TRACE_DECODE_STEPS.get(layer_name, 0) > 0:
            request_index += 1
            _DSV4_TOPK_TRACE_REQUEST_INDICES[layer_name] = request_index
            _DSV4_TOPK_TRACE_DECODE_STEPS[layer_name] = 0
        # The benchmark submits one request per generate call. Chunked prefill
        # can emit multiple records for that request; analysis keeps the record
        # with the largest sequence length.
        row = metadata.num_decode_tokens + metadata.num_prefill_tokens - 1
        records.append(
            {
                "phase": "prefill",
                "request_index": request_index,
                "layer_name": layer_name,
                "token_step": -1,
                "seq_len": seq_len,
                "storage_block_size": storage_block_size,
                "topk_indices": topk_indices_buffer[row].detach().cpu().tolist(),
            }
        )

    if metadata.num_decode_tokens > 0:
        request_index = _DSV4_TOPK_TRACE_REQUEST_INDICES.get(layer_name, 0)
        decode_step = _DSV4_TOPK_TRACE_DECODE_STEPS.get(layer_name, 0)
        num_rows = min(
            metadata.num_decode_tokens,
            max(max_decode_steps - decode_step, 0),
        )
        for row in range(num_rows):
            records.append(
                {
                    "phase": "decode",
                    "request_index": request_index,
                    "layer_name": layer_name,
                    "token_step": decode_step + row,
                    "seq_len": seq_len,
                    "storage_block_size": storage_block_size,
                    "topk_indices": topk_indices_buffer[row].detach().cpu().tolist(),
                }
            )
        _DSV4_TOPK_TRACE_DECODE_STEPS[layer_name] = decode_step + num_rows

    if not records:
        return
    os.makedirs(os.path.dirname(os.path.abspath(trace_path)), exist_ok=True)
    with open(trace_path, "a", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, separators=(",", ":")) + "\n")


def _compute_dsv4_decode_per_head_topk(
    q_quant: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
) -> torch.Tensor | None:
    """Compute a debug-only top-k set independently for every indexer head.

    The production indexer reduces the weighted ReLU MQA scores across its
    64 indexer heads before selecting top-k. This diagnostic reconstructs the
    per-head scores from the same FP8 Q/K representations and folded scales.
    It is intentionally a PyTorch path: it is for offline tracing, not serving.
    """
    if q_quant.dtype != torch.float8_e4m3fn:
        return None
    if kv_cache.dtype != torch.uint8 or kv_cache.ndim != 4:
        return None
    if seq_lens.ndim != 2 or q_quant.ndim != 4:
        return None

    batch_size, next_n, num_heads, q_head_dim = q_quant.shape
    if q_head_dim != head_dim or weights.shape != (batch_size * next_n, num_heads):
        return None
    if block_table.shape[0] != batch_size:
        return None

    max_seq_len = int(seq_lens.max().item())
    if max_seq_len <= 0:
        return torch.full(
            (batch_size * next_n, num_heads, topk_tokens),
            -1,
            dtype=torch.int32,
            device=q_quant.device,
        )

    block_size = kv_cache.shape[1]
    positions = torch.arange(max_seq_len, device=q_quant.device)
    block_ids = positions // block_size
    block_offsets = positions % block_size
    physical_blocks = block_table[:, block_ids]

    # DeepSeek V4's indexer cache stores D FP8 values followed by one FP32
    # scale per token. The view is [num_blocks, block_size, 1, D + 4].
    k_rows = kv_cache[physical_blocks, block_offsets, 0]
    k_fp8 = k_rows[..., :head_dim].view(torch.float8_e4m3fn)
    k_scale = k_rows[..., head_dim:].view(torch.float32).squeeze(-1)

    q = q_quant.float()
    k = k_fp8.float() * k_scale.unsqueeze(-1)
    scores = torch.einsum("bthd,bld->bthl", q, k)
    scores = scores.clamp_min_(0)
    scores *= weights.view(batch_size, next_n, num_heads).unsqueeze(-1)

    result = torch.full(
        (batch_size, next_n, num_heads, topk_tokens),
        -1,
        dtype=torch.int32,
        device=q_quant.device,
    )
    for batch_index in range(batch_size):
        for token_index in range(next_n):
            seq_len = int(seq_lens[batch_index, token_index].item())
            if seq_len <= 0:
                continue
            k = min(topk_tokens, seq_len)
            result[batch_index, token_index, :, :k] = torch.topk(
                scores[batch_index, token_index, :, :seq_len],
                k=k,
                dim=-1,
                largest=True,
                sorted=True,
            ).indices.to(torch.int32)
    return result.view(batch_size * next_n, num_heads, topk_tokens)


def _trace_dsv4_decode_per_head_topk(
    layer_name: str,
    metadata: DeepseekV32IndexerMetadata,
    per_head_topk: torch.Tensor | None,
    storage_block_size: int,
) -> None:
    """Append raw per-head decode top-k indices to a binary trace.

    The JSONL sidecar contains offsets and shapes; the adjacent ``.bin`` file
    stores little-endian int32 indices without JSON expansion.
    """
    trace_path = os.getenv("DSV4_PER_HEAD_TOPK_TRACE_PATH")
    if not trace_path or metadata.num_decode_tokens <= 0 or per_head_topk is None:
        return
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return

    max_decode_steps = int(os.getenv("DSV4_PER_HEAD_TOPK_TRACE_MAX_DECODE_STEPS", "20"))
    request_index = _DSV4_PER_HEAD_TRACE_REQUEST_INDICES.get(layer_name, 0)
    decode_step = _DSV4_PER_HEAD_TRACE_DECODE_STEPS.get(layer_name, 0)
    if decode_step >= max_decode_steps:
        return

    trace_file = os.path.abspath(trace_path)
    raw_file = trace_file + ".bin"
    os.makedirs(os.path.dirname(trace_file), exist_ok=True)
    if trace_file not in _DSV4_PER_HEAD_TRACE_HEADERS:
        header = {
            "kind": "header",
            "format": "dsv4_per_head_topk_v1",
            "dtype": "int32",
            "endianness": "little",
            "raw_file": os.path.basename(raw_file),
            "topk_tokens": int(per_head_topk.shape[-1]),
            "num_indexer_heads": int(per_head_topk.shape[-2]),
            "storage_block_size": storage_block_size,
        }
        with open(trace_file, "a", encoding="utf-8") as output:
            output.write(json.dumps(header, separators=(",", ":")) + "\n")
        _DSV4_PER_HEAD_TRACE_HEADERS.add(trace_file)

    raw = per_head_topk[: metadata.num_decode_tokens].detach().to("cpu")
    raw = raw.contiguous().to(torch.int32)
    raw_bytes = raw.numpy().tobytes(order="C")
    with open(raw_file, "ab") as output:
        offset = output.tell()
        output.write(raw_bytes)

    seq_lens = metadata.decode.seq_lens if metadata.decode is not None else None
    if seq_lens is None:
        return
    record = {
        "kind": "decode",
        "request_index": request_index,
        "layer_name": layer_name,
        "token_step": decode_step,
        "num_rows": int(raw.shape[0]),
        "seq_lens": seq_lens.detach().cpu().reshape(-1).tolist(),
        "shape": list(raw.shape),
        "raw_offset_bytes": offset,
        "raw_nbytes": len(raw_bytes),
    }
    with open(trace_file, "a", encoding="utf-8") as output:
        output.write(json.dumps(record, separators=(",", ":")) + "\n")
    _DSV4_PER_HEAD_TRACE_DECODE_STEPS[layer_name] = decode_step + 1


def _reset_dsv4_per_head_trace_request(layer_name: str) -> None:
    """Advance the per-layer request counter at the start of a new prefill."""
    if _DSV4_PER_HEAD_TRACE_DECODE_STEPS.get(layer_name, 0) > 0:
        _DSV4_PER_HEAD_TRACE_REQUEST_INDICES[layer_name] = (
            _DSV4_PER_HEAD_TRACE_REQUEST_INDICES.get(layer_name, 0) + 1
        )
    _DSV4_PER_HEAD_TRACE_DECODE_STEPS[layer_name] = 0


@triton.jit
def _fused_indexer_q_rope_quant_kernel(
    positions,
    q,
    q_s0,
    q_s1,
    cos_sin_cache,
    cos_sin_s0,
    q_fp8,
    q_fp8_s0,
    q_fp8_s1,
    weights,
    weights_s0,
    weights_s1,
    weights_out,
    weights_out_s0,
    weights_out_s1,
    softmax_scale,
    head_scale,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    is_neox: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    offs32 = tl.arange(0, 32)
    offs64 = tl.arange(0, 64)

    pos = tl.load(positions + token)
    cos = tl.load(cos_sin_cache + pos * cos_sin_s0 + offs32).to(tl.float32)
    sin = tl.load(cos_sin_cache + pos * cos_sin_s0 + 32 + offs32).to(tl.float32)
    q_base = q + token * q_s0 + head * q_s1
    out_base = q_fp8 + token * q_fp8_s0 + head * q_fp8_s1

    if is_neox:
        # NeoX layout, x0 = q[0:32], x1 = q[32:64]
        x0 = tl.load(q_base + offs32).to(tl.float32)
        x1 = tl.load(q_base + 32 + offs32).to(tl.float32)
    else:
        # interleaved layout
        # x0 = q[0, 2, 4, ...], x1 = q[1, 3, 5, ...]
        x0 = tl.load(q_base + offs32 * 2).to(tl.float32)
        x1 = tl.load(q_base + offs32 * 2 + 1).to(tl.float32)
    r0 = (x0 * cos - x1 * sin).to(tl.bfloat16).to(tl.float32)
    r1 = (x1 * cos + x0 * sin).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(r0)), tl.max(tl.abs(r1)))

    q_nope = tl.load(q_base + 64 + offs64).to(tl.float32)
    amax = tl.maximum(amax, tl.max(tl.abs(q_nope)))
    scale_raw = tl.maximum(amax, 1e-10) * (1.0 / fp8_max)
    # e8m0 format
    q_scale = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))

    if is_neox:
        tl.store(
            out_base + offs32,
            tl.clamp(r0 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
        tl.store(
            out_base + 32 + offs32,
            tl.clamp(r1 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
    else:
        tl.store(
            out_base + offs32 * 2,
            tl.clamp(r0 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
        tl.store(
            out_base + offs32 * 2 + 1,
            tl.clamp(r1 / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
        )
    tl.store(
        out_base + 64 + offs64,
        tl.clamp(q_nope / q_scale, fp8_min, fp8_max).to(q_fp8.dtype.element_ty),
    )

    weight = tl.load(weights + token * weights_s0 + head * weights_s1).to(tl.float32)
    tl.store(
        weights_out + token * weights_out_s0 + head * weights_out_s1,
        weight * q_scale * softmax_scale * head_scale,
    )


def fused_indexer_q_rope_quant(
    positions: torch.Tensor,
    q: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    weights: torch.Tensor,
    softmax_scale: float,
    head_scale: float,
    is_neox: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert current_platform.is_cuda()
    assert q.dtype == torch.bfloat16
    assert q.shape[-1] == 128
    assert cos_sin_cache.shape[-1] == 64
    assert weights.shape == q.shape[:2]

    q_fp8 = torch.empty_like(q, dtype=current_platform.fp8_dtype())
    weights_out = torch.empty_like(weights, dtype=torch.float32)
    fp8_min, fp8_max = get_fp8_min_max()
    _fused_indexer_q_rope_quant_kernel[(q.shape[0], q.shape[1])](
        positions,
        q,
        q.stride(0),
        q.stride(1),
        cos_sin_cache,
        cos_sin_cache.stride(0),
        q_fp8,
        q_fp8.stride(0),
        q_fp8.stride(1),
        weights,
        weights.stride(0),
        weights.stride(1),
        weights_out,
        weights_out.stride(0),
        weights_out.stride(1),
        softmax_scale,
        head_scale,
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        is_neox=is_neox,
        num_warps=1,
    )
    return q_fp8, weights_out


def _gather_workspace_shapes(
    total_seq_lens: int,
    head_dim: int,
    fp8_dtype: torch.dtype,
    use_fp4_cache: bool,
) -> tuple[tuple[tuple[int, int], torch.dtype], tuple[tuple[int, int], torch.dtype]]:
    """Return ((values_shape, values_dtype), (scales_shape, scales_dtype)) for
    the K-gather workspace. FP8 path: (T, head_dim) fp8 + (T, 4) uint8 fp32
    scales. MXFP4 path: (T, head_dim // 2) uint8 packed mxfp4 +
    (T, head_dim // MXFP4_BLOCK_SIZE) uint8 ue8m0 scales."""
    if use_fp4_cache:
        return (
            ((total_seq_lens, head_dim // 2), torch.uint8),
            ((total_seq_lens, head_dim // MXFP4_BLOCK_SIZE), torch.uint8),
        )
    return (
        ((total_seq_lens, head_dim), fp8_dtype),
        ((total_seq_lens, 4), torch.uint8),
    )


def kv_cache_as_quant_view(
    kv_cache: torch.Tensor,
    head_dim: int,
    use_fp4_cache: bool,
) -> torch.Tensor:
    """4D ``[num_blocks, block_size, 1, head_width]`` view expected by
    DeepGEMM, from the 3D indexer kv-cache allocation."""
    if use_fp4_cache:
        assert kv_cache.ndim == 3 and kv_cache.dtype == torch.uint8
        num_blocks, block_size, _ = kv_cache.shape
        page_bytes = int(kv_cache.stride(0))
        fp4_bytes = head_dim // 2 + head_dim // MXFP4_BLOCK_SIZE
        return torch.as_strided(
            kv_cache,
            size=(num_blocks, block_size, 1, fp4_bytes),
            stride=(page_bytes, fp4_bytes, fp4_bytes, 1),
        )
    return kv_cache.unsqueeze(-2)


@eager_break_during_capture
def sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    use_fp4_cache: bool = False,
    skip_topk_buffer_clear: bool = False,
) -> torch.Tensor:
    # careful! this will be None in dummy run
    attn_metadata = get_forward_context().attn_metadata
    fp8_dtype = current_platform.fp8_dtype()
    k_cache_prefix = _resolve_layer_name(k_cache_prefix)

    # assert isinstance(attn_metadata, dict)
    if not isinstance(attn_metadata, dict):
        if not torch.cuda.is_current_stream_capturing():
            from vllm.distributed.parallel_state import get_tp_group
            from vllm.v1.unified_kv.config import get_unified_kv_config

            _ukv_cfg = get_unified_kv_config()
            _tp_grp = get_tp_group()
            if (
                _ukv_cfg.enabled
                and _ukv_cfg.nvls_p2p_topk
                and _tp_grp.world_size > 1
            ):
                from vllm.v1.unified_kv.nvls_p2p_bcast import (
                    ensure_nvls_p2p_bcast,
                )

                ensure_nvls_p2p_bcast(_tp_grp)
        # Reserve workspace for indexer during profiling run
        values_spec, scales_spec = _gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
        )
        current_workspace_manager().get_simultaneous(
            values_spec,
            scales_spec,
            ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
        )

        # Dummy allocation to simulate for peak logits tensor memory during inference.
        # FP8 elements so elements == bytes
        max_logits_elems = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
        _ = torch.empty(
            max_logits_elems, dtype=torch.uint8, device=hidden_states.device
        )

        return sparse_attn_indexer_fake(
            hidden_states,
            k_cache_prefix,
            kv_cache,
            q_quant,
            q_scale,
            k,
            weights,
            quant_block_size,
            scale_fmt,
            topk_tokens,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
            skip_k_cache_insert,
            use_fp4_cache,
        )
    attn_metadata_narrowed = attn_metadata[k_cache_prefix]
    assert isinstance(attn_metadata_narrowed, DeepseekV32IndexerMetadata)
    slot_mapping = attn_metadata_narrowed.slot_mapping
    has_decode = attn_metadata_narrowed.num_decodes > 0
    has_prefill = attn_metadata_narrowed.num_prefills > 0
    num_decode_tokens = attn_metadata_narrowed.num_decode_tokens

    # q_scale is required iff the FP4 cache path is enabled; the FP8 path
    # folds the Q scale into `weights` inside fused_indexer_q_rope_quant.
    if use_fp4_cache:
        assert q_scale is not None, "use_fp4_cache=True requires q_scale"
    else:
        assert q_scale is None, "q_scale must be None when use_fp4_cache=False"

    # During speculative decoding, k may be padded to the CUDA graph batch
    # size while slot_mapping only covers actual tokens. Truncate k to avoid
    # out-of-bounds reads in the kernel.
    num_tokens = slot_mapping.shape[0]
    if k is not None:
        k = k[:num_tokens]
    insert_cache = kv_cache
    num_clear_rows = hidden_states.shape[0]

    # Hoist previous layer's side-stream tokbuf_fill join ahead of the indexer
    # during full-step UKV capture so cooperative_topk_cs4 -> DPM has a clean
    # direct edge (enabling SM90 PDL overlap) while tokbuf_fill is already long
    # finished behind o_proj + MoE + q/kv projections.
    from vllm.v1.unified_kv.full_step_graph import (
        is_full_step_capturing,
        is_hoist_tokbuf_join_enabled,
    )

    if has_decode and is_full_step_capturing() and is_hoist_tokbuf_join_enabled():
        from vllm.v1.unified_kv.token_buffer import get_token_buffer

        tb = get_token_buffer()
        if tb is not None:
            tb.join_fill()

    def insert_and_clear() -> None:
        if has_decode:
            from vllm.v1.unified_kv.nvls_p2p_bcast import join_nvls_p2p_bcast

            join_nvls_p2p_bcast(topk_indices_buffer.device.index)
        if not skip_k_cache_insert:
            # scale_fmt can be None, but the function expects str
            assert scale_fmt is not None
            assert not use_fp4_cache, "Unfused FP4 Insert is not supported yet"
            ops.indexer_k_quant_and_cache(
                k,
                insert_cache,
                slot_mapping,
                quant_block_size,
                scale_fmt,
            )
        # The buffer must be pre-filled with -1 (the "no token" sentinel) before
        # the top-k kernels scatter valid indices into it. On the fused
        # deepseek_v32 nvidia path, _fused_norm_rope_kernel already cleared the
        # same [:num_tokens, :topk] region earlier in this forward, so skip the
        # redundant fill.
        if not skip_topk_buffer_clear:
            topk_indices_buffer[:num_clear_rows].fill_(-1)

    # Up to 128 rows (<= 32 decode requests under MTP k=2..3) the decode
    # launches depend on the tensor layouts only (persistent_topk bakes the
    # fixed max_model_len=202752 workspace cap, not dynamic batch max_seq_len).
    # A decode-only step folds the cache insert and the clear into the same graph.
    use_decode_graph = (
        has_decode
        and _DECODE_GRAPH
        and current_platform.is_cuda()
        and not attn_metadata_narrowed.decode.requires_padding
        and num_decode_tokens <= 128
        and not torch.cuda.is_current_stream_capturing()
    )
    fuse_decode_step = use_decode_graph and _DECODE_STEP_GRAPH and not has_prefill
    if not fuse_decode_step:
        insert_and_clear()
    if has_prefill:
        prefill_metadata = attn_metadata_narrowed.prefill
        assert prefill_metadata is not None

        # Get the full shared workspace buffers once (will allocate on first use).
        # Layout switches between FP8 (head_dim bytes + 4-byte fp32 scale) and
        # MXFP4 (head_dim/2 bytes packed + head_dim/MXFP4_BLOCK_SIZE ue8m0
        # scales) based on use_fp4_cache.
        workspace_manager = current_workspace_manager()
        values_spec, scales_spec = _gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype, use_fp4_cache
        )
        k_quant_full, k_scale_full = workspace_manager.get_simultaneous(
            values_spec,
            scales_spec,
        )
        for chunk in prefill_metadata.chunks:
            k_quant = k_quant_full[: chunk.total_seq_lens]
            k_scale = k_scale_full[: chunk.total_seq_lens]

            if not chunk.skip_kv_gather:
                ops.cp_gather_indexer_k_quant_cache(
                    kv_cache,
                    k_quant,
                    k_scale,
                    chunk.block_table,
                    chunk.cu_seq_lens,
                )

            q_slice = q_quant[chunk.token_start : chunk.token_end]
            q_scale_slice = (
                q_scale[chunk.token_start : chunk.token_end]
                if q_scale is not None
                else None
            )
            # DeepGEMM scalar-type tags (zero-copy): MXFP4 values → int8
            # (kPackedFP4), scales → int32 squeezed to 1-D kv_sf / 2-D q_sf.
            if use_fp4_cache:
                q_slice_cast = q_slice.view(torch.int8)
                k_quant_cast = k_quant.view(torch.int8)
                k_scale_cast = k_scale.view(torch.int32).squeeze(-1)
            else:
                q_slice_cast = q_slice
                k_quant_cast = k_quant
                k_scale_cast = k_scale.view(torch.float32).squeeze(-1)
            if current_platform.is_xpu():
                if q_scale_slice is not None:
                    raise RuntimeError("XPU fp8_mqa_logits does not support FP4 Q")
                logits = torch.ops.vllm.xpu_fp8_mqa_logits(
                    q_slice_cast,
                    k_quant_cast,
                    k_scale_cast,
                    weights[chunk.token_start : chunk.token_end],
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                )
            else:
                logits = fp8_fp4_mqa_logits(
                    (q_slice_cast, q_scale_slice),
                    (k_quant_cast, k_scale_cast),
                    weights[chunk.token_start : chunk.token_end],
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                    clean_logits=False,
                )
            num_rows = logits.shape[0]

            topk_indices = topk_indices_buffer[
                chunk.token_start : chunk.token_end, :topk_tokens
            ]

            ops.top_k_per_row_prefill(
                logits,
                chunk.cu_seqlen_ks,
                chunk.cu_seqlen_ke,
                topk_indices,
                num_rows,
                logits.stride(0),
                logits.stride(1),
                topk_tokens,
            )

    if has_decode:
        decode_metadata = attn_metadata_narrowed.decode
        assert decode_metadata is not None
        kv_cache = kv_cache_as_quant_view(kv_cache, head_dim, use_fp4_cache)
        decode_lens = decode_metadata.decode_lens
        if decode_metadata.requires_padding:
            # pad in edge case where we have short chunked prefill length <
            # decode_threshold since we unstrictly split
            # prefill and decode by decode_threshold
            # (currently set to 1 + speculative tokens).
            # FP8 Q is float8_e4m3fn (pack_seq_triton's fp32 pad path is OK —
            # downstream context_lens masks stale slots). MXFP4 Q is two
            # uint8 tensors (values + ue8m0 scales) — use the dedicated uint8
            # packer with pad_byte=0 so padded slots dequantize to 0 and
            # can't produce NaN/Inf in the logits kernel.
            if q_scale is not None:
                padded_q_quant_decode_tokens = pack_seq_triton(
                    q_quant[:num_decode_tokens], decode_lens, pad_value=0
                )
                padded_q_scale = pack_seq_triton(
                    q_scale[:num_decode_tokens], decode_lens, pad_value=0
                )
            else:
                padded_q_quant_decode_tokens = pack_seq_triton(
                    q_quant[:num_decode_tokens], decode_lens
                )
                padded_q_scale = None
        else:
            padded_q_quant_decode_tokens = q_quant[:num_decode_tokens].reshape(
                decode_lens.shape[0], -1, *q_quant.shape[1:]
            )
            if q_scale is not None:
                padded_q_scale = q_scale[:num_decode_tokens].reshape(
                    decode_lens.shape[0], -1, *q_scale.shape[1:]
                )
            else:
                padded_q_scale = None
        # TODO: move and optimize below logic with triton kernels
        batch_size = padded_q_quant_decode_tokens.shape[0]
        next_n = padded_q_quant_decode_tokens.shape[1]
        num_padded_tokens = batch_size * next_n
        seq_lens = decode_metadata.seq_lens[:batch_size]
        # seq_lens is always 2D: (B, next_n) for native spec decode, (B, 1)
        # otherwise. deep_gemm fp8_fp4_paged_mqa_logits requires 2D context_lens;
        # the downstream topk kernels accept both 1D and 2D.
        padded_q_quant_cast = (
            padded_q_quant_decode_tokens.view(torch.int8)
            if use_fp4_cache
            else padded_q_quant_decode_tokens
        )
        topk_indices = topk_indices_buffer[:num_padded_tokens, :topk_tokens]
        topk_workspace = None
        if current_platform.is_cuda() and topk_tokens in (512, 1024, 2048):
            (topk_workspace,) = current_workspace_manager().get_simultaneous(
                ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
            )

        from vllm.distributed.parallel_state import get_tp_group
        from vllm.v1.unified_kv.config import get_unified_kv_config
        from vllm.v1.unified_kv.nvls_p2p_bcast import (
            allgather_topk_with_fallback,
            compute_decode_tp_shard,
            has_p2p_allgather_channel,
        )

        ukv_cfg = get_unified_kv_config()
        tp_group = get_tp_group()
        if decode_metadata.shard_req_end >= 0:
            req_start = decode_metadata.shard_req_start
            req_end = decode_metadata.shard_req_end
            batch_split_active = decode_metadata.shard_active
        else:
            req_start, req_end, batch_split_active = compute_decode_tp_shard(
                batch_size,
                tp_group.rank_in_group,
                tp_group.world_size,
                ukv_cfg.indexer_batch_split_min_reqs,
                enabled=ukv_cfg.indexer_batch_split,
            )

        nvls_sync_topk = (
            ukv_cfg.nvls_multicast
            and ukv_cfg.nvls_sync_topk
            and tp_group.world_size > 1
        )
        nvls_skip_slave = (
            nvls_sync_topk
            and not batch_split_active
            and ukv_cfg.nvls_skip_slave_indexer
            and tp_group.rank_in_group != 0
            and not os.getenv("DSV4_PER_HEAD_TOPK_TRACE_PATH")
        )

        tok_start = req_start * next_n
        tok_end = req_end * next_n
        local_rows = tok_end - tok_start
        run_local_indexer = (
            (local_rows > 0) if batch_split_active else (not nvls_skip_slave)
        )

        def decode_topk() -> None:
            if run_local_indexer:
                if batch_split_active:
                    local_q_quant = padded_q_quant_cast[req_start:req_end]
                    local_q_scale = (
                        padded_q_scale[req_start:req_end]
                        if padded_q_scale is not None
                        else None
                    )
                    local_weights = weights[tok_start:tok_end]
                    local_seq_lens = seq_lens[req_start:req_end]
                    local_block_table = decode_metadata.block_table[req_start:req_end]
                    local_topk_indices = topk_indices[tok_start:tok_end]
                else:
                    local_q_quant = padded_q_quant_cast
                    local_q_scale = padded_q_scale
                    local_weights = weights[:num_padded_tokens]
                    local_seq_lens = seq_lens
                    local_block_table = decode_metadata.block_table
                    local_topk_indices = topk_indices

                if current_platform.is_xpu():
                    if local_q_scale is not None:
                        raise RuntimeError(
                            "XPU fp8_paged_mqa_logits does not support FP4 Q"
                        )
                    seq_lens_xpu = (
                        local_seq_lens[:, -1].contiguous()
                        if local_seq_lens.ndim == 2
                        else local_seq_lens
                    )
                    logits = torch.ops.vllm.xpu_fp8_paged_mqa_logits(
                        local_q_quant,
                        kv_cache,
                        local_weights,
                        seq_lens_xpu,
                        local_block_table,
                        decode_metadata.schedule_metadata,
                        max_model_len,
                    )
                else:
                    logits = fp8_fp4_paged_mqa_logits(
                        (local_q_quant, local_q_scale),
                        kv_cache,
                        local_weights,
                        local_seq_lens,
                        local_block_table,
                        decode_metadata.schedule_metadata,
                        max_model_len=max_model_len,
                        clean_logits=False,
                    )
                num_rows = logits.shape[0]

                use_cooperative_topk = (
                    topk_workspace is not None
                    and num_rows <= 32
                    and logits.stride(0) % 4 == 0  # TMA 16-byte alignment
                    and current_platform.has_device_capability(90)
                )
                if use_cooperative_topk:
                    from vllm.v1.unified_kv.full_step_graph import (
                        is_full_step_capturing,
                        is_topk_dpm_pdl_enabled,
                    )

                    used_pdl_topk = False
                    pdl_comm_ok = (
                        (ukv_cfg.nvls_p2p_topk and has_p2p_allgather_channel(tp_group))
                        if batch_split_active
                        else (not nvls_sync_topk or ukv_cfg.nvls_p2p_topk)
                    )
                    if (
                        pdl_comm_ok
                        and is_full_step_capturing()
                        and is_topk_dpm_pdl_enabled()
                    ):
                        from vllm.v1.unified_kv.detect_kernel import (
                            detect_kernel_module,
                        )

                        det_ext = detect_kernel_module()
                        if det_ext is not None and hasattr(
                            det_ext, "cooperative_topk_pdl"
                        ):
                            det_ext.cooperative_topk_pdl(
                                logits,
                                local_seq_lens,
                                local_topk_indices,
                                topk_workspace,
                                topk_tokens,
                            )
                            used_pdl_topk = True
                    if not used_pdl_topk:
                        torch.ops._C.cooperative_topk(
                            logits,
                            local_seq_lens,
                            local_topk_indices,
                            topk_workspace,
                            topk_tokens,
                            max_model_len
                            if use_decode_graph
                            else attn_metadata_narrowed.max_seq_len,
                        )
                elif topk_workspace is not None:
                    torch.ops._C.persistent_topk(
                        logits,
                        local_seq_lens,
                        local_topk_indices,
                        topk_workspace,
                        topk_tokens,
                        max_model_len
                        if (
                            use_decode_graph or torch.cuda.is_current_stream_capturing()
                        )
                        else attn_metadata_narrowed.max_seq_len,
                    )
                else:
                    ops.top_k_per_row_decode(
                        logits,
                        next_n,
                        local_seq_lens,
                        local_topk_indices,
                        num_rows,
                        logits.stride(0),
                        logits.stride(1),
                        topk_tokens,
                    )

            if batch_split_active:
                # Decode TP Batch-Split Indexer: symmetrically AllGather each
                # rank's disjoint topk shard so all TP ranks obtain bitwise-
                # identical topk_indices (preserving Route 2 NVLS multicast).
                bcast_buf = (
                    topk_indices
                    if topk_indices.is_contiguous()
                    else topk_indices_buffer[:num_padded_tokens]
                )
                from vllm.v1.unified_kv.full_step_graph import (
                    is_full_step_capturing,
                    is_topk_dpm_pdl_enabled,
                )

                use_pdl_ag = (
                    ukv_cfg.nvls_p2p_topk
                    and is_full_step_capturing()
                    and is_topk_dpm_pdl_enabled()
                )
                allgather_topk_with_fallback(
                    bcast_buf,
                    batch_size=batch_size,
                    next_n=next_n,
                    req_start=req_start,
                    req_end=req_end,
                    tp_group=tp_group,
                    use_p2p=ukv_cfg.nvls_p2p_topk,
                    use_pdl=use_pdl_ag,
                )
            elif nvls_sync_topk:
                # Route 2 NVLS: align topk_indices across Decode TP ranks so
                # every rank publishes a bitwise-identical FetchRequest (no
                # 1-ULP top-k tie divergence -> ~100% hardware multicast hit).
                bcast_buf = (
                    topk_indices
                    if topk_indices.is_contiguous()
                    else topk_indices_buffer[:num_padded_tokens]
                )
                used_p2p = False
                if ukv_cfg.nvls_p2p_topk:
                    from vllm.v1.unified_kv.nvls_p2p_bcast import p2p_broadcast_topk

                    used_p2p = p2p_broadcast_topk(bcast_buf, tp_group)
                if not used_p2p:
                    dev_comm = tp_group.device_communicator
                    if (
                        dev_comm is not None
                        and getattr(dev_comm, "pynccl_comm", None) is not None
                        and not dev_comm.pynccl_comm.disabled
                    ):
                        dev_comm.broadcast(bcast_buf, src=0)
                    else:
                        tp_group.broadcast(bcast_buf, src=0)

        if use_decode_graph:
            graphs = _DECODE_GRAPHS.get(k_cache_prefix)
            if graphs is None:
                graphs = _DECODE_GRAPHS[k_cache_prefix] = LayoutGraphCache(
                    f"{k_cache_prefix} indexer decode"
                )
            tensors = (
                padded_q_quant_cast,
                padded_q_scale,
                kv_cache,
                weights[:num_padded_tokens],
                seq_lens,
                decode_metadata.block_table,
                decode_metadata.schedule_metadata,
                topk_indices,
                topk_workspace,
            )
            scalars = (
                max_model_len,
                topk_tokens,
                next_n,
                padded_q_scale is None,
                batch_split_active,
                req_start,
                req_end,
            )
            if fuse_decode_step:

                def decode_step() -> None:
                    insert_and_clear()
                    decode_topk()

                fn = decode_step
                tensors += (k, insert_cache, slot_mapping, topk_indices_buffer)
                scalars += (
                    "step",
                    quant_block_size,
                    scale_fmt,
                    skip_k_cache_insert,
                    skip_topk_buffer_clear,
                    num_clear_rows,
                )
            else:
                fn = decode_topk
            graphs.run(fn, tuple(t for t in tensors if t is not None), scalars)
        else:
            decode_topk()

        if decode_metadata.requires_padding:
            # if padded, we need to unpack
            # the topk indices removing padded tokens
            topk_indices = unpack_seq_triton(
                topk_indices.reshape(batch_size, -1, topk_indices.shape[-1]),
                decode_lens,
            )
            topk_indices_buffer[: topk_indices.shape[0], : topk_indices.shape[-1]] = (
                topk_indices
            )

    # Only a step containing prefills can hold a final-prefill chunk, so skip
    # the collector entirely on decode-only steps: it would only perform
    # bookkeeping writes that have no reader.
    if has_prefill:
        _collect_dsv4_prefill_warm_metadata(
            k_cache_prefix,
            attn_metadata_narrowed,
            topk_indices_buffer,
        )
    _trace_dsv4_topk_indices(
        k_cache_prefix,
        attn_metadata_narrowed,
        topk_indices_buffer,
        storage_block_size=int(kv_cache.shape[1]),
    )
    if os.getenv("DSV4_PER_HEAD_TOPK_TRACE_PATH") and (has_prefill or has_decode):
        if has_prefill:
            _reset_dsv4_per_head_trace_request(k_cache_prefix)
        if has_decode:
            _trace_dsv4_decode_per_head_topk(
                k_cache_prefix,
                attn_metadata_narrowed,
                _compute_dsv4_decode_per_head_topk(
                    q_quant=padded_q_quant_decode_tokens,
                    weights=weights[:num_padded_tokens],
                    kv_cache=kv_cache,
                    seq_lens=seq_lens,
                    block_table=decode_metadata.block_table,
                    topk_tokens=topk_tokens,
                    head_dim=head_dim,
                ),
                storage_block_size=int(kv_cache.shape[1]),
            )
    return topk_indices_buffer


def sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
    skip_k_cache_insert: bool,
    use_fp4_cache: bool = False,
    skip_topk_buffer_clear: bool = False,
) -> torch.Tensor:
    return topk_indices_buffer


direct_register_custom_op(
    op_name="sparse_attn_indexer",
    op_func=sparse_attn_indexer,
    mutates_args=["topk_indices_buffer"],
    fake_impl=sparse_attn_indexer_fake,
    dispatch_key=current_platform.dispatch_key,
)


@CustomOp.register("sparse_attn_indexer")
class SparseAttnIndexer(CustomOp):
    """Sparse Attention Indexer Custom Op Layer. This layer is extracted as a
    separate custom op since it involves heavy custom kernels like `mqa_logits`,
    `paged_mqa_logits` and `top_k_per_row`, etc. Those kernels maybe requires
    specific memory layout or implementation for different hardware backends to
    achieve optimal performance.

    For now, the default native path will use CUDA backend path. Other platform
    may requires add the corresponding Custom Op name `sparse_attn_indexer` to
    `custom_ops` in `CompilationConfig` to enable the platform specific path.
    """

    def __init__(
        self,
        k_cache,
        quant_block_size: int,
        scale_fmt: str,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        max_total_seq_len: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool = False,
        use_fp4_cache: bool = False,
    ):
        super().__init__()
        self.k_cache = k_cache
        self.quant_block_size = quant_block_size
        self.scale_fmt = scale_fmt
        self.topk_tokens = topk_tokens
        self.head_dim = head_dim
        self.max_model_len = max_model_len
        self.max_total_seq_len = max_total_seq_len
        self.topk_indices_buffer = topk_indices_buffer
        self.skip_k_cache_insert = skip_k_cache_insert
        self.use_fp4_cache = use_fp4_cache
        if current_platform.is_cuda() and not has_deep_gemm():
            raise RuntimeError(
                "Sparse Attention Indexer CUDA op requires DeepGEMM support in "
                "the current vLLM environment."
            )

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor,
        weights: torch.Tensor,
    ):
        if current_platform.is_cuda() or current_platform.is_xpu():
            return self.forward_cuda(hidden_states, q_quant, k, weights)
        elif current_platform.is_rocm():
            return self.forward_hip(hidden_states, q_quant, k, weights)
        else:
            raise NotImplementedError(
                "SparseAttnIndexer native forward is only implemented for "
                "CUDA, ROCm and XPU platforms."
            )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor,
        weights: torch.Tensor,
    ):
        # FP8 path: single tensor (per-token scale is folded into `weights`).
        # FP4 path: (values, scales) tuple with scales required by the kernel.
        if isinstance(q_quant, tuple):
            q_values, q_scale = q_quant
        else:
            q_values, q_scale = q_quant, None
        return torch.ops.vllm.sparse_attn_indexer(
            hidden_states,
            _encode_layer_name(self.k_cache.prefix),
            self.k_cache.kv_cache,
            q_values,
            q_scale,
            k,
            weights,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            self.skip_k_cache_insert,
            self.use_fp4_cache,
        )

    def forward_xpu(
        self,
        hidden_states: torch.Tensor,
        q_fp8: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
    ):
        return self.forward_cuda(hidden_states, q_fp8, k, weights)

    def forward_hip(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor,
        weights: torch.Tensor,
    ):
        assert not self.use_fp4_cache, "AMD platform doesn't support fp4 cache yet"
        assert isinstance(q_quant, torch.Tensor), (
            "AMD sparse_attn_indexer expects a single FP8 q_quant tensor"
        )
        if rocm_aiter_ops.is_enabled():
            return torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
                hidden_states,
                _encode_layer_name(self.k_cache.prefix),
                self.k_cache.kv_cache,
                q_quant,
                k,
                weights,
                self.quant_block_size,
                self.scale_fmt,
                self.topk_tokens,
                self.head_dim,
                self.max_model_len,
                self.max_total_seq_len,
                self.topk_indices_buffer,
                skip_k_cache_insert=self.skip_k_cache_insert,
            )
        raise RuntimeError(
            "Sparse attention indexer ROCm path is only supported on AITER. "
            "Please enable aiter with VLLM_ROCM_USE_AITER=1"
        )
