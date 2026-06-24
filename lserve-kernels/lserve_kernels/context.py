"""Typed Python wrappers for LServe KV-cache update and context pool CUDA kernels.

Wraps ``fused_attention_per_tensor_dense.apply_bias_rope_update_kv_cache``,
``fused_attention_fine_grained_dense.apply_bias_rope_update_kv_cache``, and
``fused_attention_ctx_pool.paged_min_max_pool``.

All operations are in-place (void return).
"""

from typing import Optional

import torch

try:
    import omniserve_backend.fused_attention_per_tensor_dense as _pt_dense
except ImportError as exc:
    raise ImportError(
        "Could not import 'fused_attention_per_tensor_dense'. "
        "Compile lserve-kernels first."
    ) from exc

try:
    import omniserve_backend.fused_attention_fine_grained_dense as _fg_dense
except ImportError as exc:
    raise ImportError(
        "Could not import 'fused_attention_fine_grained_dense'. "
        "Compile lserve-kernels first."
    ) from exc

try:
    import omniserve_backend.fused_attention_ctx_pool as _ctx_pool
except ImportError as exc:
    raise ImportError(
        "Could not import 'fused_attention_ctx_pool'. "
        "Compile lserve-kernels first."
    ) from exc


_APPLY_BIAS_ROPE_UPDATE_KV_CACHE_WARMED = False


def warm_apply_bias_rope_update_kv_cache_kernels(
    *,
    head_dim: int = 128,
    tokens_per_block: int = 64,
    device: Optional[torch.device] = None,
) -> None:
    """Force LServe prefill KV-update CUDA modules to load before profiling.

    CUDA's default lazy module loading can defer loading these cubins until the
    first real prefill request.  If that first load occurs while torch profiler
    has CUPTI active, module-load callbacks can crash the process.  This helper
    performs tiny launches against temporary buffers so the cubins are loaded
    before the profiling window starts.
    """
    global _APPLY_BIAS_ROPE_UPDATE_KV_CACHE_WARMED
    if _APPLY_BIAS_ROPE_UPDATE_KV_CACHE_WARMED:
        return
    if not torch.cuda.is_available():
        _APPLY_BIAS_ROPE_UPDATE_KV_CACHE_WARMED = True
        return

    device = device or torch.device("cuda", torch.cuda.current_device())
    num_heads = 2
    num_kv_heads = 2
    num_retrieval_kv_heads = 1
    num_streaming_kv_heads = 1
    qkv_width = (num_heads + 2 * num_kv_heads) * head_dim
    token_bytes_per_path = head_dim  # int8 KV, one KV head per path.
    block_bytes = tokens_per_block * token_bytes_per_path

    qkv = torch.zeros((1, qkv_width), dtype=torch.float16, device=device)
    query_lens = torch.ones(1, dtype=torch.int32, device=device)
    kv_seq_lens = torch.ones(1, dtype=torch.int32, device=device)
    padding_offsets = torch.zeros((1, 1), dtype=torch.int32, device=device)
    retrieval_block_tables = torch.zeros((1, 1), dtype=torch.int32, device=device)
    streaming_block_tables = torch.zeros((1, 1), dtype=torch.int32, device=device)
    retrieval_head_flags = torch.tensor([1, 0], dtype=torch.int32, device=device)
    head_rank_table = torch.zeros(2, dtype=torch.int32, device=device)

    retrieval_k = torch.empty(block_bytes, dtype=torch.uint8, device=device)
    retrieval_v = torch.empty(block_bytes, dtype=torch.uint8, device=device)
    streaming_k = torch.empty(block_bytes, dtype=torch.uint8, device=device)
    streaming_v = torch.empty(block_bytes, dtype=torch.uint8, device=device)
    kv_scale = torch.ones(1, dtype=torch.float32, device=device)

    common_args = (
        query_lens,
        kv_seq_lens,
        padding_offsets,
        retrieval_block_tables,
        streaming_block_tables,
        retrieval_head_flags,
        head_rank_table,
        num_heads,
        num_kv_heads,
        1,  # max_seq_len
        tokens_per_block,
        token_bytes_per_path,
        token_bytes_per_path,
        0,  # sink_size
        1,  # local_size
        0,  # sink_blocks
        1,  # local_blocks
        num_retrieval_kv_heads,
        num_streaming_kv_heads,
        head_dim,
        10000.0,
        1.0,
        1,  # max_position_embeddings
        True,  # neox_rotary_style
        False,  # int4_kv
        False,  # kv_cache_with_zeros
        retrieval_k.data_ptr(),
        retrieval_v.data_ptr(),
        block_bytes,
        block_bytes,
        streaming_k.data_ptr(),
        streaming_v.data_ptr(),
        block_bytes,
        block_bytes,
    )

    try:
        apply_bias_rope_update_kv_cache_fine_grained(qkv.clone(), *common_args)
        apply_bias_rope_update_kv_cache_per_tensor(qkv.clone(), kv_scale, *common_args)
        torch.cuda.synchronize(device)
    finally:
        _APPLY_BIAS_ROPE_UPDATE_KV_CACHE_WARMED = True


def apply_bias_rope_update_kv_cache_per_tensor(
    qkv_proj_act_buffer: torch.Tensor,
    kv_scale_orig_quant: Optional[torch.Tensor],
    query_lens: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    padding_offsets: torch.Tensor,
    retrieval_block_tables: torch.Tensor,
    streaming_block_tables: torch.Tensor,
    retrieval_head_flags: torch.Tensor,
    head_rank_table: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    max_seq_len: int,
    tokens_per_block: int,
    size_per_retrieval_token: int,
    size_per_streaming_token: int,
    sink_size: int,
    local_size: int,
    sink_blocks: int,
    local_blocks: int,
    num_retrieval_kv_heads: int,
    num_streaming_kv_heads: int,
    head_dim: int,
    rope_theta: float,
    rope_scaling_factor: float,
    max_position_embeddings: int,
    neox_rotary_style: bool,
    int4_kv: bool,
    kv_cache_with_zeros: bool,
    retrieval_base_k_ptr: int = 0,
    retrieval_base_v_ptr: int = 0,
    retrieval_bytes_per_block_k: int = 0,
    retrieval_bytes_per_block_v: int = 0,
    streaming_base_k_ptr: int = 0,
    streaming_base_v_ptr: int = 0,
    streaming_bytes_per_block_k: int = 0,
    streaming_bytes_per_block_v: int = 0,
) -> None:
    """Apply bias + RoPE and write quantized KV into paged cache (per-tensor variant).

    Uses per-tensor KV quantization — a single ``kv_scale_orig_quant`` scale
    applies to all cache entries.  Fuses bias-add, rotary positional embedding,
    and KV cache scatter into a single CUDA kernel.

    Args:
        qkv_proj_act_buffer: Fused QKV projection activations.
        kv_scale_orig_quant: Per-tensor scale for KV quantization (float),
            or ``None`` when quantisation is disabled.
        query_lens: Per-sequence query lengths for the packed prefill batch.
        kv_seq_lens: Final per-sequence KV lengths after this prefill step.
        padding_offsets: Padding offsets ``[batch, max_seq_len]``.
        retrieval_block_tables: Retrieval block table for this layer.
        streaming_block_tables: Streaming block table for this layer.
        retrieval_head_flags: Boolean flags indicating retrieval heads.
        head_rank_table: Per-head rank mapping.
        num_heads: Total number of attention heads.
        num_kv_heads: Total number of KV heads.
        max_seq_len: Maximum sequence length in the batch.
        tokens_per_block: Tokens per paged-KV block.
        size_per_retrieval_token: Byte size per retrieval token in KV cache.
        size_per_streaming_token: Byte size per streaming token in KV cache.
        sink_size: Number of sink tokens.
        local_size: Number of local tokens.
        sink_blocks: Number of sink blocks.
        local_blocks: Number of local blocks.
        num_retrieval_kv_heads: Number of retrieval KV heads.
        num_streaming_kv_heads: Number of streaming KV heads.
        head_dim: Head dimension.
        rope_theta: RoPE base frequency.
        rope_scaling_factor: RoPE scaling factor (1.0 for no scaling).
        max_position_embeddings: Maximum position embeddings for RoPE.
        neox_rotary_style: Whether to use GPT-NeoX-style rotary.
        int4_kv: Whether KV cache uses INT4 packing.
        kv_cache_with_zeros: Whether KV cache stores zero points.
    """
    # Convert kv_scale_orig_quant to float if provided (kernel expects float32)
    if kv_scale_orig_quant is not None:
        kv_scale_orig_quant = kv_scale_orig_quant.float()

    _pt_dense.apply_bias_rope_update_kv_cache(
        qkv_proj_act_buffer,
        kv_scale_orig_quant,
        query_lens,
        kv_seq_lens,
        padding_offsets,
        retrieval_block_tables,
        streaming_block_tables,
        retrieval_head_flags,
        head_rank_table,
        num_heads,
        num_kv_heads,
        max_seq_len,
        tokens_per_block,
        size_per_retrieval_token,
        size_per_streaming_token,
        sink_size, local_size,
        sink_blocks, local_blocks,
        num_retrieval_kv_heads,
        num_streaming_kv_heads,
        head_dim,
        rope_theta,
        rope_scaling_factor,
        max_position_embeddings,
        neox_rotary_style,
        int4_kv,
        kv_cache_with_zeros,
        retrieval_base_k_ptr,
        retrieval_base_v_ptr,
        retrieval_bytes_per_block_k,
        retrieval_bytes_per_block_v,
        streaming_base_k_ptr,
        streaming_base_v_ptr,
        streaming_bytes_per_block_k,
        streaming_bytes_per_block_v,
    )


def apply_bias_rope_update_kv_cache_fine_grained(
    qkv_proj_act_buffer: torch.Tensor,
    query_lens: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    padding_offsets: torch.Tensor,
    retrieval_block_tables: torch.Tensor,
    streaming_block_tables: torch.Tensor,
    retrieval_head_flags: torch.Tensor,
    head_rank_table: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    max_seq_len: int,
    tokens_per_block: int,
    size_per_retrieval_token: int,
    size_per_streaming_token: int,
    sink_size: int,
    local_size: int,
    sink_blocks: int,
    local_blocks: int,
    num_retrieval_kv_heads: int,
    num_streaming_kv_heads: int,
    head_dim: int,
    rope_theta: float,
    rope_scaling_factor: float,
    max_position_embeddings: int,
    neox_rotary_style: bool,
    int4_kv: bool,
    kv_cache_with_zeros: bool,
    retrieval_base_k_ptr: int = 0,
    retrieval_base_v_ptr: int = 0,
    retrieval_bytes_per_block_k: int = 0,
    retrieval_bytes_per_block_v: int = 0,
    streaming_base_k_ptr: int = 0,
    streaming_base_v_ptr: int = 0,
    streaming_bytes_per_block_k: int = 0,
    streaming_bytes_per_block_v: int = 0,
) -> None:
    """Apply bias + RoPE and write quantized KV into paged cache (fine-grained variant).

    Uses fine-grained (per-block) KV quantization — no global
    ``kv_scale_orig_quant`` is needed as scales are stored per-block.

    Args:
        qkv_proj_act_buffer: Fused QKV projection activations.
        query_lens: Per-sequence query lengths for the packed prefill batch.
        kv_seq_lens: Final per-sequence KV lengths after this prefill step.
        padding_offsets: Padding offsets ``[batch, max_seq_len]``.
        retrieval_block_tables: Retrieval block table for this layer.
        streaming_block_tables: Streaming block table for this layer.
        retrieval_head_flags: Boolean flags indicating retrieval heads.
        head_rank_table: Per-head rank mapping.
        num_heads: Total number of attention heads.
        num_kv_heads: Total number of KV heads.
        max_seq_len: Maximum sequence length in the batch.
        tokens_per_block: Tokens per paged-KV block.
        size_per_retrieval_token: Byte size per retrieval token in KV cache.
        size_per_streaming_token: Byte size per streaming token in KV cache.
        sink_size: Number of sink tokens.
        local_size: Number of local tokens.
        sink_blocks: Number of sink blocks.
        local_blocks: Number of local blocks.
        num_retrieval_kv_heads: Number of retrieval KV heads.
        num_streaming_kv_heads: Number of streaming KV heads.
        head_dim: Head dimension.
        rope_theta: RoPE base frequency.
        rope_scaling_factor: RoPE scaling factor (1.0 for no scaling).
        max_position_embeddings: Maximum position embeddings for RoPE.
        neox_rotary_style: Whether to use GPT-NeoX-style rotary.
        int4_kv: Whether KV cache uses INT4 packing.
        kv_cache_with_zeros: Whether KV cache stores zero points.
    """
    _fg_dense.apply_bias_rope_update_kv_cache(
        qkv_proj_act_buffer,
        query_lens,
        kv_seq_lens,
        padding_offsets,
        retrieval_block_tables,
        streaming_block_tables,
        retrieval_head_flags,
        head_rank_table,
        num_heads,
        num_kv_heads,
        max_seq_len,
        tokens_per_block,
        size_per_retrieval_token,
        size_per_streaming_token,
        sink_size, local_size,
        sink_blocks, local_blocks,
        num_retrieval_kv_heads,
        num_streaming_kv_heads,
        head_dim,
        rope_theta,
        rope_scaling_factor,
        max_position_embeddings,
        neox_rotary_style,
        int4_kv,
        kv_cache_with_zeros,
        retrieval_base_k_ptr,
        retrieval_base_v_ptr,
        retrieval_bytes_per_block_k,
        retrieval_bytes_per_block_v,
        streaming_base_k_ptr,
        streaming_base_v_ptr,
        streaming_bytes_per_block_k,
        streaming_bytes_per_block_v,
    )


def paged_min_max_pool(
    keys: torch.Tensor,
    retrieval_kv_pointers: torch.Tensor,
    cu_seqlens: torch.Tensor,
    pooling_heads_idx: torch.Tensor,
    max_seqlen: int,
    pooling_size: int,
    page_size: int,
    size_per_retrieval_token: int,
    kv_cache_with_zeros: bool,
    retrieval_base_k_ptr: int = 0,
    retrieval_base_v_ptr: int = 0,
    retrieval_bytes_per_block_k: int = 0,
    retrieval_bytes_per_block_v: int = 0,
) -> None:
    """Paged min-max pooling over KV cache for hierarchical page selection.

    Computes per-sub-chunk min/max statistics over the paged KV cache, used by
    the hierarchical KV page selection mechanism.  Operates in-place on the
    keys tensor.

    Args:
        keys: Key tensor to pool over (written in-place with pooled stats).
        retrieval_kv_pointers: Block table pointers for retrieval KV pages.
        cu_seqlens: Cumulative sequence lengths ``[batch + 1]``.
        pooling_heads_idx: Indices of heads to pool.
        max_seqlen: Maximum sequence length in the batch.
        pooling_size: Number of tokens per sub-chunk (tokens_per_block // sub_chunk_per_block).
        page_size: Number of tokens per paged-KV block.
        size_per_retrieval_token: Byte size per retrieval token in KV cache.
        kv_cache_with_zeros: Whether KV cache stores zero points.
    """
    _ctx_pool.paged_min_max_pool(
        keys,
        retrieval_kv_pointers,
        cu_seqlens,
        pooling_heads_idx,
        max_seqlen,
        pooling_size,
        page_size,
        size_per_retrieval_token,
        kv_cache_with_zeros,
        retrieval_base_k_ptr,
        retrieval_base_v_ptr,
        retrieval_bytes_per_block_k,
        retrieval_bytes_per_block_v,
    )
