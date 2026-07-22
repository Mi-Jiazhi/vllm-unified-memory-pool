"""Typed Python wrappers for LServe fused decode attention CUDA kernels.

Wraps the six decode attention variants (pure_dense, fine_grained_dense,
fine_grained_sparse, per_tensor_dense, per_tensor_sparse) and the
KV page selector extension.
"""

from typing import Optional

import torch

try:
    import omniserve_backend.fused_attention_pure_dense as _pure_dense
except ImportError as exc:
    raise ImportError(
        "Could not import 'fused_attention_pure_dense'. "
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
    import omniserve_backend.fused_attention_fine_grained_sparse as _fg_sparse
except ImportError as exc:
    raise ImportError(
        "Could not import 'fused_attention_fine_grained_sparse'. "
        "Compile lserve-kernels first."
    ) from exc

try:
    import omniserve_backend.lserve_remote_attention as _remote_attention
except ImportError:
    # The standalone remote-attention extension is optional while the full
    # lserve-kernels build can also expose the same symbol from _fg_sparse.
    _remote_attention = _fg_sparse

try:
    import omniserve_backend.fused_attention_per_tensor_dense as _pt_dense
except ImportError as exc:
    raise ImportError(
        "Could not import 'fused_attention_per_tensor_dense'. "
        "Compile lserve-kernels first."
    ) from exc

try:
    import omniserve_backend.fused_attention_per_tensor_sparse as _pt_sparse
except ImportError as exc:
    raise ImportError(
        "Could not import 'fused_attention_per_tensor_sparse'. "
        "Compile lserve-kernels first."
    ) from exc

try:
    import omniserve_backend.fused_attention_selector as _selector
except ImportError as exc:
    raise ImportError(
        "Could not import 'fused_attention_selector'. "
        "Compile lserve-kernels first."
    ) from exc


def _fg_sparse_supports_phase4_flags() -> bool:
    doc = getattr(_fg_sparse.single_query_attention, "__doc__", "") or ""
    return "arg40" in doc or "disable_streaming_heads" in doc


_FG_SPARSE_SUPPORTS_PHASE4_FLAGS = _fg_sparse_supports_phase4_flags()


def _call_fg_sparse_single_query_attention(*args: object) -> torch.Tensor:
    include_current_token = True
    disable_streaming_heads = False
    base_args = args
    if (
        len(args) >= 2
        and isinstance(args[-2], bool)
        and isinstance(args[-1], bool)
    ):
        include_current_token = args[-2]
        disable_streaming_heads = args[-1]
        base_args = args[:-2]

    if _FG_SPARSE_SUPPORTS_PHASE4_FLAGS:
        return _fg_sparse.single_query_attention(
            *base_args, include_current_token, disable_streaming_heads,
        )
    if include_current_token and not disable_streaming_heads:
        return _fg_sparse.single_query_attention(*base_args)
    raise RuntimeError(
        "LServe fine-grained sparse attention extension does not expose "
        "Phase-4 partial-attention flags. Rebuild "
        "omniserve_backend.fused_attention_fine_grained_sparse from the "
        "updated Lserve/omniserve/kernels sources."
    )


def pure_dense_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_pointers: torch.Tensor,
    lengths_per_sample: torch.Tensor,
    alibi_slopes: Optional[torch.Tensor],
    memory_max_len: int,
    tokens_per_block: int,
    size_per_token: int,
    timestep: int,
    rotary_embedding_dim: int,
    rotary_base: float,
    neox_rotary_style: bool,
    int4_kv: bool,
    kv_cache_with_zeros: bool,
    base_k_ptr: int = 0,
    base_v_ptr: int = 0,
    bytes_per_block_k: int = 0,
    bytes_per_block_v: int = 0,
) -> torch.Tensor:
    """Pure dense single-query decode attention (no head sparsity).

    All heads attend to all KV pages.  Simplest variant — single block table,
    no retrieval/streaming split.

    Returns:
        Attention output tensor ``[batch, num_heads, head_dim]``.
    """
    return _pure_dense.single_query_attention(
        q, k, v,
        kv_pointers,
        lengths_per_sample,
        alibi_slopes,
        memory_max_len,
        tokens_per_block,
        size_per_token,
        timestep,
        rotary_embedding_dim,
        rotary_base,
        neox_rotary_style,
        int4_kv,
        kv_cache_with_zeros,
        base_k_ptr,
        base_v_ptr,
        bytes_per_block_k,
        bytes_per_block_v,
    )


def fine_grained_dense_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    retrieval_block_tables: torch.Tensor,
    streaming_block_tables: torch.Tensor,
    retrieval_head_flags: torch.Tensor,
    head_rank_table: torch.Tensor,
    lengths_per_sample: torch.Tensor,
    alibi_slopes: Optional[torch.Tensor],
    memory_max_len: int,
    tokens_per_block: int,
    size_per_retrieval_token: int,
    size_per_streaming_token: int,
    sink_size: int,
    local_size: int,
    sink_blocks: int,
    local_blocks: int,
    num_retrieval_kv_heads: int,
    num_streaming_kv_heads: int,
    timestep: int,
    rotary_embedding_dim: int,
    rotary_base: float,
    rope_scaling_factor: float,
    neox_rotary_style: bool,
    int4_kv: bool,
    kv_cache_with_zeros: bool,
    multiblock_switch: int = 2048,
    retrieval_base_k_ptr: int = 0,
    retrieval_base_v_ptr: int = 0,
    retrieval_bytes_per_block_k: int = 0,
    retrieval_bytes_per_block_v: int = 0,
    streaming_base_k_ptr: int = 0,
    streaming_base_v_ptr: int = 0,
    streaming_bytes_per_block_k: int = 0,
    streaming_bytes_per_block_v: int = 0,
    include_current_token: bool = True,
    disable_streaming_heads: bool = False,
) -> torch.Tensor:
    """Fine-grained dense decode attention with dual retrieval/streaming block tables.

    Retrieval heads attend to all retrieval KV pages; streaming heads attend
    only to sink + local pages.  Fine-grained INT4/INT8 KV quantization with
    per-block min/max statistics.

    Returns:
        Attention output tensor ``[batch, num_heads, head_dim]``.
    """
    return _fg_dense.single_query_attention(
        q, k, v,
        retrieval_block_tables,
        streaming_block_tables,
        retrieval_head_flags,
        head_rank_table,
        lengths_per_sample,
        alibi_slopes,
        memory_max_len,
        tokens_per_block,
        size_per_retrieval_token,
        size_per_streaming_token,
        sink_size, local_size,
        sink_blocks, local_blocks,
        num_retrieval_kv_heads,
        num_streaming_kv_heads,
        timestep,
        rotary_embedding_dim,
        rotary_base,
        rope_scaling_factor,
        neox_rotary_style,
        int4_kv,
        kv_cache_with_zeros,
        multiblock_switch,
        retrieval_base_k_ptr,
        retrieval_base_v_ptr,
        retrieval_bytes_per_block_k,
        retrieval_bytes_per_block_v,
        streaming_base_k_ptr,
        streaming_base_v_ptr,
        streaming_bytes_per_block_k,
        streaming_bytes_per_block_v,
    )


def fine_grained_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    retrieval_block_tables: torch.Tensor,
    streaming_block_tables: torch.Tensor,
    retrieval_head_flags: torch.Tensor,
    head_rank_table: torch.Tensor,
    dynamic_sparse_page_idxes: torch.Tensor,
    lengths_per_sample: torch.Tensor,
    alibi_slopes: Optional[torch.Tensor],
    memory_max_len: int,
    tokens_per_block: int,
    size_per_retrieval_token: int,
    size_per_streaming_token: int,
    sink_size: int,
    local_size: int,
    sink_blocks: int,
    local_blocks: int,
    num_retrieval_kv_heads: int,
    num_streaming_kv_heads: int,
    timestep: int,
    rotary_embedding_dim: int,
    rotary_base: float,
    rope_scaling_factor: float,
    neox_rotary_style: bool,
    int4_kv: bool,
    kv_cache_with_zeros: bool,
    sub_chunk_size: int,
    hidden_dim_per_retrieval_token: int,
    multiblock_switch: int,
    retrieval_base_k_ptr: int = 0,
    retrieval_base_v_ptr: int = 0,
    retrieval_bytes_per_block_k: int = 0,
    retrieval_bytes_per_block_v: int = 0,
    streaming_base_k_ptr: int = 0,
    streaming_base_v_ptr: int = 0,
    streaming_bytes_per_block_k: int = 0,
    streaming_bytes_per_block_v: int = 0,
    include_current_token: bool = True,
    disable_streaming_heads: bool = False,
) -> torch.Tensor:
    """Fine-grained sparse decode attention with dynamic top-k page selection.

    Same as fine_grained_dense but retrieval heads attend only to
    dynamically selected top-k KV pages (plus sink + local).

    Returns:
        Attention output tensor ``[batch, num_heads, head_dim]``.
    """
    return _call_fg_sparse_single_query_attention(
        q, k, v,
        retrieval_block_tables,
        streaming_block_tables,
        retrieval_head_flags,
        head_rank_table,
        dynamic_sparse_page_idxes,
        lengths_per_sample,
        alibi_slopes,
        memory_max_len,
        tokens_per_block,
        size_per_retrieval_token,
        size_per_streaming_token,
        sink_size, local_size,
        sink_blocks, local_blocks,
        num_retrieval_kv_heads,
        num_streaming_kv_heads,
        timestep,
        rotary_embedding_dim,
        rotary_base,
        rope_scaling_factor,
        neox_rotary_style,
        int4_kv,
        kv_cache_with_zeros,
        sub_chunk_size,
        hidden_dim_per_retrieval_token,
        multiblock_switch,
        retrieval_base_k_ptr,
        retrieval_base_v_ptr,
        retrieval_bytes_per_block_k,
        retrieval_bytes_per_block_v,
        streaming_base_k_ptr,
        streaming_base_v_ptr,
        streaming_bytes_per_block_k,
        streaming_bytes_per_block_v,
        None,  # output_lse (not needed for non-LSE variant)
        include_current_token,
        disable_streaming_heads,
    )


def fine_grained_sparse_attention_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    retrieval_block_tables: torch.Tensor,
    streaming_block_tables: torch.Tensor,
    retrieval_head_flags: torch.Tensor,
    head_rank_table: torch.Tensor,
    dynamic_sparse_page_idxes: torch.Tensor,
    lengths_per_sample: torch.Tensor,
    alibi_slopes: Optional[torch.Tensor],
    memory_max_len: int,
    tokens_per_block: int,
    size_per_retrieval_token: int,
    size_per_streaming_token: int,
    sink_size: int,
    local_size: int,
    sink_blocks: int,
    local_blocks: int,
    num_retrieval_kv_heads: int,
    num_streaming_kv_heads: int,
    timestep: int,
    rotary_embedding_dim: int,
    rotary_base: float,
    rope_scaling_factor: float,
    neox_rotary_style: bool,
    int4_kv: bool,
    kv_cache_with_zeros: bool,
    sub_chunk_size: int,
    hidden_dim_per_retrieval_token: int,
    multiblock_switch: int,
    retrieval_base_k_ptr: int = 0,
    retrieval_base_v_ptr: int = 0,
    retrieval_bytes_per_block_k: int = 0,
    retrieval_bytes_per_block_v: int = 0,
    streaming_base_k_ptr: int = 0,
    streaming_base_v_ptr: int = 0,
    streaming_bytes_per_block_k: int = 0,
    streaming_bytes_per_block_v: int = 0,
    include_current_token: bool = True,
    disable_streaming_heads: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fine-grained sparse decode attention returning output and LSE.

    LSE shape is ``[num_heads, batch]`` and is compatible with vLLM's
    ``merge_attn_states`` helper for Phase 4 split attention.
    """
    if disable_streaming_heads:
        lse = torch.full(
            (q.shape[1], q.shape[0]),
            float("-inf"),
            dtype=torch.float32,
            device=q.device,
        )
    else:
        lse = torch.empty(
            (q.shape[1], q.shape[0]), dtype=torch.float32, device=q.device,
        )
    output = _call_fg_sparse_single_query_attention(
        q, k, v,
        retrieval_block_tables,
        streaming_block_tables,
        retrieval_head_flags,
        head_rank_table,
        dynamic_sparse_page_idxes,
        lengths_per_sample,
        alibi_slopes,
        memory_max_len,
        tokens_per_block,
        size_per_retrieval_token,
        size_per_streaming_token,
        sink_size, local_size,
        sink_blocks, local_blocks,
        num_retrieval_kv_heads,
        num_streaming_kv_heads,
        timestep,
        rotary_embedding_dim,
        rotary_base,
        rope_scaling_factor,
        neox_rotary_style,
        int4_kv,
        kv_cache_with_zeros,
        sub_chunk_size,
        hidden_dim_per_retrieval_token,
        multiblock_switch,
        retrieval_base_k_ptr,
        retrieval_base_v_ptr,
        retrieval_bytes_per_block_k,
        retrieval_bytes_per_block_v,
        streaming_base_k_ptr,
        streaming_base_v_ptr,
        streaming_bytes_per_block_k,
        streaming_bytes_per_block_v,
        lse,
        include_current_token,
        disable_streaming_heads,
    )
    return output, lse


def fine_grained_remote_attention(
    q: torch.Tensor,
    remote_pages: torch.Tensor,
    row_head_offsets: torch.Tensor,
    row_head_lengths: torch.Tensor,
    retrieval_head_flags: torch.Tensor,
    head_rank_table: torch.Tensor,
    *,
    num_kv_heads: int,
    tokens_per_block: int,
    kv_tensor_block_bytes: int,
    minmax_stats_bytes: int,
    int4_kv: bool = False,
    kv_cache_with_zeros: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remote-only LServe fine-grained attention over staged KV pages.

    Args:
        q: Query tensor ``[batch, num_heads, head_dim]``.
        remote_pages: Contiguous staged LServe raw pages
            ``[total_remote_pages, page_size_bytes]``.
        row_head_offsets: Int32 page offsets into ``remote_pages`` with shape
            ``[batch * num_heads + 1]``. Pages for each row/head must be stored
            contiguously or point to a shared contiguous row segment.
        row_head_lengths: Int32 remote token counts for each row/head, shape
            ``[batch * num_heads]``.
        retrieval_head_flags: Int32 flags marking query heads that should run
            retrieval attention, shape ``[num_heads]``.
        head_rank_table: Int32 map from query head to compact retrieval KV head
            rank, shape ``[num_heads]``.

    Returns:
        ``(output, lse)`` where output has shape ``[batch, num_heads, head_dim]``
        and lse has shape ``[num_heads, batch]`` for merge_attn_states.
    """
    return _remote_attention.remote_single_query_attention(
        q,
        remote_pages,
        row_head_offsets,
        row_head_lengths,
        retrieval_head_flags,
        head_rank_table,
        num_kv_heads,
        tokens_per_block,
        kv_tensor_block_bytes,
        minmax_stats_bytes,
        int4_kv,
        kv_cache_with_zeros,
    )


def per_tensor_dense_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_scale_quant_orig: torch.Tensor,
    kv_scale_orig_quant: torch.Tensor,
    retrieval_block_tables: torch.Tensor,
    streaming_block_tables: torch.Tensor,
    retrieval_head_flags: torch.Tensor,
    head_rank_table: torch.Tensor,
    lengths_per_sample: torch.Tensor,
    alibi_slopes: Optional[torch.Tensor],
    memory_max_len: int,
    tokens_per_block: int,
    size_per_retrieval_token: int,
    size_per_streaming_token: int,
    sink_size: int,
    local_size: int,
    sink_blocks: int,
    local_blocks: int,
    num_retrieval_kv_heads: int,
    num_streaming_kv_heads: int,
    timestep: int,
    rotary_embedding_dim: int,
    rotary_base: float,
    rope_scaling_factor: float,
    neox_rotary_style: bool,
    int4_kv: bool,
    kv_cache_with_zeros: bool,
    multiblock_switch: int = 2048,
    retrieval_base_k_ptr: int = 0,
    retrieval_base_v_ptr: int = 0,
    retrieval_bytes_per_block_k: int = 0,
    retrieval_bytes_per_block_v: int = 0,
    streaming_base_k_ptr: int = 0,
    streaming_base_v_ptr: int = 0,
    streaming_bytes_per_block_k: int = 0,
    streaming_bytes_per_block_v: int = 0,
    include_current_token: bool = True,
    disable_streaming_heads: bool = False,
) -> torch.Tensor:
    """Per-tensor dense decode attention with dual block tables and KV dequant scales.

    Uses per-tensor KV quantization scales (single scale for entire KV cache)
    instead of fine-grained per-block statistics.

    Returns:
        Attention output tensor ``[batch, num_heads, head_dim]``.
    """
    return _pt_dense.single_query_attention(
        q, k, v,
        kv_scale_quant_orig,
        kv_scale_orig_quant,
        retrieval_block_tables,
        streaming_block_tables,
        retrieval_head_flags,
        head_rank_table,
        lengths_per_sample,
        alibi_slopes,
        memory_max_len,
        tokens_per_block,
        size_per_retrieval_token,
        size_per_streaming_token,
        sink_size, local_size,
        sink_blocks, local_blocks,
        num_retrieval_kv_heads,
        num_streaming_kv_heads,
        timestep,
        rotary_embedding_dim,
        rotary_base,
        rope_scaling_factor,
        neox_rotary_style,
        int4_kv,
        kv_cache_with_zeros,
        multiblock_switch,
        retrieval_base_k_ptr,
        retrieval_base_v_ptr,
        retrieval_bytes_per_block_k,
        retrieval_bytes_per_block_v,
        streaming_base_k_ptr,
        streaming_base_v_ptr,
        streaming_bytes_per_block_k,
        streaming_bytes_per_block_v,
    )


def per_tensor_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_scale_quant_orig: torch.Tensor,
    kv_scale_orig_quant: torch.Tensor,
    retrieval_block_tables: torch.Tensor,
    streaming_block_tables: torch.Tensor,
    retrieval_head_flags: torch.Tensor,
    head_rank_table: torch.Tensor,
    dynamic_sparse_page_idxes: torch.Tensor,
    lengths_per_sample: torch.Tensor,
    alibi_slopes: Optional[torch.Tensor],
    memory_max_len: int,
    tokens_per_block: int,
    size_per_retrieval_token: int,
    size_per_streaming_token: int,
    sink_size: int,
    local_size: int,
    sink_blocks: int,
    local_blocks: int,
    num_retrieval_kv_heads: int,
    num_streaming_kv_heads: int,
    timestep: int,
    rotary_embedding_dim: int,
    rotary_base: float,
    rope_scaling_factor: float,
    neox_rotary_style: bool,
    int4_kv: bool,
    kv_cache_with_zeros: bool,
    sub_chunk_size: int,
    hidden_dim_per_retrieval_token: int,
    multiblock_switch: int,
    retrieval_base_k_ptr: int = 0,
    retrieval_base_v_ptr: int = 0,
    retrieval_bytes_per_block_k: int = 0,
    retrieval_bytes_per_block_v: int = 0,
    streaming_base_k_ptr: int = 0,
    streaming_base_v_ptr: int = 0,
    streaming_bytes_per_block_k: int = 0,
    streaming_bytes_per_block_v: int = 0,
    include_current_token: bool = True,
    disable_streaming_heads: bool = False,
) -> torch.Tensor:
    """Per-tensor sparse decode attention with dynamic top-k page selection.

    Combines per-tensor KV quantization scales with dynamic sparsity —
    retrieval heads attend only to selected top-k KV pages.

    Returns:
        Attention output tensor ``[batch, num_heads, head_dim]``.
    """
    return _pt_sparse.single_query_attention(
        q, k, v,
        kv_scale_quant_orig,
        kv_scale_orig_quant,
        retrieval_block_tables,
        streaming_block_tables,
        retrieval_head_flags,
        head_rank_table,
        dynamic_sparse_page_idxes,
        lengths_per_sample,
        alibi_slopes,
        memory_max_len,
        tokens_per_block,
        size_per_retrieval_token,
        size_per_streaming_token,
        sink_size, local_size,
        sink_blocks, local_blocks,
        num_retrieval_kv_heads,
        num_streaming_kv_heads,
        timestep,
        rotary_embedding_dim,
        rotary_base,
        rope_scaling_factor,
        neox_rotary_style,
        int4_kv,
        kv_cache_with_zeros,
        sub_chunk_size,
        hidden_dim_per_retrieval_token,
        multiblock_switch,
        retrieval_base_k_ptr,
        retrieval_base_v_ptr,
        retrieval_bytes_per_block_k,
        retrieval_bytes_per_block_v,
        streaming_base_k_ptr,
        streaming_base_v_ptr,
        streaming_bytes_per_block_k,
        streaming_bytes_per_block_v,
    )


def build_selector_stats_pointer_table(
    max_logical_pages: torch.Tensor,
    stats_base_ptrs: torch.Tensor,
    stats_pages: torch.Tensor,
    valid_req_rows: torch.Tensor,
    stats_bytes: int,
    num_table_pages: int,
) -> torch.Tensor:
    """Build ``[batch, pages]`` sidecar stats pointer table.

    Newer selector extensions provide a fused CUDA kernel.  The Python fallback
    keeps older prebuilt extensions usable until ``lserve-kernels`` is rebuilt.
    """
    builder = getattr(_selector, "build_selector_stats_pointer_table", None)
    if builder is not None:
        return builder(
            max_logical_pages.contiguous(),
            stats_base_ptrs.contiguous(),
            stats_pages.contiguous(),
            valid_req_rows.contiguous(),
            stats_bytes,
            num_table_pages,
        )

    page_ids = torch.arange(
        num_table_pages,
        device=max_logical_pages.device,
        dtype=torch.int64,
    )
    pointer_values = stats_base_ptrs.unsqueeze(1) + page_ids.unsqueeze(0) * stats_bytes
    valid_mask = (
        (page_ids.unsqueeze(0) < max_logical_pages.unsqueeze(1))
        & (page_ids.unsqueeze(0) < stats_pages.unsqueeze(1))
        & valid_req_rows.unsqueeze(1)
    )
    return torch.where(
        valid_mask,
        pointer_values,
        torch.zeros((), device=max_logical_pages.device, dtype=torch.int64),
    ).contiguous()



def page_selector(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    retrieval_block_tables: torch.Tensor,
    retrieval_stats_pointers: Optional[torch.Tensor],
    streaming_block_tables: torch.Tensor,
    retrieval_head_flags: torch.Tensor,
    head_rank_table: torch.Tensor,
    selected_page_idx: Optional[torch.Tensor],
    lengths_per_sample: torch.Tensor,
    alibi_slopes: Optional[torch.Tensor],
    memory_max_len: int,
    tokens_per_block: int,
    size_per_retrieval_token: int,
    size_per_streaming_token: int,
    sink_size: int,
    local_size: int,
    sink_blocks: int,
    local_blocks: int,
    num_retrieval_kv_heads: int,
    num_streaming_kv_heads: int,
    timestep: int,
    rotary_embedding_dim: int,
    rotary_base: float,
    rope_scaling_factor: float,
    neox_rotary_style: bool,
    int4_kv: bool,
    kv_cache_with_zeros: bool,
    sub_chunk_size: int,
    hidden_dim_per_retrieval_token: int,
    multiblock_switch: int,
    retrieval_base_k_ptr: int = 0,
    retrieval_base_v_ptr: int = 0,
    retrieval_bytes_per_block_k: int = 0,
    retrieval_bytes_per_block_v: int = 0,
    streaming_base_k_ptr: int = 0,
    streaming_base_v_ptr: int = 0,
    streaming_bytes_per_block_k: int = 0,
    streaming_bytes_per_block_v: int = 0,
    include_current_token: bool = True,
    disable_streaming_heads: bool = False,
) -> torch.Tensor:
    """KV page selector — computes per-sub-chunk attention statistics for top-k page selection.

    Returns per-page statistics that are used to select the most important KV
    pages for sparse retrieval-head attention.

    Returns:
        Page statistics tensor ``[batch, num_heads, padded_num_sub_chunks]``.
    """
    return _selector.single_query_page_selector(
        q, k, v,
        retrieval_block_tables,
        retrieval_stats_pointers,
        streaming_block_tables,
        retrieval_head_flags,
        head_rank_table,
        selected_page_idx,
        lengths_per_sample,
        alibi_slopes,
        memory_max_len,
        tokens_per_block,
        size_per_retrieval_token,
        size_per_streaming_token,
        sink_size, local_size,
        sink_blocks, local_blocks,
        num_retrieval_kv_heads,
        num_streaming_kv_heads,
        timestep,
        rotary_embedding_dim,
        rotary_base,
        rope_scaling_factor,
        neox_rotary_style,
        int4_kv,
        kv_cache_with_zeros,
        sub_chunk_size,
        hidden_dim_per_retrieval_token,
        multiblock_switch,
        retrieval_base_k_ptr,
        retrieval_base_v_ptr,
        retrieval_bytes_per_block_k,
        retrieval_bytes_per_block_v,
        streaming_base_k_ptr,
        streaming_base_v_ptr,
        streaming_bytes_per_block_k,
        streaming_bytes_per_block_v,
    )
