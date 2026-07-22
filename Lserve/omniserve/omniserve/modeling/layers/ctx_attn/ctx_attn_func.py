import torch
from itertools import count
from block_sparse_attn import (
    token_streaming_attn_func,
    block_streaming_attn_func,
)

from vllm.vllm_flash_attn import (
    fa_version_unsupported_reason,
    flash_attn_varlen_func,
    is_fa_version_supported,
)
from vllm.v1.attention.backends.fa_utils import get_flash_attn_version


def _normalize_sparse_input(values, *, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(values, device=device, dtype=torch.int32).reshape(-1)


def attention_wrapper(
    q_unpad, k_unpad, v_unpad,
    cu_seqlens_q, cu_seqlens_k,
    max_seqlen_q, max_seqlen_k,
    dropout_p=0.0, causal=True,
    head_mask_type = None,
    streaming_info = None,
):
    if head_mask_type is not None and streaming_info is not None:
        attn_output = token_static_sparse_attn(
                        q_unpad, k_unpad, v_unpad,
                        cu_seqlens_q, cu_seqlens_k,
                        max_seqlen_q, max_seqlen_k,
                        head_mask_type, streaming_info
                    )
    else: #dense case
        attn_output = dense_context_attn(
                        q_unpad, k_unpad, v_unpad,
                        cu_seqlens_q, cu_seqlens_k,
                        max_seqlen_q, max_seqlen_k,
                        dropout_p, causal
                    )
    return attn_output
        
def dense_context_attn(
    q_unpad, k_unpad, v_unpad,
    cu_seqlens_q, cu_seqlens_k,
    max_seqlen_q, max_seqlen_k,
    dropout_p, causal
):
    fa_version = get_flash_attn_version()
    attn_output = flash_attn_varlen_func(
                q=q_unpad,
                k=k_unpad,
                v=v_unpad,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_k=max_seqlen_k,
                dropout_p=dropout_p,
                causal=causal,
                fa_version=fa_version,
            )
    return attn_output

def block_static_sparse_attn(
    q_unpad, k_unpad, v_unpad,
    cu_seqlens_q, cu_seqlens_k,
    max_seqlen_q, max_seqlen_k,
    head_mask_type, streaming_info
):
    head_mask_type = _normalize_sparse_input(head_mask_type, device=q_unpad.device)
    streaming_info = _normalize_sparse_input(streaming_info, device=q_unpad.device)
    attn_output = block_streaming_attn_func(
                q_unpad, k_unpad, v_unpad,
                cu_seqlens_q, cu_seqlens_k,
                head_mask_type, streaming_info,
                max_seqlen_q, max_seqlen_k,
                p_dropout=0.0,
            )
    return attn_output

def token_static_sparse_attn(
    q_unpad, k_unpad, v_unpad,
    cu_seqlens_q, cu_seqlens_k,
    max_seqlen_q, max_seqlen_k,
    head_mask_type, streaming_info
):
    head_mask_type = _normalize_sparse_input(head_mask_type, device=q_unpad.device)
    streaming_info = _normalize_sparse_input(streaming_info, device=q_unpad.device)
    attn_output = token_streaming_attn_func(
                q_unpad, k_unpad, v_unpad,
                cu_seqlens_q, cu_seqlens_k,
                head_mask_type, streaming_info,
                max_seqlen_q, max_seqlen_k,
            )
    return attn_output
