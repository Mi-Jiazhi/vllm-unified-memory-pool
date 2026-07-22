# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone sparse-attention configuration helpers for LServe."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch

logger = logging.getLogger(__name__)

CtxSparseMode = Literal["dense", "token_sparse", "block_sparse"]
DecSparseMode = Literal["dense", "sparse", "pure_dense"]
KVQuantGranularity = Literal["fine_grained", "per_tensor"]


def _validate_mode(value: str, allowed: set[str], field_name: str) -> None:
    """Validate that a config mode string is one of the supported values."""
    if value not in allowed:
        allowed_values = ", ".join(sorted(allowed))
        raise ValueError(
            f"Invalid {field_name!s}: {value!r}. Expected one of: {allowed_values}."
        )


def _normalize_head_tensor(
    full_attention_heads: torch.Tensor,
    num_layers: int,
    num_kv_heads: int,
) -> torch.Tensor:
    """Normalize and validate the retrieval-head classification tensor."""
    tensor = torch.as_tensor(full_attention_heads, dtype=torch.int32)
    expected_shape = (num_layers, num_kv_heads)
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"full_attention_heads must have shape {expected_shape}, but got {tuple(tensor.shape)}."
        )

    if not torch.all((tensor == 0) | (tensor == 1)):
        raise ValueError(
            "full_attention_heads must contain only 0/1 values, where 1=retrieval and 0=streaming."
        )
    return tensor.contiguous()


def _parse_head_value(value: str, line_no: int, head_idx: int) -> float:
    """Parse one TSV cell as a float importance score in [0, 1].

    Accepts both binary (0/1) and continuous float values.  When
    ``static_sparsity`` is used, the raw scores will be binarized later
    by :func:`_sparsify_attention_heads`.
    """
    try:
        numeric_value = float(value)
    except ValueError as exc:
        raise ValueError(
            f"full_attention_heads TSV contains a non-numeric value at line {line_no}, head {head_idx}: {value!r}."
        ) from exc

    if not (0.0 <= numeric_value <= 1.0):
        # Match OmniServe: silently clamp out-of-range values (e.g. FP
        # noise producing tiny negatives like -9.25e-05) instead of
        # rejecting them.  This mirrors ``np.clip(values, 0, 1)``.
        numeric_value = max(0.0, min(1.0, numeric_value))
    return numeric_value


def _sparsify_attention_heads(
    scores: torch.Tensor,
    static_sparsity: float,
) -> torch.Tensor:
    """Binarize continuous [0,1] importance scores with deterministic tie-breaks.

    We prune the globally lowest-scoring heads according to
    ``static_sparsity``. When multiple heads have identical scores, we break
    ties by their flattened index so prefill/decode produce identical splits.
    """
    scores = scores.float().contiguous()
    flat_scores = scores.flatten()
    total_heads = flat_scores.numel()

    if static_sparsity >= 1.0:
        prune_count = total_heads
    elif static_sparsity <= 0.0:
        prune_count = 0
    else:
        prune_count = int(static_sparsity * total_heads)

    binary = torch.ones_like(flat_scores, dtype=torch.int32)
    if prune_count > 0:
        # Sort by (score, flattened_index) so equal-score heads are split in a
        # deterministic order across different processes.
        sorted_pairs = sorted(
            enumerate(flat_scores.tolist()),
            key=lambda item: (item[1], item[0]),
        )
        prune_indices = [flat_index for flat_index, _ in sorted_pairs[:prune_count]]
        binary[prune_indices] = 0
    binary = binary.view_as(scores)
    actual_sparsity = 1.0 - binary.float().mean().item()
    logger.info("LServe head sparsification: requested=%.4f, actual=%.4f",
                static_sparsity, actual_sparsity)
    return binary


@dataclass(frozen=True, kw_only=True)
class CtxAttnConfig:
    """Configuration for LServe prefill/context attention behavior."""

    sparse_context_mode: CtxSparseMode = "dense"

    def __post_init__(self) -> None:
        """Validate the configured sparse prefill mode."""
        _validate_mode(
            self.sparse_context_mode,
            {"dense", "token_sparse", "block_sparse"},
            "sparse_context_mode",
        )


@dataclass(frozen=True, kw_only=True)
class DecAttnConfig:
    """Configuration for LServe decode attention and KV quantization mode."""

    sparse_decode_mode: DecSparseMode = "dense"
    kv_quant_granularity: KVQuantGranularity = "fine_grained"
    kv_dtype: Literal["int4", "int8"] = "int4"
    tokens_per_block: int = 64
    sub_chunk_size: int = 16
    dec_sink_token: int = 128
    dec_local_token: int = 256
    dynamic_sparse_token_budget: int = 4096

    def __post_init__(self) -> None:
        """Validate the configured sparse decode and KV quantization modes."""
        _validate_mode(
            self.sparse_decode_mode,
            {"dense", "sparse", "pure_dense"},
            "sparse_decode_mode",
        )
        _validate_mode(
            self.kv_quant_granularity,
            {"fine_grained", "per_tensor"},
            "kv_quant_granularity",
        )
        _validate_mode(
            self.kv_dtype,
            {"int4", "int8"},
            "kv_dtype",
        )
        if self.tokens_per_block <= 0:
            raise ValueError(
                f"tokens_per_block must be positive, got {self.tokens_per_block}."
            )
        if self.sub_chunk_size <= 0:
            raise ValueError(
                f"sub_chunk_size must be positive, got {self.sub_chunk_size}."
            )
        if self.dec_sink_token < 0:
            raise ValueError(
                f"dec_sink_token must be non-negative, got {self.dec_sink_token}."
            )
        if self.dec_local_token < 0:
            raise ValueError(
                f"dec_local_token must be non-negative, got {self.dec_local_token}."
            )
        if self.dynamic_sparse_token_budget < 0:
            raise ValueError(
                f"dynamic_sparse_token_budget must be non-negative, got "
                f"{self.dynamic_sparse_token_budget}."
            )


@dataclass(frozen=True, kw_only=True)
class SpAttnConfig:
    """Static LServe sparse-attention configuration loaded from TSV data."""

    num_layers: int
    num_kv_heads: int
    full_attention_heads: torch.Tensor
    ctx_attn_config: CtxAttnConfig = field(default_factory=CtxAttnConfig)
    dec_attn_config: DecAttnConfig = field(default_factory=DecAttnConfig)
    full_attention_heads_file: str | None = None

    def __post_init__(self) -> None:
        """Validate and normalize the retrieval-head classification tensor."""
        normalized = _normalize_head_tensor(
            self.full_attention_heads,
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
        )
        object.__setattr__(self, "full_attention_heads", normalized)

    @classmethod
    def from_tsv(
        cls,
        full_attention_heads_file: str | Path,
        num_layers: int,
        num_kv_heads: int,
        *,
        static_sparsity: float = 0.0,
        ctx_attn_config: CtxAttnConfig | None = None,
        dec_attn_config: DecAttnConfig | None = None,
    ) -> "SpAttnConfig":
        """Load retrieval-head classifications from a TSV file.

        When ``static_sparsity`` == 0 the TSV file is **ignored** and all
        heads are marked as retrieval (all-ones), matching the original
        OmniServe behaviour.  When ``static_sparsity`` > 0 the file may
        contain continuous importance scores in [0, 1] which are binarized
        via quantile thresholding.
        """
        tsv_path = Path(full_attention_heads_file)

        # ---- sparsity == 0: skip TSV, mark every head as retrieval ----
        # Mirrors OmniServe (attn_config.py L140-142): when sparsity is
        # zero there is nothing to prune, so all heads stay retrieval.
        if static_sparsity == 0.0:
            logger.info(
                "static_sparsity is 0 — ignoring TSV file and treating all %d×%d heads as retrieval (all-ones).",
                num_layers,
                num_kv_heads,
            )
            head_tensor = torch.ones(
                num_layers, num_kv_heads, dtype=torch.int32,
            )
            return cls(
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                full_attention_heads=head_tensor,
                ctx_attn_config=ctx_attn_config or CtxAttnConfig(),
                dec_attn_config=dec_attn_config or DecAttnConfig(),
                full_attention_heads_file=str(tsv_path),
            )

        # ---- sparsity > 0: load and binarize importance scores ----
        if not tsv_path.is_file():
            raise FileNotFoundError(
                f"full_attention_heads TSV file not found: {tsv_path}"
            )

        rows: list[list[float]] = []
        for line_no, raw_line in enumerate(tsv_path.read_text().splitlines(), start=1):
            stripped_line = raw_line.strip()
            if not stripped_line:
                continue

            values = stripped_line.split("\t")
            if len(values) != num_kv_heads:
                raise ValueError(
                    f"Each full_attention_heads TSV row must contain exactly {num_kv_heads} columns, but line {line_no} contained {len(values)}."
                )
            rows.append(
                [
                    _parse_head_value(value, line_no, head_idx)
                    for head_idx, value in enumerate(values)
                ]
            )

        if len(rows) != num_layers:
            raise ValueError(
                f"full_attention_heads TSV must contain exactly {num_layers} non-empty rows, but found {len(rows)}."
            )

        raw_tensor = torch.tensor(rows, dtype=torch.float32)
        head_tensor = _sparsify_attention_heads(raw_tensor, static_sparsity)

        return cls(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            full_attention_heads=head_tensor,
            ctx_attn_config=ctx_attn_config or CtxAttnConfig(),
            dec_attn_config=dec_attn_config or DecAttnConfig(),
            full_attention_heads_file=str(tsv_path),
        )

    def get_retrieval_head_count(self, layer_idx: int) -> int:
        """Return the number of retrieval heads in the requested layer."""
        return int(self.full_attention_heads[layer_idx].sum().item())

    def get_streaming_head_count(self, layer_idx: int) -> int:
        """Return the number of streaming heads in the requested layer."""
        return self.num_kv_heads - self.get_retrieval_head_count(layer_idx)

    def is_retrieval_head(self, layer_idx: int, head_idx: int) -> bool:
        """Return whether a specific KV head is marked as a retrieval head."""
        return bool(self.full_attention_heads[layer_idx, head_idx].item())
