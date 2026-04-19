# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import torch

from vllm.lserve.attn_config import SpAttnConfig

pytestmark = pytest.mark.cpu_test


def _write_tsv(path: Path, rows: Sequence[Sequence[float | int]]) -> Path:
    _ = path.write_text("\n".join("\t".join(map(str, row)) for row in rows) + "\n")
    return path


def _reference_omniserve_head_mask(
    raw_scores: list[list[float]],
    *,
    static_sparsity: float,
) -> torch.Tensor:
    scores = np.clip(np.asarray(raw_scores, dtype=float), 0, 1)
    if static_sparsity == 0:
        return torch.ones(scores.shape, dtype=torch.int32)

    threshold = np.quantile(scores, static_sparsity)
    if static_sparsity >= 1:
        threshold = 2
    if static_sparsity <= 0:
        threshold = -1
    return torch.tensor((scores >= threshold).astype(np.int32), dtype=torch.int32)


def test_omniserve_reference_defaults_to_all_ones_when_static_sparsity_is_zero() -> None:
    reference = _reference_omniserve_head_mask(
        [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        static_sparsity=0,
    )

    assert torch.equal(reference, torch.ones((2, 3), dtype=torch.int32))


def test_local_sp_attn_config_can_represent_upstream_default_all_ones_semantics() -> None:
    config = SpAttnConfig(
        num_layers=2,
        num_kv_heads=3,
        full_attention_heads=torch.ones((2, 3), dtype=torch.int32),
    )

    assert config.get_retrieval_head_count(0) == 3
    assert config.get_streaming_head_count(1) == 0
    assert config.full_attention_heads_file is None


def test_binary_tsv_matches_upstream_sparsified_mask_without_ties(
    tmp_path: Path,
) -> None:
    raw_scores = [[0.1, 0.9, 0.7, 0.3], [0.8, 0.2, 0.6, 0.4]]
    reference = _reference_omniserve_head_mask(raw_scores, static_sparsity=0.5)
    rows = [
        [int(reference[layer_idx, head_idx].item()) for head_idx in range(reference.shape[1])]
        for layer_idx in range(reference.shape[0])
    ]
    tsv_path = _write_tsv(tmp_path / "full_attention_heads.tsv", rows)

    config = SpAttnConfig.from_tsv(tsv_path, num_layers=2, num_kv_heads=4)

    assert torch.equal(config.full_attention_heads, reference)
    assert config.get_retrieval_head_count(0) == 2
    assert config.get_streaming_head_count(1) == 2


def test_local_from_tsv_rejects_fractional_scores_used_by_upstream_static_sparsity_path(
    tmp_path: Path,
) -> None:
    raw_scores = [[0.1, 0.9, 0.7, 0.3], [0.8, 0.2, 0.6, 0.4]]
    tsv_path = _write_tsv(tmp_path / "full_attention_heads.tsv", raw_scores)

    with pytest.raises(ValueError, match="must contain only 0 or 1"):
        _ = SpAttnConfig.from_tsv(tsv_path, num_layers=2, num_kv_heads=4)
