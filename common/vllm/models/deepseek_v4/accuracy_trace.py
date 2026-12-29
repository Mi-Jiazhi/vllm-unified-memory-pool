# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in DeepSeek V4 numerical accuracy tracing."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from vllm.distributed.parallel_state import is_global_first_rank

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

_TRACE_PATH_ENV = "DSV4_ACCURACY_TRACE_PATH"
_REQUEST_INDEX_ENV = "DSV4_ACCURACY_TRACE_REQUEST_INDEX"
_MAX_DECODE_STEPS_ENV = "DSV4_ACCURACY_TRACE_MAX_DECODE_STEPS"
_WATCH_TOKEN_IDS_ENV = "DSV4_ACCURACY_TRACE_WATCH_TOKEN_IDS"
_FULL_STAGES_ENV = "DSV4_ACCURACY_TRACE_FULL_STAGES"


@dataclass
class _ForwardTrace:
    request_index: int
    phase: str
    token_step: int
    row_index: int
    entries: list[tuple[str, torch.Tensor]]
    full_entries: list[tuple[str, torch.Tensor]]


_forward_trace: _ForwardTrace | None = None
_forward_request_index = -1
_forward_decode_step = 0
_logit_request_indices: dict[str, int] = {}


def _trace_path() -> Path | None:
    raw = os.getenv(_TRACE_PATH_ENV)
    return Path(raw) if raw else None


def _target_request_index() -> int:
    return int(os.getenv(_REQUEST_INDEX_ENV, "0"))


def _max_decode_steps() -> int:
    return int(os.getenv(_MAX_DECODE_STEPS_ENV, "8"))


def _append_record(record: dict[str, object]) -> None:
    path = _trace_path()
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, separators=(",", ":")) + "\n")


def begin_dsv4_forward_trace(positions: torch.Tensor) -> None:
    """Start one model-forward trace without synchronizing between layers."""
    global _forward_decode_step, _forward_request_index, _forward_trace
    _forward_trace = None
    if _trace_path() is None or not is_global_first_rank():
        return

    from vllm.forward_context import get_forward_context

    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if attn_metadata is None:
        return
    if isinstance(attn_metadata, list):
        if not attn_metadata:
            return
        attn_metadata = attn_metadata[0]
    if not attn_metadata:
        return
    # The regression harness submits one request at a time. Prefill positions
    # contain a contiguous range starting at zero, while a padded decode
    # forward has exactly one nonzero position at its real-token row.
    flat_positions = positions.flatten()
    nonzero_rows = torch.nonzero(flat_positions, as_tuple=False).flatten()
    if nonzero_rows.numel() > 1:
        _forward_request_index += 1
        _forward_decode_step = 0
        phase = "prefill"
        token_step = -1
        row_index = int(flat_positions.argmax().item())
    else:
        phase = "decode"
        token_step = _forward_decode_step
        _forward_decode_step += 1
        row_index = int(nonzero_rows[0].item()) if nonzero_rows.numel() else 0

    if _forward_request_index != _target_request_index():
        return
    if phase == "decode" and token_step >= _max_decode_steps():
        return
    _forward_trace = _ForwardTrace(
        request_index=_forward_request_index,
        phase=phase,
        token_step=token_step,
        row_index=row_index,
        entries=[],
        full_entries=[],
    )


def _tensor_fingerprint(tensor: torch.Tensor, row_index: int) -> torch.Tensor:
    row = tensor.detach()[row_index].reshape(-1).float()
    if row.numel() == 0:
        return torch.zeros(21, device=tensor.device, dtype=torch.float32)
    sample_count = min(16, row.numel())
    sample_indices = (
        torch.linspace(
            0,
            row.numel() - 1,
            sample_count,
            device=row.device,
            dtype=torch.float32,
        )
        .round()
        .long()
    )
    samples = row.index_select(0, sample_indices)
    if sample_count < 16:
        samples = torch.nn.functional.pad(samples, (0, 16 - sample_count))
    return torch.cat(
        (
            row.mean().reshape(1),
            row.abs().mean().reshape(1),
            row.square().mean().reshape(1),
            row.min().reshape(1),
            row.max().reshape(1),
            samples,
        )
    )


def capture_dsv4_tensor(stage: str, tensor: torch.Tensor | None) -> None:
    """Queue a GPU-side tensor fingerprint for the active forward."""
    if _forward_trace is None or tensor is None:
        return
    _forward_trace.entries.append(
        (
            stage,
            _tensor_fingerprint(tensor, _forward_trace.row_index),
        )
    )
    full_stages = {
        value.strip()
        for value in os.getenv(_FULL_STAGES_ENV, "").split(",")
        if value.strip()
    }
    if stage in full_stages:
        _forward_trace.full_entries.append(
            (
                stage,
                tensor.detach()[_forward_trace.row_index].reshape(-1).clone(),
            )
        )


def end_dsv4_forward_trace() -> None:
    """Copy all queued fingerprints once, after the model forward completes."""
    global _forward_trace
    trace = _forward_trace
    _forward_trace = None
    if trace is None or not trace.entries:
        return
    values = torch.stack([entry[1] for entry in trace.entries]).cpu().tolist()
    full_values = {stage: tensor.cpu().tolist() for stage, tensor in trace.full_entries}
    _append_record(
        {
            "kind": "layers",
            "request_index": trace.request_index,
            "phase": trace.phase,
            "token_step": trace.token_step,
            "stages": [
                {
                    "stage": stage,
                    "mean": fingerprint[0],
                    "abs_mean": fingerprint[1],
                    "square_mean": fingerprint[2],
                    "min": fingerprint[3],
                    "max": fingerprint[4],
                    "samples": fingerprint[5:],
                }
                for (stage, _), fingerprint in zip(
                    trace.entries,
                    values,
                    strict=True,
                )
            ],
            "full_values": full_values,
        }
    )


def _watch_token_ids() -> tuple[int, ...]:
    raw = os.getenv(_WATCH_TOKEN_IDS_ENV, "1,6776")
    return tuple(int(value.strip()) for value in raw.split(",") if value.strip())


def trace_dsv4_logits(
    *,
    req_ids: list[str],
    request_states: dict[str, CachedRequestState],
    logits: torch.Tensor | None,
    sampled_token_ids: torch.Tensor,
) -> None:
    """Record top logits and watched-token margins before state mutation."""
    if logits is None or _trace_path() is None or not is_global_first_rank():
        return
    watch_token_ids = _watch_token_ids()
    for req_idx, req_id in enumerate(req_ids):
        request_index = _logit_request_indices.setdefault(
            req_id,
            len(_logit_request_indices),
        )
        if request_index != _target_request_index():
            continue
        request_state = request_states[req_id]
        token_step = len(request_state.output_token_ids)
        if token_step >= _max_decode_steps():
            continue

        row = logits[req_idx].detach().float()
        topk_values, topk_ids = torch.topk(row, k=min(16, row.numel()))
        watched = row[list(watch_token_ids)]
        sampled = sampled_token_ids[req_idx].reshape(-1)[0]
        topk_values_cpu = topk_values.cpu().tolist()
        topk_ids_cpu = topk_ids.cpu().tolist()
        watched_cpu = watched.cpu().tolist()
        _append_record(
            {
                "kind": "logits",
                "request_index": request_index,
                "request_id": req_id,
                "token_step": token_step,
                "sampled_token_id": int(sampled.item()),
                "topk_token_ids": topk_ids_cpu,
                "topk_logits": topk_values_cpu,
                "watched_logits": {
                    str(token_id): value
                    for token_id, value in zip(
                        watch_token_ids,
                        watched_cpu,
                        strict=True,
                    )
                },
            }
        )
