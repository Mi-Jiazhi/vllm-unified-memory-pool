# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step, per-layer, per-request decode miss-rate recorder (counts only).

Each CSA layer keeps a device accumulator [steps, 4, max_requests] of selected
and missed counts at token and page granularity, filled with fixed-shape ops so
the decode stream never synchronizes. The window starts at the first step
whose real decode batch reaches ``UNIFIED_KV_MISS_RATE_MIN_BS``; counts are
copied to the host once, when the window is full. Each step also records the
requests' sequence lengths so rates can be compared at equal decode progress.
"""

from __future__ import annotations

import json
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_DIR = os.environ.get("UNIFIED_KV_MISS_RATE_DIR") or None
_STEPS = int(os.environ.get("UNIFIED_KV_MISS_RATE_STEPS", "100"))
_MIN_BS = int(os.environ.get("UNIFIED_KV_MISS_RATE_MIN_BS", "120"))
_MAX_REQUESTS = 256
_PAGE_STRIDE = 1 << 24

_state: dict[str, dict] = {}


def enabled() -> bool:
    return _DIR is not None


def _per_request_unique(keys: torch.Tensor) -> torch.Tensor:
    """Distinct non-negative (request, page) keys per request, sync-free."""
    ordered = torch.sort(keys.reshape(-1)).values
    fresh = torch.cat(
        [ordered[:1] >= 0, (ordered[1:] != ordered[:-1]) & (ordered[1:] >= 0)]
    )
    request = torch.clamp(ordered // _PAGE_STRIDE, 0, _MAX_REQUESTS - 1)
    counts = torch.zeros(_MAX_REQUESTS, dtype=torch.int64, device=keys.device)
    return counts.scatter_add_(0, request, fresh.to(torch.int64))


def record(
    layer_prefix: str,
    topk_indices: torch.Tensor,
    is_remote: torch.Tensor,
    token_to_req: torch.Tensor,
    num_requests: int,
    page_size: int,
    seq_lens=None,
    prompt_lens=None,
) -> None:
    """Record one layer step; ``num_requests`` counts real (unpadded) rows."""
    if _DIR is None or num_requests < _MIN_BS or num_requests > _MAX_REQUESTS:
        return
    entry = _state.get(layer_prefix)
    if entry is None:
        entry = _state[layer_prefix] = {
            "buf": torch.zeros(
                (_STEPS, 4, _MAX_REQUESTS),
                dtype=torch.int64,
                device=topk_indices.device,
            ),
            "batch": [],
            "seq_lens": [],
            "done": False,
        }
    if entry["done"]:
        return
    step = len(entry["batch"])
    if step == 0 and os.environ.get("UNIFIED_KV_MISS_RATE_DEBUG"):
        logger.warning(
            "UKV miss rate debug %s: topk=%s remote=%s t2r=%s num_requests=%d "
            "seq_lens=%d t2r_max=%d",
            layer_prefix, tuple(topk_indices.shape), tuple(is_remote.shape),
            tuple(token_to_req.shape), num_requests, len(seq_lens or ()),
            int(token_to_req.max()),
        )
    # Decode is one token per request, so the row index is the request index.
    # The metadata's token_to_req slice is shorter than the batch under padded
    # graph replay and would drop the later requests.
    rows = min(topk_indices.shape[0], num_requests)
    topk_indices = topk_indices[:rows]
    valid = topk_indices >= 0
    remote = valid & is_remote[:rows].to(torch.bool)
    req = torch.arange(rows, device=topk_indices.device, dtype=torch.int64)
    page = torch.div(topk_indices.to(torch.int64), page_size, rounding_mode="floor")
    keys = req.unsqueeze(1) * _PAGE_STRIDE + page
    neg = torch.full_like(keys, -1)
    buf = entry["buf"]
    zeros = torch.zeros(_MAX_REQUESTS, dtype=torch.int64, device=buf.device)
    req_clamped = torch.clamp(req, 0, _MAX_REQUESTS - 1)
    buf[step, 0] = zeros.scatter_add(0, req_clamped, valid.sum(1))
    buf[step, 1] = zeros.scatter_add(0, req_clamped, remote.sum(1))
    buf[step, 2] = _per_request_unique(torch.where(valid, keys, neg))
    buf[step, 3] = _per_request_unique(torch.where(remote, keys, neg))
    entry["batch"].append(int(num_requests))
    entry["seq_lens"].append([int(x) for x in (seq_lens or ())][:_MAX_REQUESTS])
    done = len(entry["batch"]) == _STEPS
    if done or len(entry["batch"]) % 50 == 0:
        entry["done"] = done
        rank = topk_indices.device.index
        out_dir = os.path.join(_DIR, f"rank{rank}")
        os.makedirs(out_dir, exist_ok=True)
        payload = {
            "layer": layer_prefix,
            "batch": entry["batch"],
            "seq_lens": entry["seq_lens"],
            "prompt_lens": [int(x) for x in (prompt_lens or ())][:_MAX_REQUESTS],
            "counts": buf[: len(entry["batch"])].cpu().tolist(),
        }
        with open(os.path.join(out_dir, f"{layer_prefix}.json"), "w") as fh:
            json.dump(payload, fh)
        if done:
            logger.info(
                "UKV miss rate: rank %s wrote %s (%d steps)",
                rank, layer_prefix, _STEPS,
            )
