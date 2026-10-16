# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Record each request's first decode steps' CSA top-k token indices.

Per layer, the first ``UNIFIED_KV_TOPK_RECORD_NREQ`` distinct requests seen
after ``UNIFIED_KV_TOPK_RECORD_ARM_FILE`` appears are tracked; for each, the
selector output (compressed-token indices within the request, -1 padding) of
its first ``UNIFIED_KV_TOPK_RECORD_STEPS`` decode steps is kept on device and
written once per layer when every tracked request has that many steps.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_DIR = os.environ.get("UNIFIED_KV_TOPK_RECORD_DIR") or None
_ARM_FILE = os.environ.get("UNIFIED_KV_TOPK_RECORD_ARM_FILE") or None
_STEPS = int(os.environ.get("UNIFIED_KV_TOPK_RECORD_STEPS", "50"))
_NREQ = int(os.environ.get("UNIFIED_KV_TOPK_RECORD_NREQ", "20"))

_armed = _ARM_FILE is None
_state: dict[str, dict] = {}


def enabled() -> bool:
    return _DIR is not None


def record(
    layer_prefix: str,
    topk_indices: torch.Tensor,
    is_remote,
    request_ids,
    seq_lens,
    prompt_lens,
    compress_ratio: int,
) -> None:
    global _armed
    if _DIR is None:
        return
    if not _armed:
        if not os.path.exists(_ARM_FILE):
            return
        _armed = True
    entry = _state.get(layer_prefix)
    if entry is None:
        entry = _state[layer_prefix] = {
            "slots": {},
            "count": [0] * _NREQ,
            "buf": torch.full(
                (_NREQ, _STEPS, topk_indices.shape[1]),
                -1,
                dtype=torch.int32,
                device=topk_indices.device,
            ),
            "remote": torch.zeros(
                (_NREQ, _STEPS, topk_indices.shape[1]),
                dtype=torch.bool,
                device=topk_indices.device,
            ),
            "row": np.full((_NREQ, _STEPS), -1, dtype=np.int64),
            "bs": np.zeros((_NREQ, _STEPS), dtype=np.int64),
            "seq": np.zeros((_NREQ, _STEPS), dtype=np.int64),
            "prompt": np.zeros(_NREQ, dtype=np.int64),
            "done": False,
        }
    if entry["done"]:
        return
    rows, slots, steps = [], [], []
    for row, rid in enumerate(request_ids or ()):
        if rid is None:
            continue
        slot = entry["slots"].get(rid)
        if slot is None:
            if len(entry["slots"]) >= _NREQ:
                continue
            slot = entry["slots"][rid] = len(entry["slots"])
        step = entry["count"][slot]
        if step >= _STEPS:
            continue
        rows.append(row)
        slots.append(slot)
        steps.append(step)
        entry["count"][slot] = step + 1
        entry["row"][slot, step] = row
        entry["bs"][slot, step] = sum(1 for r in request_ids if r is not None)
        entry["seq"][slot, step] = seq_lens[row] if seq_lens else 0
        entry["prompt"][slot] = prompt_lens[row] if prompt_lens else 0
    if rows:
        device = topk_indices.device
        slot_t = torch.tensor(slots, device=device)
        step_t = torch.tensor(steps, device=device)
        row_t = torch.tensor(rows, device=device)
        entry["buf"][slot_t, step_t] = topk_indices[row_t].to(torch.int32)
        entry["remote"][slot_t, step_t] = is_remote[row_t].to(torch.bool)
    if len(entry["slots"]) == _NREQ and min(entry["count"]) >= _STEPS:
        entry["done"] = True
        rank = topk_indices.device.index
        out_dir = os.path.join(_DIR, f"rank{rank}")
        os.makedirs(out_dir, exist_ok=True)
        ids = sorted(entry["slots"], key=entry["slots"].get)
        np.savez(
            os.path.join(out_dir, f"{layer_prefix}.npz"),
            topk=entry["buf"].cpu().numpy(),
            remote=entry["remote"].cpu().numpy(),
            row=entry["row"],
            batch_size=entry["bs"],
            request_ids=np.array(ids),
            seq_len=entry["seq"],
            prompt_len=entry["prompt"],
            compress_ratio=compress_ratio,
        )
        logger.info("UKV topk record: rank %s wrote %s", rank, layer_prefix)
