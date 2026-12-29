# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode miss / eviction recorder for offline fetch and writeback replay.

Debug only. ``UNIFIED_KV_MISS_RECORD_DIR=<dir>`` records
``UNIFIED_KV_MISS_RECORD_STEPS`` (default 100) consecutive decode steps,
starting at the first step whose batch holds at least
``UNIFIED_KV_MISS_RECORD_MIN_BS`` (default 120) requests; a comma-separated
list gives window ``k`` its own threshold (the last one repeats). Per step and
partial-residency layer (DeepSeek V4 CSA, DeepSeek V3.2 main MLA) it keeps:

* the selector's top-k compressed-token indices and the miss detect's
  per-entry remote flag (the selector buffer is reused by the next layer, so
  the model stream snapshots it device-to-device and a side stream drains the
  snapshot into pinned memory);
* through the ``unified_kv_lru`` extension, the planner's per-request selected
  and miss pages, the LRU plan (victim, incoming, target block), and which of
  those swaps the writeback ledger actually reserved;
* with a token buffer, its per-layer counters over the window. The remote
  flags are then the tokens still fetched after buffer hits;
* when the caller passes its block table, a per-entry non-resident flag
  (the page's block-table entry is negative), i.e. the miss before any
  token-buffer hit.

Each TP rank writes ``<dir>/rank<r>/`` once the window closes, from a
background thread. With ``UNIFIED_KV_MISS_RECORD_WINDOWS=N`` (N > 1) the
recorder re-arms after each dump and window ``k`` goes to
``<dir>/w<kk>/rank<r>/``; a re-armed window only opens on a batch holding none
of the requests an earlier window recorded.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable

import numpy as np
import torch

from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.v1.unified_kv import wait_timing
from vllm.v1.unified_kv.config import get_unified_kv_config
from vllm.v1.unified_kv.token_buffer import (
    POLICY_LRFU,
    STAT_NAMES,
    get_token_buffer,
    token_buffer_layer_names,
)

logger = init_logger(__name__)

_DIR = os.environ.get("UNIFIED_KV_MISS_RECORD_DIR") or None
_STEPS = int(os.environ.get("UNIFIED_KV_MISS_RECORD_STEPS", "100"))
_MIN_BS = [
    int(value)
    for value in os.environ.get("UNIFIED_KV_MISS_RECORD_MIN_BS", "120").split(",")
]
_MAX_ROWS = int(os.environ.get("UNIFIED_KV_MISS_RECORD_MAX_ROWS", "128"))
_WINDOWS = int(os.environ.get("UNIFIED_KV_MISS_RECORD_WINDOWS", "1"))
# Native records of the window's last step are appended by the planner and
# ledger threads shortly after that step; the dump waits this long for them.
_NATIVE_SETTLE_S = 3.0


class MissRecorder:
    def __init__(self, out_dir: str) -> None:
        self._out_dir = out_dir
        self._state = "idle"  # idle -> armed -> recording -> done
        self._layers: list[str] = []
        self._slot: dict[str, int] = {}
        self._step = -1
        self._steps: list[dict] = []
        self._window = 0
        self._recorded_ids: set[str] = set()
        self._topk: torch.Tensor | None = None
        self._remote: torch.Tensor | None = None
        self._nonresident: torch.Tensor | None = None
        self._has_nonresident = False
        self._token_to_req: torch.Tensor | None = None
        self._side: torch.cuda.Stream | None = None
        self._drained: list[torch.cuda.Event | None] = []
        self._storage_block_size = 0
        self._ext = None
        self._rank = 0
        # UKV_WAIT_KERNEL_TIMING ring and its cursor at window open / close.
        self._wait_timing: wait_timing.WaitTiming | None = None
        self._wait_cursor = [0, 0]
        # Token-buffer counters at window open / close, copied on the model
        # stream; the dump's side-stream event is ordered after the close copy.
        self._tokbuf_stats: list[torch.Tensor | None] = [None, None]

    @staticmethod
    def _tokbuf_snapshot() -> torch.Tensor | None:
        buffer = get_token_buffer()
        if buffer is None:
            return None
        return buffer.tables().stats.clone()

    def _token_buffer_meta(self) -> dict | None:
        buffer = get_token_buffer()
        start, end = self._tokbuf_stats
        if buffer is None or start is None or end is None:
            return None
        delta = (end - start).cpu().tolist()
        stats = {
            name: [row[index] for row in delta] for index, name in enumerate(STAT_NAMES)
        }
        totals = {name: sum(values) for name, values in stats.items()}
        remote = totals["remote_tokens"]
        return {
            "slots": buffer.slots,
            "policy": "lrfu" if buffer.policy == POLICY_LRFU else "lru",
            "decay": buffer.decay,
            "layers": token_buffer_layer_names(),
            "stats": stats,
            "totals": totals,
            "hit_rate": totals["hits"] / remote if remote else None,
        }

    def observe(self, module, topk, is_remote, swa_metadata, block_size) -> None:
        """DeepSeek V4: called once per CSA layer per live decode step."""

        def csa_layers() -> list[str]:
            context = get_forward_context()
            return [
                name
                for name, layer in context.no_compile_layers.items()
                if isinstance(layer, type(module)) and layer.compress_ratio == 4
            ]

        self.observe_layer(
            module.prefix, csa_layers, topk, is_remote, swa_metadata, block_size
        )

    def observe_layer(
        self,
        layer: str,
        layer_names: Callable[[], list[str]],
        topk,
        is_remote,
        swa_metadata,
        block_size,
        block_table: torch.Tensor | None = None,
    ) -> None:
        """Called once per recorded layer per live decode step, right after detect.

        ``layer_names`` lists the recorded layers in model order; it is called
        once, when the recorder arms. ``swa_metadata`` exposes the step's decode
        identity under the DeepSeek V4 SWA attention-metadata names.
        ``block_table`` holds one row per decode request, indexed through
        ``token_to_req_indices``; negative entries are non-resident pages.
        """
        if self._state == "done":
            return
        if self._state == "idle":
            self._arm(layer_names(), topk, block_size)
        if layer == self._layers[0]:
            self._begin_step(swa_metadata, topk)
        if self._state != "recording":
            return
        slot = self._slot.get(layer)
        step = self._steps[-1]
        if slot is None or step["layer_t_ns"][slot] is not None:
            return
        rows = step["rows"]
        step["layer_t_ns"][slot] = time.monotonic_ns()
        s = self._step
        # A device-to-device snapshot keeps the model stream's share to a few
        # microseconds; the side stream then drains it to pinned memory.
        main = torch.cuda.current_stream()
        if self._drained[slot] is not None:
            main.wait_event(self._drained[slot])
        self._dev_topk[slot, :rows].copy_(topk[:rows])
        self._dev_remote[slot, :rows].copy_(is_remote[:rows].view(torch.uint8))
        if slot == 0:
            self._dev_token_to_req[:rows].copy_(
                swa_metadata.token_to_req_indices[:rows]
            )
        if block_table is not None:
            self._has_nonresident = True
            selected = topk[:rows]
            page = torch.div(selected, self._storage_block_size, rounding_mode="floor")
            page = page.clamp_(0, block_table.shape[1] - 1).long()
            rows_table = block_table[swa_metadata.token_to_req_indices[:rows].long()]
            nonresident = (rows_table.gather(1, page) < 0) & (selected >= 0)
            self._dev_nonresident[slot, :rows].copy_(nonresident)
        self._side.wait_stream(main)
        with torch.cuda.stream(self._side):
            self._topk[s, slot, :rows].copy_(
                self._dev_topk[slot, :rows], non_blocking=True
            )
            self._remote[s, slot, :rows].copy_(
                self._dev_remote[slot, :rows], non_blocking=True
            )
            if block_table is not None:
                self._nonresident[s, slot, :rows].copy_(
                    self._dev_nonresident[slot, :rows], non_blocking=True
                )
            if slot == 0:
                self._token_to_req[s, :rows].copy_(
                    self._dev_token_to_req[:rows], non_blocking=True
                )
        drained = torch.cuda.Event()
        drained.record(self._side)
        self._drained[slot] = drained

    def _arm(self, layers: list[str], topk, block_size) -> None:
        self._layers = layers
        self._slot = {name: i for i, name in enumerate(self._layers)}
        self._storage_block_size = int(block_size)
        width = topk.shape[-1]
        num_layers = len(self._layers)
        shape = (_STEPS, num_layers, _MAX_ROWS, width)
        self._topk = torch.full(shape, -1, dtype=torch.int32, pin_memory=True)
        self._remote = torch.zeros(shape, dtype=torch.uint8, pin_memory=True)
        self._nonresident = torch.zeros(shape, dtype=torch.uint8, pin_memory=True)
        self._token_to_req = torch.full(
            (_STEPS, _MAX_ROWS), -1, dtype=torch.int32, pin_memory=True
        )
        device = topk.device
        self._dev_topk = torch.empty(
            (num_layers, _MAX_ROWS, width), dtype=torch.int32, device=device
        )
        self._dev_remote = torch.empty(
            (num_layers, _MAX_ROWS, width), dtype=torch.uint8, device=device
        )
        self._dev_nonresident = torch.empty(
            (num_layers, _MAX_ROWS, width), dtype=torch.uint8, device=device
        )
        self._dev_token_to_req = torch.empty(
            _MAX_ROWS, dtype=torch.int32, device=device
        )
        self._side = torch.cuda.Stream(device)
        self._drained = [None] * num_layers
        if torch.distributed.is_initialized():
            self._rank = torch.distributed.get_rank()
        from vllm.v1.unified_kv.worker_lru import cpp_worker_lru_module

        ext = cpp_worker_lru_module()
        if ext is not None and hasattr(ext, "miss_record_set_step"):
            self._ext = ext
        else:
            logger.warning(
                "UKV miss record: unified_kv_lru has no miss_record_set_step; "
                "recording top-k and remote flags only (no LRU plan/swaps)."
            )
        try:
            self._wait_timing = wait_timing.start(device.index)
        except Exception:  # noqa: BLE001 - a debug probe must not kill decode
            logger.exception("UKV wait kernel timing could not start")
        self._state = "armed"
        logger.info(
            "UKV miss record armed: %d CSA layers, width %d, %d window(s) of %d "
            "steps from the first batch >= %s, out=%s",
            len(self._layers),
            width,
            _WINDOWS,
            _STEPS,
            _MIN_BS,
            self._out_dir,
        )

    def _rearm(self) -> None:
        """Reuse the buffers for the next window; the dump is done with them."""
        self._step = -1
        self._steps = []
        self._drained = [None] * len(self._layers)
        self._wait_cursor = [0, 0]
        self._tokbuf_stats = [None, None]
        self._state = "armed"
        logger.info("UKV miss record re-armed for window %d", self._window)

    def _min_bs(self) -> int:
        return _MIN_BS[min(self._window, len(_MIN_BS) - 1)]

    def _begin_step(self, swa_metadata, topk) -> None:
        n = min(swa_metadata.token_to_req_indices.shape[0], topk.shape[0])
        request_ids = list(swa_metadata.unified_kv_request_ids or ())
        live_ids = {rid for rid in request_ids if rid is not None}
        if self._state == "armed":
            if n < self._min_bs() or swa_metadata.num_prefills:
                return
            # A re-armed window waits for requests no earlier window recorded.
            if not self._recorded_ids.isdisjoint(live_ids):
                return
            self._state = "recording"
            self._step = 0
            if self._wait_timing is not None:
                self._wait_cursor[0] = self._wait_timing.cursor()
            self._tokbuf_stats[0] = self._tokbuf_snapshot()
        else:
            self._step += 1
            if self._step == _STEPS:
                self._finish()
                return
        if self._ext is not None:
            self._ext.miss_record_set_step(self._step)
        self._recorded_ids.update(live_ids)
        generations = swa_metadata.unified_kv_request_generations
        prompt_lens = swa_metadata.unified_kv_prompt_lens
        seq_lens = swa_metadata.unified_kv_seq_lens_cpu
        if n > _MAX_ROWS:
            logger.warning(
                "UKV miss record: step %d has %d rows, keeping the first %d",
                self._step,
                n,
                _MAX_ROWS,
            )
        self._steps.append(
            {
                "step": self._step,
                "t_ns": time.monotonic_ns(),
                "wall": time.time(),
                "num_tokens": int(n),
                "rows": int(min(n, _MAX_ROWS)),
                "num_prefills": int(swa_metadata.num_prefills),
                "request_ids": request_ids,
                "generations": list(generations) if generations else None,
                "prompt_lens": list(prompt_lens) if prompt_lens else None,
                "seq_lens": list(seq_lens) if seq_lens else None,
                "layer_t_ns": [None] * len(self._layers),
            }
        )

    def _finish(self) -> None:
        self._state = "done"
        if self._ext is not None:
            self._ext.miss_record_set_step(-1)
        if self._wait_timing is not None:
            self._wait_cursor[1] = self._wait_timing.cursor()
        self._tokbuf_stats[1] = self._tokbuf_snapshot()
        self._side.wait_stream(torch.cuda.current_stream())
        event = torch.cuda.Event()
        event.record(self._side)
        threading.Thread(
            target=self._dump, args=(event,), name="ukv-miss-record", daemon=True
        ).start()

    def _dump(self, event) -> None:
        try:
            event.synchronize()
            time.sleep(_NATIVE_SETTLE_S)
            self._write()
        except Exception:  # noqa: BLE001 - a debug dump must not kill decode
            logger.exception("UKV miss record dump failed")
        self._window += 1
        if self._window < _WINDOWS:
            self._rearm()

    def _write(self) -> None:
        window = f"w{self._window:02d}" if _WINDOWS > 1 else ""
        out = os.path.join(self._out_dir, window, f"rank{self._rank}")
        os.makedirs(out, exist_ok=True)
        steps = len(self._steps)
        np.save(os.path.join(out, "topk.npy"), self._topk[:steps].numpy())
        np.save(os.path.join(out, "remote.npy"), self._remote[:steps].numpy())
        if self._has_nonresident:
            np.save(
                os.path.join(out, "nonresident.npy"),
                self._nonresident[:steps].numpy(),
            )
        np.save(
            os.path.join(out, "token_to_req.npy"), self._token_to_req[:steps].numpy()
        )
        native = None
        if self._ext is not None:
            records, nbytes = self._ext.miss_record_dump(
                os.path.join(out, "native.bin")
            )
            native = {"records": records, "bytes": nbytes}
        wait = None
        if self._wait_timing is not None:
            try:
                wait = self._wait_timing.write(out, *self._wait_cursor)
            except Exception:  # noqa: BLE001 - keep the miss record usable
                logger.exception("UKV wait kernel timing dump failed")
        tokbuf = None
        try:
            tokbuf = self._token_buffer_meta()
        except Exception:  # noqa: BLE001 - keep the miss record usable
            logger.exception("UKV token buffer stats dump failed")
        if tokbuf is not None:
            logger.info(
                "UKV token buffer window: hit_rate=%s totals=%s",
                tokbuf["hit_rate"],
                tokbuf["totals"],
            )
        meta = {
            "rank": self._rank,
            "pid": os.getpid(),
            "window": self._window,
            "layers": self._layers,
            "storage_block_size": self._storage_block_size,
            "max_rows": _MAX_ROWS,
            "window_steps": _STEPS,
            "min_bs": self._min_bs(),
            "native": native,
            "wait_timing": wait,
            "token_buffer": tokbuf,
            "steps": self._steps,
            "replacement": get_unified_kv_config().worker_lru_kwargs(),
        }
        with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)
        logger.info(
            "UKV miss record: rank %d wrote %d steps x %d layers to %s (native %s)",
            self._rank,
            steps,
            len(self._layers),
            out,
            native,
        )


_RECORDER = MissRecorder(_DIR) if _DIR else None


def get_miss_recorder() -> MissRecorder | None:
    return _RECORDER
