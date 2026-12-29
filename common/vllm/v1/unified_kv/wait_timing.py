# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-kernel timing of the in-graph peer-fetch completion spin.

Debug only. ``UKV_WAIT_KERNEL_TIMING=1`` switches on %globaltimer stamps in
``ukv_wait_completion_in_graph_kernel`` (unified_kv_peer_fetch): every launch,
including replays of graphs captured before the switch, appends one record to
a per-device ring in the extension. The miss recorder (miss_record.py) reads
the ring cursor when its window opens and closes, and writes that slice next
to its own files.
"""

from __future__ import annotations

import os

import numpy as np

from vllm.logger import init_logger

logger = init_logger(__name__)

ENABLED = os.environ.get("UKV_WAIT_KERNEL_TIMING", "0") == "1"

# struct UkvWaitTimingRecord; outcome 0 completed, 1 fault seen, 2 timed out.
RECORD_DTYPE = np.dtype(
    [
        ("start_ns", "<u8"),
        ("end_ns", "<u8"),
        ("cycles", "<u8"),
        ("stamp", "<u8"),
        ("fetch_seq", "<u4"),
        ("layer_index", "<u4"),
        ("miss_pages", "<u4"),
        ("outcome", "<u4"),
    ]
)


class WaitTiming:
    def __init__(self, ext, device: int) -> None:
        self._ext = ext
        self._device = int(device)
        capacity, record_bytes = ext.wait_timing_layout()
        if record_bytes != RECORD_DTYPE.itemsize:
            raise RuntimeError(
                f"wait timing record is {record_bytes} B, expected "
                f"{RECORD_DTYPE.itemsize} B"
            )
        self.capacity = int(capacity)
        ext.wait_timing_set_enabled(self._device, True)

    def cursor(self) -> int:
        return int(self._ext.wait_timing_cursor(self._device))

    def read(self, begin: int, end: int) -> tuple[np.ndarray, int]:
        """Records with ring sequence in [begin, end), and how many were lost.

        A slot counts as lost when it was overwritten by a later lap or was
        still being written when copied (its stamp is not sequence + 1).
        """
        lost = max(0, end - begin - self.capacity)
        begin = max(begin, end - self.capacity)
        if end <= begin:
            return np.empty(0, dtype=RECORD_DTYPE), lost
        first = begin % self.capacity
        count = end - begin
        head = min(count, self.capacity - first)
        raw = self._ext.wait_timing_read(self._device, first, head)
        if count > head:
            raw += self._ext.wait_timing_read(self._device, 0, count - head)
        records = np.frombuffer(raw, dtype=RECORD_DTYPE)
        valid = records["stamp"] == np.arange(begin + 1, end + 1, dtype=np.uint64)
        return records[valid].copy(), lost + int((~valid).sum())

    def write(self, out_dir: str, begin: int, end: int) -> dict:
        """Save the [begin, end) slice and everything still in the ring."""
        window, lost = self.read(begin, end)
        np.save(os.path.join(out_dir, "wait_timing.npy"), window)
        now = self.cursor()
        ring, ring_lost = self.read(0, now)
        np.save(os.path.join(out_dir, "wait_timing_all.npy"), ring)
        return {
            "window_cursor": [begin, end],
            "records": int(window.size),
            "lost": lost,
            "ring_cursor": now,
            "ring_records": int(ring.size),
            "ring_lost": ring_lost,
            **summarize(window),
        }


def summarize(records: np.ndarray) -> dict:
    if records.size == 0:
        return {"count": 0}
    us = (records["end_ns"] - records["start_ns"]).astype(np.float64) / 1e3
    return {
        "count": int(us.size),
        "mean_us": float(us.mean()),
        "p50_us": float(np.percentile(us, 50)),
        "p90_us": float(np.percentile(us, 90)),
        "p99_us": float(np.percentile(us, 99)),
        "max_us": float(us.max()),
        "not_completed": int((records["outcome"] != 0).sum()),
    }


def start(device: int) -> WaitTiming | None:
    """Enable the ring on ``device`` if UKV_WAIT_KERNEL_TIMING=1."""
    if not ENABLED:
        return None
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import unified_kv_mps_worker

    ext = unified_kv_mps_worker.load_extension()
    if not hasattr(ext, "wait_timing_layout"):
        logger.warning(
            "UKV_WAIT_KERNEL_TIMING=1 but unified_kv_peer_fetch has no wait "
            "timing ring; rebuild it with the timing patch."
        )
        return None
    timing = WaitTiming(ext, device)
    logger.info(
        "UKV wait kernel timing enabled on cuda:%d (ring %d records)",
        device,
        timing.capacity,
    )
    return timing
