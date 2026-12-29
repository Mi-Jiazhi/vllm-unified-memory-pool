#!/usr/bin/env python3
"""Diagnostics only: in-graph peer-fetch wait records drained by diag_dstep.

Usage: wait_ring.py DSTEP_DIR [T0 T1]

Reads wait_<host>_<pid>.bin (UkvWaitTimingRecord, written when
UKV_WAIT_KERNEL_TIMING=1) and waitsync_*.jsonl. Per file: wait-duration
quantiles, waits >= 20 / 50 / 100 ms, the miss pages of long vs all waits, and
long waits grouped into episodes (records within 200 ms of each other) with
their host-time start (GPU globaltimer shifted by the smallest observed
host_ns - end_ns), so episodes can be matched to long decode steps.
"""

import glob
import json
import os
import sys

import numpy as np

DTYPE = np.dtype([("start_ns", "<u8"), ("end_ns", "<u8"), ("cycles", "<u8"), ("stamp", "<u8"),
                  ("fetch_seq", "<u4"), ("layer_index", "<u4"), ("miss_pages", "<u4"),
                  ("outcome", "<u4")])


def main() -> None:
    root = sys.argv[1]
    t0, t1 = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0.0, 9e18)
    out = {}
    for path in sorted(glob.glob(os.path.join(root, "wait_*.bin"))):
        pid = path.rsplit("_", 1)[-1].split(".")[0]
        rec = np.fromfile(path, dtype=DTYPE)
        sync = [s for s in map(json.loads, open(glob.glob(os.path.join(root, f"waitsync_*_{pid}.jsonl"))[0]))
                if s.get("end_ns") is not None]
        offset = min(s["host_ns"] - s["end_ns"] for s in sync) if sync else 0
        host_s = (rec["start_ns"].astype(np.int64) + offset) / 1e9
        keep = (host_s >= t0) & (host_s <= t1)
        rec, host_s = rec[keep], host_s[keep]
        ms = (rec["end_ns"] - rec["start_ns"]).astype(np.float64) / 1e6
        long_mask = ms >= 20
        idx = np.nonzero(long_mask)[0]
        episodes = []
        for i in idx:
            if episodes and host_s[i] - episodes[-1]["end"] <= 0.2:
                e = episodes[-1]
                e["end"] = host_s[i] + ms[i] / 1e3
                e["max_ms"] = max(e["max_ms"], float(ms[i]))
                e["n"] += 1
                e["layers"].add(int(rec["layer_index"][i]))
            else:
                episodes.append({"start": float(host_s[i]), "end": float(host_s[i] + ms[i] / 1e3),
                                 "max_ms": float(ms[i]), "n": 1, "layers": {int(rec["layer_index"][i])}})
        for e in episodes:
            e["layers"] = sorted(e["layers"])
        out[pid] = {
            "records": int(rec.size),
            "ms_quantiles": {q: round(float(np.percentile(ms, q)), 3) for q in (50, 90, 99, 99.9)} if rec.size else {},
            "max_ms": round(float(ms.max()), 1) if rec.size else None,
            "ge20": int((ms >= 20).sum()), "ge50": int((ms >= 50).sum()), "ge100": int((ms >= 100).sum()),
            "not_completed": int((rec["outcome"] != 0).sum()),
            "miss_pages_mean_all": round(float(rec["miss_pages"].mean()), 1) if rec.size else None,
            "miss_pages_mean_long": round(float(rec["miss_pages"][long_mask].mean()), 1) if long_mask.any() else None,
            "episodes": episodes,
        }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
