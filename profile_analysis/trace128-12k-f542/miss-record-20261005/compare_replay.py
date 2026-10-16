# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare two replay TSVs of the same record (e.g. before/after a kernel change).

usage: compare_replay.py BASELINE.tsv CANDIDATE.tsv

Prints, per CSA layer and overall, the mean fetch time, the D-side writeback
copy kernel time and the host-observed writeback ack latency of both runs and
the candidate's change. Rows are matched on (step, layer).
"""

from __future__ import annotations

import sys

import numpy as np


def load(path: str) -> dict:
    d = np.genfromtxt(path, names=True, delimiter="\t", dtype=None, encoding=None)
    return {(int(s), int(l)): row for s, l, row in zip(d["step"], d["layer_id"], d)}


def mean(rows, key):
    vals = [r[key] for r in rows if r[key] >= 0]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    base, cand = load(sys.argv[1]), load(sys.argv[2])
    keys = sorted(base.keys() & cand.keys())
    if len(keys) != len(base) or len(keys) != len(cand):
        print(f"warning: {len(base)} vs {len(cand)} rows, comparing {len(keys)}")
    metrics = (("fetch_ms", "fetch ms"), ("wb_copy_ms", "wb copy ms"),
               ("wb_ack_ms", "wb ack ms"))
    print(f"{'layer':>6} " + " ".join(
        f"{name:>11} base {name:>11} cand {'change':>7}" for _, name in metrics))
    for layer in sorted({l for _, l in keys}) + [None]:
        sel = [k for k in keys if layer is None or k[1] == layer]
        parts = []
        for key, _ in metrics:
            a, b = mean([base[k] for k in sel], key), mean([cand[k] for k in sel], key)
            parts.append(f"{a:16.4f} {b:16.4f} {100 * (b / a - 1):+6.1f}%")
        print(f"{'all' if layer is None else layer:>6} " + " ".join(parts))
    for name, rows in (("base", base), ("cand", cand)):
        fetch = np.array([rows[k]["fetch_ms"] for k in keys])
        steps = len({s for s, _ in keys})
        print(f"{name}: fetch summed per step {fetch.sum() / steps:.3f} ms, "
              f"p99 per layer {np.percentile(fetch, 99):.3f} ms")


if __name__ == "__main__":
    main()
