"""Inspect writeback launch gaps against in-graph fetch-wait kernels."""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from collections import defaultdict
from pathlib import Path


def merged(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def covered(intervals: list[tuple[float, float]]) -> float:
    return sum(end - start for start, end in merged(intervals))


def clipped(events: list[dict], start: float, end: float) -> list[tuple[float, float]]:
    return [
        (max(start, item["ts"]), min(end, item["ts"] + item.get("dur", 0)))
        for item in events
        if item["ts"] < end and item["ts"] + item.get("dur", 0) > start
    ]


def solo_spin_us(
    spin: list[tuple[float, float]], other: list[tuple[float, float]]
) -> float:
    points = []
    for start, end in merged(spin):
        points += [(start, 1, 0), (end, -1, 0)]
    for start, end in merged(other):
        points += [(start, 0, 1), (end, 0, -1)]
    points.sort()
    active_spin = active_other = 0
    previous = None
    total = 0.0
    for at, spin_change, other_change in points:
        if previous is not None and active_spin and not active_other:
            total += at - previous
        active_spin += spin_change
        active_other += other_change
        previous = at
    return total


def analyze(path: Path) -> dict:
    with gzip.open(path, "rt") as source:
        events = json.load(source)["traceEvents"]
    runtime = [
        item for item in events
        if item.get("cat") in ("cuda_runtime", "cuda_driver")
        and item.get("ph") == "X"
    ]
    gpu = [
        item for item in events
        if item.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
        and item.get("ph") == "X"
    ]
    launches: dict[int, list[dict]] = defaultdict(list)
    for item in runtime:
        correlation = item.get("args", {}).get("correlation")
        if correlation is not None:
            launches[correlation].append(item)
    copies = [item for item in gpu if "ukv_writeback_copy_pages" in item["name"]]
    spins = [
        item for item in gpu
        if "ukv_wait_completion_in_graph_kernel" in item["name"]
    ]
    spin_ids = {id(item) for item in spins}
    other_gpu = [item for item in gpu if id(item) not in spin_ids]
    rows = []
    for copy in copies:
        candidates = launches.get(copy.get("args", {}).get("correlation"), [])
        candidates = [
            item for item in candidates
            if "cudaLaunchKernel" in item["name"] and item["ts"] <= copy["ts"]
        ]
        if not candidates:
            continue
        launch = max(candidates, key=lambda item: item["ts"])
        start, end = launch["ts"] + launch["dur"], copy["ts"]
        if end <= start:
            continue
        spin_intervals = clipped(spins, start, end)
        other_intervals = clipped(other_gpu, start, end)
        prior = [
            item for item in gpu
            if item["tid"] == copy["tid"]
            and item["ts"] + item.get("dur", 0) <= copy["ts"]
            and item is not copy
        ]
        previous = (
            max(prior, key=lambda item: item["ts"] + item["dur"])
            if prior else None
        )
        earlier_other = [
            item for item in other_gpu
            if item["tid"] != copy["tid"]
            and item["ts"] + item.get("dur", 0) <= copy["ts"]
        ]
        latest_other = (
            max(earlier_other, key=lambda item: item["ts"] + item["dur"])
            if earlier_other else None
        )
        host_waits = [
            item for item in runtime
            if item["tid"] == launch["tid"]
            and item["name"] == "cudaStreamWaitEvent"
            and 0 <= launch["ts"] - item["ts"] < 1000
        ]
        last_wait = max(host_waits, key=lambda item: item["ts"]) if host_waits else None
        rows.append({
            "copy": copy,
            "launch": launch,
            "gap_ms": (end - start) / 1000,
            "spin_us": covered(spin_intervals),
            "other_us": covered(other_intervals),
            "solo_spin_us": solo_spin_us(spin_intervals, other_intervals),
            "spins": [
                item for item in spins
                if item["ts"] < end and item["ts"] + item["dur"] > start
            ],
            "previous": previous,
            "latest_other": latest_other,
            "last_wait": last_wait,
        })
    return {"path": str(path), "rows": rows, "spins": spins, "copies": copies}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = analyze(args.trace)
    rows = result["rows"]
    print(f"trace={result['path']}")
    print(
        f"spins={len(result['spins'])} copies={len(result['copies'])} "
        f"matched={len(rows)}"
    )
    if rows:
        print(
            "gap_ms median={:.3f} max={:.3f} >1ms={} >3ms={}".format(
                statistics.median(row["gap_ms"] for row in rows),
                max(row["gap_ms"] for row in rows),
                sum(row["gap_ms"] > 1 for row in rows),
                sum(row["gap_ms"] > 3 for row in rows),
            )
        )
    print("copies_overlapping_spins", sum(
        any(spin["ts"] < row["copy"]["ts"] + row["copy"]["dur"]
            and spin["ts"] + spin["dur"] > row["copy"]["ts"]
            for spin in result["spins"])
        for row in rows
    ))
    for row in sorted(rows, key=lambda item: item["gap_ms"], reverse=True)[:10]:
        copy, launch, previous, latest_other, wait = (
            row["copy"], row["launch"], row["previous"],
            row["latest_other"], row["last_wait"]
        )
        print(
            "gap={:.3f}ms stream={} host_tid={} launch_ts={:.3f}ms copy_ts={:.3f}ms "
            "spins={} spin_cover={:.1f}% other_cover={:.1f}% solo_spin={:.3f}ms "
            "prev_end_rel_launch={}ms last_other_end_before_copy={}us "
            "last_other={} wait_api_rel_launch={}us".format(
                row["gap_ms"], copy["tid"], launch["tid"],
                launch["ts"] / 1000, copy["ts"] / 1000,
                len(row["spins"]), row["spin_us"] / (row["gap_ms"] * 10),
                row["other_us"] / (row["gap_ms"] * 10),
                row["solo_spin_us"] / 1000,
                round(
                    (previous["ts"] + previous["dur"] - launch["ts"]
                     - launch["dur"]) / 1000, 3
                )
                if previous else None,
                round(copy["ts"] - latest_other["ts"] - latest_other["dur"], 3)
                if latest_other else None,
                latest_other["name"][:75] if latest_other else None,
                round((wait["ts"] - launch["ts"]) , 3) if wait else None,
            )
        )
        for spin in row["spins"][-4:]:
            print(
                "  spin stream={} start_rel_launch={:.3f}ms dur={:.3f}ms "
                "end_before_copy={:.3f}ms".format(
                    spin["tid"],
                    (spin["ts"] - launch["ts"] - launch["dur"]) / 1000,
                    spin["dur"] / 1000,
                    (copy["ts"] - spin["ts"] - spin["dur"]) / 1000,
                )
            )


if __name__ == "__main__":
    main()
