#!/usr/bin/env python3
"""Summarize writeback lock attribution from an admission trace log."""

import argparse
import gzip
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"([a-z0-9_]+)=([^\s]+)", line))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()

    windows: dict[str, list[dict[str, str]]] = defaultdict(list)
    slow_lru: list[dict[str, str]] = []
    slow_state: list[dict[str, str]] = []
    holders: list[dict[str, str]] = []
    opener = gzip.open if args.log.suffix == ".gz" else open
    for line in opener(args.log, "rt", errors="replace"):
        if "ukv-admission lru_commit slow:" in line:
            slow_lru.append(fields(line))
        elif "ukv-admission writeback_lock slow:" in line:
            slow_state.append(fields(line))
        elif "ukv-admission state_holder:" in line:
            holders.append(fields(line))
        elif "ukv-admission lru_commit:" in line:
            windows["lru"].append(fields(line))
        elif "ukv-admission writeback_lock:" in line:
            windows["state"].append(fields(line))
        elif "ukv-admission plan_lock:" in line:
            windows["plan"].append(fields(line))

    print(f"log={args.log}")
    for name, rows, wait_key, hold_key in (
        ("LRU commit", windows["lru"], "p99_wait", "p99_hold"),
        ("State publication", windows["state"], "p99_state_wait", "p99_state_hold"),
    ):
        waits = [float(row[wait_key].removesuffix("ms")) for row in rows]
        holds = [float(row[hold_key].removesuffix("ms")) for row in rows]
        if rows:
            print(
                f"{name}: windows={len(rows)} window_p99_wait_ms "
                f"median={median(waits):.3f} max={max(waits):.3f}; "
                f"window_p99_hold_ms median={median(holds):.3f} "
                f"max={max(holds):.3f}"
            )
    if windows["plan"]:
        rows = windows["plan"]
        print(
            f"Admission plan: windows={len(rows)} "
            f"window_hold_p50_ms_median="
            f"{median(float(row['hold_p50'].removesuffix('ms')) for row in rows):.3f} "
            f"window_hold_p99_ms_median="
            f"{median(float(row['hold_p99'].removesuffix('ms')) for row in rows):.3f} "
            f"max_hold_ms="
            f"{max(float(row['hold_max'].removesuffix('ms')) for row in rows):.3f} "
            f"holds_ge_1ms={sum(int(row['hold_ge_1ms']) for row in rows)}"
        )
    print(f"LRU waits >=1ms: {len(slow_lru)}")
    print("LRU observed holders:", dict(Counter(row["holder"] for row in slow_lru)))
    print("LRU waiting threads:", dict(Counter(row["tid"] for row in slow_lru)))
    if slow_lru:
        worst = max(slow_lru, key=lambda row: float(row["wait"].removesuffix("ms")))
        print("LRU worst:", worst)
    print(f"State waits >=1ms: {len(slow_state)}")
    print("State observed holders:", dict(Counter(row["holder"] for row in slow_state)))
    if slow_state:
        worst = max(
            slow_state,
            key=lambda row: float(row["state_wait"].removesuffix("ms")),
        )
        print("State worst:", worst)
    print("State holds >=1ms:", dict(Counter(row["path"] for row in holders)))
    by_dev: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in windows["state"]:
        by_dev[row["dev"]].append(row)
    for dev, rows in sorted(by_dev.items()):
        commit_p99 = median(
            float(row["p99_commit"].removesuffix("ms")) for row in rows
        )
        state_wait_p99 = median(
            float(row["p99_state_wait"].removesuffix("ms")) for row in rows
        )
        max_state_wait = max(
            float(row["max_state_wait"].removesuffix("ms")) for row in rows
        )
        print(
            f"device {dev}: tasks>={max(int(row['n']) for row in rows)} "
            f"window_p99_commit_ms_median={commit_p99:.3f} "
            f"window_p99_state_wait_ms_median={state_wait_p99:.3f} "
            f"max_state_wait_ms={max_state_wait:.3f}"
        )


if __name__ == "__main__":
    main()
