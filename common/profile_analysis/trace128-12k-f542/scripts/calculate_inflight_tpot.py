#!/usr/bin/env python3
"""Measure per-request token time within sampled full-concurrency intervals."""

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--running", type=int, required=True)
    args = parser.parse_args()

    with args.samples.open() as source:
        rows = [
            (int(row["monotonic_ns"]), int(row["running"]),
             int(row["generation_tokens"]))
            for row in csv.DictReader(source, delimiter="\t")
        ]

    duration_ns = 0
    generated = 0
    intervals = 0
    for previous, current in zip(rows, rows[1:]):
        if previous[1] != args.running or current[1] != args.running:
            continue
        if previous[2] < 0 or current[2] < previous[2]:
            continue
        duration_ns += current[0] - previous[0]
        generated += current[2] - previous[2]
        intervals += 1

    print(f"samples={len(rows)} peak_running={max(row[1] for row in rows)}")
    print(f"full_running={args.running} intervals={intervals}")
    print(f"duration_s={duration_ns / 1e9:.6f} generated_tokens={generated}")
    if generated:
        print(f"per_request_tpot_ms={args.running * duration_ns / generated / 1e6:.3f}")


if __name__ == "__main__":
    main()
