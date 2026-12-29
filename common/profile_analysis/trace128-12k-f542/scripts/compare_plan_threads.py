#!/usr/bin/env python3
"""Compare admission lock windows for two planning-thread settings."""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"([a-z0-9_]+)=([^\s]+)", line))


def read_windows(path: Path) -> dict[str, object]:
    open_log = gzip.open if path.suffix == ".gz" else open
    rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for line in open_log(path, "rt", errors="replace"):
        for kind, marker in (
            ("plan", "ukv-admission plan_lock:"),
            ("lru", "ukv-admission lru_commit:"),
            ("state", "ukv-admission writeback_lock:"),
            ("slow_lru", "ukv-admission lru_commit slow:"),
            ("slow_state", "ukv-admission writeback_lock slow:"),
        ):
            if marker in line:
                rows[kind].append(fields(line))
                break
    return rows


def numbers(rows: list[dict[str, str]], key: str) -> list[float]:
    return [float(row[key].removesuffix("ms")) for row in rows]


def by_task_count(rows: list[dict[str, str]], key: str) -> dict[int, float]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        grouped[int(row["n"])].append(float(row[key].removesuffix("ms")))
    return {count: median(values) for count, values in grouped.items()}


def describe(name: str, rows: dict[str, object], runner_path: Path) -> None:
    plan = rows["plan"]
    lru = rows["lru"]
    state = rows["state"]
    runner_text = runner_path.read_text()
    summary_start = runner_text.index('{\n  "label":')
    bench = json.loads(runner_text[summary_start:])
    outputs = bench["per_request"]
    print(
        f"{name}: requests={bench['num_requests']} "
        f"passed={bench['passed']} completed={bench['completed_requests']} "
        f"failed={bench['failed_requests']} "
        f"peak_running={bench['decode_concurrency']['peak_running']}"
    )
    print(
        f"  client total_s max={max(row['total_s'] for row in outputs):.3f} "
        f"mean_tpot_ms={mean(row['tpot_s'] for row in outputs) * 1000:.3f}"
    )
    print(
        f"  plan windows={len(plan)} hold_p50_ms median="
        f"{median(numbers(plan, 'hold_p50')):.3f} "
        f"hold_p99_ms median={median(numbers(plan, 'hold_p99')):.3f} "
        f"hold_ge_1ms={sum(int(row['hold_ge_1ms']) for row in plan)} "
        f"max_hold_ms={max(numbers(plan, 'hold_max')):.3f}"
    )
    print(
        f"  writeback LRU windows={len(lru)} wait_p99_ms median="
        f"{median(numbers(lru, 'p99_wait')):.3f} "
        f"wait_ge_1ms={len(rows['slow_lru'])} "
        f"max_wait_ms={max(numbers(lru, 'max_wait')):.3f}"
    )
    print(
        f"  writeback state windows={len(state)} wait_p99_ms median="
        f"{median(numbers(state, 'p99_state_wait')):.3f} "
        f"wait_ge_1ms={len(rows['slow_state'])}"
    )
    print(
        "  slow LRU initial holders=",
        dict(Counter(row["holder"] for row in rows["slow_lru"])),
    )


def compare(
    name: str,
    one: list[dict[str, str]],
    two: list[dict[str, str]],
    key: str,
    first_label: str,
    second_label: str,
) -> None:
    first = by_task_count(one, key)
    second = by_task_count(two, key)
    common = sorted(first.keys() & second.keys())
    ratios = [second[n] / first[n] for n in common if first[n] >= 0.05]
    improved = sum(second[n] < first[n] for n in common)
    print(
        f"matched {name}: windows={len(common)} "
        f"{first_label}_median_ms={median(first[n] for n in common):.3f} "
        f"{second_label}_median_ms={median(second[n] for n in common):.3f} "
        f"{second_label}_faster_windows={improved}/{len(common)} "
        f"median_ratio_when_{first_label}_ge_0.05ms={median(ratios):.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--one-log", type=Path, required=True)
    parser.add_argument("--two-log", type=Path, required=True)
    parser.add_argument("--one-runner", type=Path, required=True)
    parser.add_argument("--two-runner", type=Path, required=True)
    parser.add_argument("--one-label", default="one")
    parser.add_argument("--two-label", default="two")
    args = parser.parse_args()
    one = read_windows(args.one_log)
    two = read_windows(args.two_log)
    describe(f"{args.one_label} thread(s)", one, args.one_runner)
    describe(f"{args.two_label} thread(s)", two, args.two_runner)
    compare(
        "plan hold p50", one["plan"], two["plan"], "hold_p50",
        args.one_label, args.two_label,
    )
    compare(
        "plan hold p99", one["plan"], two["plan"], "hold_p99",
        args.one_label, args.two_label,
    )
    compare(
        "writeback LRU wait p99", one["lru"], two["lru"], "p99_wait",
        args.one_label, args.two_label,
    )


if __name__ == "__main__":
    main()
