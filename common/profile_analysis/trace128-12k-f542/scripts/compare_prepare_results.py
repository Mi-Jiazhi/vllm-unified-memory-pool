#!/usr/bin/env python3
"""Compare native plan delivery and arm timings before and after copy removal."""

import argparse
import gzip
import json
import re
from pathlib import Path
from statistics import mean, median


SET_PLAN = re.compile(
    r"ukv-admission set_plan: n=(\d+) \| p99: wait=([\d.]+) "
    r"check=([\d.]+) validate=([\d.]+) prepare=([\d.]+) "
    r"install=([\d.]+) total=([\d.]+) \| max: wait=([\d.]+) "
    r"validate=([\d.]+) prepare=([\d.]+) install=([\d.]+) "
    r"total=([\d.]+)"
)
ARM = re.compile(
    r"ukv-admission arm_native: n=(\d+) total_p50=([\d.]+)ms "
    r"p99=([\d.]+) max=([\d.]+) \| p99: guard=([\d.]+) "
    r"worker_lock=([\d.]+) to_record=([\d.]+) "
    r"ledger_lock=([\d.]+) notify=([\d.]+)"
)


def read_log(path: Path) -> tuple[list[tuple[float, ...]], list[tuple[float, ...]]]:
    plans = []
    arms = []
    open_log = gzip.open if path.suffix == ".gz" else open
    with open_log(path, "rt", errors="replace") as source:
        for line in source:
            match = SET_PLAN.search(line)
            if match:
                plans.append(tuple(map(float, match.groups())))
            match = ARM.search(line)
            if match:
                arms.append(tuple(map(float, match.groups())))
    return plans, arms


def read_bench(path: Path) -> dict:
    content = path.read_text()
    return json.loads(content[content.index('{\n  "label":') :])


def report(label: str, log: Path, runner: Path) -> None:
    plans, arms = read_log(log)
    bench = read_bench(runner)
    tpot = mean(request["tpot_s"] for request in bench["per_request"]) * 1000
    print(
        f"{label}: passed={bench['passed']} "
        f"completed={bench['completed_requests']} "
        f"peak_running={bench['decode_concurrency']['peak_running']} "
        f"mean_tpot_ms={tpot:.3f}"
    )
    print(
        f"  set_plan windows={len(plans)} "
        f"prepare_p99_window_median_ms={median(row[4] for row in plans):.3f} "
        f"prepare_p99_window_max_ms={max(row[4] for row in plans):.3f} "
        f"prepare_max_ms={max(row[9] for row in plans):.3f} "
        f"total_p99_window_median_ms={median(row[6] for row in plans):.3f}"
    )
    print(
        f"  arm_native windows={len(arms)} "
        f"worker_lock_p99_window_median_ms={median(row[5] for row in arms):.3f} "
        f"worker_lock_p99_window_max_ms={max(row[5] for row in arms):.3f} "
        f"ledger_lock_p99_window_median_ms={median(row[7] for row in arms):.3f} "
        f"ledger_lock_p99_window_max_ms={max(row[7] for row in arms):.3f} "
        f"total_p99_window_median_ms={median(row[2] for row in arms):.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before-log", type=Path, required=True)
    parser.add_argument("--before-runner", type=Path, required=True)
    parser.add_argument("--after-log", type=Path, required=True)
    parser.add_argument("--after-runner", type=Path, required=True)
    args = parser.parse_args()
    report("before", args.before_log, args.before_runner)
    report("after", args.after_log, args.after_runner)


if __name__ == "__main__":
    main()
