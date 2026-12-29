#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Repeat the replay harness on both arms of a kill switch and average.

A single replay run is not enough to judge a ~10us effect: the d2h window
varies run to run. This alternates the arms and reports the mean so a small
difference is distinguishable from noise.

Usage:
    .vllm/bin/python pd_dsv4_run/ab_replay_switch.py \
        --task <recording>.pt --switch UNIFIED_KV_ADMISSION_PINNED_REUSE \
        --rounds 3
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HARNESS = REPO / "tests/v1/unified_kv/admission_replay.py"
PYTHON = REPO / ".vllm/bin/python"
LINES = {
    # tag -> (substring identifying the trace line, fields to report)
    "d2h": ("d2h sub", ("total", "prologue", "allocs", "copies", "sync",
                        "group_set", "group_emit", "other")),
    "process": ("ukv-admission process", ("total_p50", "d2h", "rows", "widen",
                                          "plan", "enqueue", "commit")),
}


def one_run(task: str, switch: str, value: str, iters: int, tag: str) -> dict:
    needle, fields = LINES[tag]
    env = dict(os.environ)
    env[switch] = value
    proc = subprocess.run(
        [str(PYTHON), str(HARNESS), "--task", task,
         "--iters", str(iters), "--warmup", "20"],
        capture_output=True, text=True, env=env, cwd=str(REPO),
    )
    lines = [l for l in proc.stderr.splitlines() if needle in l]
    if not lines:
        sys.exit(f"no '{needle}' line; stderr tail:\n{proc.stderr[-2000:]}")
    found = dict(re.findall(r"(\w+)=(-?[\d.]+)", lines[-1]))
    return {k: float(found[k]) * 1000 for k in fields if k in found}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--switch", required=True)
    ap.add_argument("--on", default="1")
    ap.add_argument("--off", default="0")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=220)
    ap.add_argument("--line", choices=sorted(LINES), default="d2h",
                    help="which trace line to compare")
    args = ap.parse_args()
    fields = LINES[args.line][1]

    runs: dict[str, list[dict]] = {"on": [], "off": []}
    # Alternate so a drift in machine state cannot masquerade as an effect.
    for _ in range(args.rounds):
        runs["on"].append(
            one_run(args.task, args.switch, args.on, args.iters, args.line))
        runs["off"].append(
            one_run(args.task, args.switch, args.off, args.iters, args.line))

    key = fields[0]
    print(f"switch={args.switch}  on={args.on} off={args.off}  "
          f"rounds={args.rounds}  iters={args.iters}  line={args.line}\n")
    means = {}
    for arm in ("on", "off"):
        rs = runs[arm]
        means[arm] = {k: sum(r[k] for r in rs) / len(rs) for k in rs[0]}
        totals = ",".join(f"{r[key]:.0f}" for r in rs)
        body = "  ".join(f"{k}={means[arm][k]:5.1f}" for k in fields
                         if k in means[arm])
        print(f"{arm.upper():3s} {key}={means[arm][key]:6.1f}us "
              f"(per-run {totals})")
        print(f"    {body}")
    delta = means["on"][key] - means["off"][key]
    pct = 100.0 * delta / means["off"][key]
    print(f"\nON - OFF = {delta:+.1f}us ({pct:+.1f}%)")
    spread = max(abs(r[key] - means[a][key])
                 for a in ("on", "off") for r in runs[a])
    print(f"largest single-run deviation from its arm mean: {spread:.1f}us")
    if abs(delta) < spread:
        print("=> the difference is smaller than run-to-run spread: NOT "
              "resolvable by this harness.")


if __name__ == "__main__":
    main()
