# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Token-granular vs page-granular LRU miss-rate simulation.

General principle: a paged cache trades capacity locality for transfer
granularity — one miss moves a whole line (page) of tokens, so a line whose
other tokens are never selected wastes both memory and bandwidth. This
script replays ONE request's recorded indexer selections (policy-independent
top-k token indices per decode step) through an LRU with a configurable line
granularity, under an equal-byte-budget capacity, and reports the miss rate
per (granularity, capacity). At granularity 1 (token LRU) a miss moves exactly
the token demanded; at granularity 16 it reproduces the deployed page system.

The cache starts cold in all configurations, so the comparison isolates the
granularity effect from the deployed system's warm-set handoff and pool
pressure (the deployed mask is printed separately as a reference).

Usage:
    .vllm/bin/python pd_dsv4_run/simulate_token_lru.py \
        pd_dsv4_run/miss_trace_bs16/layer14_request_steps1_10.json
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

PAGE_TOKENS = 16  # compressed tokens per deployed page (the g=16 line)


def simulate(steps: list[dict], *, granularity: int, budget_pages: int) -> dict:
    """Run line-granular LRU over the recorded selections.

    Lines are aligned token groups of ``granularity``; capacity is
    ``budget_pages`` pages' worth of tokens, so line capacity is
    budget_pages * PAGE_TOKENS / granularity — the byte budget is identical
    across granularities. Accesses replay each step's top-k order; a miss
    fetches the whole line (the prefetch effect that pages enjoy).
    """
    cap_lines = budget_pages * PAGE_TOKENS // granularity
    lru: OrderedDict[int, None] = OrderedDict()
    total = 0
    misses = 0
    tokens_transferred = 0
    per_step: list[float] = []
    for step in steps:
        step_misses = 0
        for token in step["topk_indices"]:
            line = token // granularity
            total += 1
            if line in lru:
                lru.move_to_end(line)  # LRU touch on every access
                continue
            misses += 1
            step_misses += 1
            while len(lru) >= cap_lines:
                lru.popitem(last=False)  # evict least-recently-used line
            lru[line] = None  # fetch: whole line becomes resident
            tokens_transferred += granularity
        per_step.append(step_misses / len(step["topk_indices"]))
    return {
        "granularity": granularity,
        "budget_pages": budget_pages,
        "capacity_tokens": budget_pages * PAGE_TOKENS,
        "line_capacity": cap_lines,
        "total_accesses": total,
        "misses": misses,
        "miss_rate": misses / total if total else 0.0,
        "tokens_transferred": tokens_transferred,
        "per_step_miss_rate": [round(r, 4) for r in per_step],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="layer14_request_steps JSON")
    parser.add_argument(
        "--granularities",
        default="16,8,4,2,1",
        help="Token-per-line sizes to sweep (16 = the deployed page).",
    )
    parser.add_argument(
        "--budget-pages",
        default="8,16,32,64",
        help="Capacity sweep, in 16-token pages of memory.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    payload = json.loads(args.data.read_text(encoding="utf-8"))
    steps = payload["steps"]
    # Reference: what the deployed (16-token page, warm-set, shared-pool)
    # system actually missed on these same rows.
    deployed = [
        sum(m) / len(m) for m in (s["page_miss_mask"] for s in steps)
    ]
    deployed_total = sum(sum(s["page_miss_mask"]) for s in steps) / sum(
        len(s["page_miss_mask"]) for s in steps
    )

    distinct = sorted({t for s in steps for t in s["topk_indices"]})
    print(f"request={payload['request_id']}")
    print(f"layer={payload['layer']}, steps={len(steps)}, "
          f"accesses/step={len(steps[0]['topk_indices'])}")
    print(f"distinct tokens touched: {len(distinct)} "
          f"(span {distinct[0]}..{distinct[-1]})")
    print(f"deployed page system miss rate on these rows: "
          f"{deployed_total:.2%} (per step: "
          f"{[round(r, 3) for r in deployed]})")
    print()

    granularities = [int(g) for g in args.granularities.split(",")]
    budgets = [int(b) for b in args.budget_pages.split(",")]
    results = []
    header = (
        f"{'line g':>6} | " + " | ".join(
            f"{b * PAGE_TOKENS:>6} tok" for b in budgets
        )
    )
    print(header)
    print("-" * len(header))
    for g in granularities:
        row = []
        for budget in budgets:
            r = simulate(steps, granularity=g, budget_pages=budget)
            results.append(r)
            row.append(f"{r['miss_rate']:7.2%} / {r['tokens_transferred']:5d}B")
        label = f"{g:>6}" + (" (page)" if g == PAGE_TOKENS else
                             " (token)" if g == 1 else "")
        print(f"{label:>13} | " + " | ".join(f"{c:>19}" for c in row))
    print("\n(each cell: miss rate / tokens transferred; capacity in tokens "
          "is identical across granularities per column; cache starts cold)")

    if args.output is not None:
        args.output.write_text(
            json.dumps(
                {
                    "source": str(args.data),
                    "request_id": payload["request_id"],
                    "layer": payload["layer"],
                    "deployed_reference_miss_rate": deployed_total,
                    "results": results,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
