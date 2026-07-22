#!/usr/bin/env python
"""Analyze LServe Unified KV Phase 0 request-plan debug logs."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RequestPlan:
    """Parsed per-request LServe Unified KV Phase 0 plan."""

    request_id: str
    prompt_tokens: int
    retrieval_logical_pages: int
    retrieval_local_pages: int
    retrieval_remote_pages: int
    retrieval_transfer_pages: int
    retrieval_full_bytes: int
    retrieval_transfer_bytes: int
    streaming_physical_pages: int
    streaming_transfer_pages: int
    streaming_transfer_bytes: int


def _parse_int_field(line: str, name: str) -> int:
    """Parse one integer key-value field from a request-plan log line."""
    match = re.search(rf"\b{name}=(-?\d+)", line)
    if match is None:
        return 0
    return int(match.group(1))


def _parse_str_field(line: str, name: str) -> str:
    """Parse one string key-value field from a request-plan log line."""
    match = re.search(rf"\b{name}=([^ ]+)", line)
    if match is None:
        return ""
    return match.group(1)


def parse_request_plan_line(line: str) -> RequestPlan | None:
    """Parse one Phase 0 request-plan log line if present."""
    if "[LSERVE_UNIFIED_KV_DEBUG]" not in line:
        return None
    if "phase0 request_plan" not in line:
        return None
    return RequestPlan(
        request_id=_parse_str_field(line, "request_id"),
        prompt_tokens=_parse_int_field(line, "prompt_tokens"),
        retrieval_logical_pages=_parse_int_field(
            line, "retrieval_logical_pages"
        ),
        retrieval_local_pages=_parse_int_field(line, "retrieval_local_pages"),
        retrieval_remote_pages=_parse_int_field(line, "retrieval_remote_pages"),
        retrieval_transfer_pages=_parse_int_field(
            line, "retrieval_transfer_pages"
        ),
        retrieval_full_bytes=_parse_int_field(line, "retrieval_full_bytes"),
        retrieval_transfer_bytes=_parse_int_field(
            line, "retrieval_transfer_bytes"
        ),
        streaming_physical_pages=_parse_int_field(
            line, "streaming_physical_pages"
        ),
        streaming_transfer_pages=_parse_int_field(
            line, "streaming_transfer_pages"
        ),
        streaming_transfer_bytes=_parse_int_field(
            line, "streaming_transfer_bytes"
        ),
    )


def iter_request_plans(paths: list[Path]) -> list[RequestPlan]:
    """Read log files and return all Phase 0 request-plan entries."""
    plans: list[RequestPlan] = []
    for path in paths:
        with path.open("r", encoding="utf-8", errors="replace") as infile:
            for line in infile:
                plan = parse_request_plan_line(line)
                if plan is not None:
                    plans.append(plan)
    return plans


def select_pages(
    num_pages: int,
    *,
    policy: str,
    page_budget: int,
    stride: int,
) -> int:
    """Estimate how many retrieval pages a warm policy would keep."""
    if num_pages <= 0:
        return 0
    if policy == "all":
        selected = list(range(num_pages))
    elif policy == "stride":
        selected = [idx for idx in range(num_pages) if idx % max(1, stride) == 0]
    elif policy in {"recent", "score_topk"}:
        if page_budget > 0:
            selected = list(range(max(0, num_pages - page_budget), num_pages))
        else:
            selected = list(range(num_pages))
    else:
        raise ValueError(f"Unsupported policy: {policy}")

    last_page = num_pages - 1
    if last_page not in selected:
        selected.append(last_page)
    if page_budget > 0 and len(selected) > page_budget:
        selected = selected[:page_budget]
        if last_page not in selected:
            selected[-1] = last_page
    return len(set(selected))


def estimate_retrieval_bytes(
    plan: RequestPlan,
    *,
    policy: str,
    page_budget: int,
    stride: int,
) -> int:
    """Estimate retrieval transfer bytes for one request under a warm policy."""
    if plan.retrieval_logical_pages <= 0:
        return 0
    bytes_per_logical_page = (
        plan.retrieval_full_bytes / plan.retrieval_logical_pages
    )
    selected = select_pages(
        plan.retrieval_logical_pages,
        policy=policy,
        page_budget=page_budget,
        stride=stride,
    )
    return int(round(selected * bytes_per_logical_page))


def format_bytes(num_bytes: int) -> str:
    """Format a byte count using binary units."""
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TiB"


def print_summary(
    plans: list[RequestPlan],
    *,
    policy: str,
    page_budget: int,
    stride: int,
) -> None:
    """Print aggregate Phase 0 memory and transfer estimates."""
    if not plans:
        print("No Phase 0 request_plan entries found.")
        return

    full_retrieval_bytes = sum(plan.retrieval_full_bytes for plan in plans)
    actual_retrieval_bytes = sum(
        plan.retrieval_transfer_bytes for plan in plans
    )
    estimated_retrieval_bytes = sum(
        estimate_retrieval_bytes(
            plan,
            policy=policy,
            page_budget=page_budget,
            stride=stride,
        )
        for plan in plans
    )
    streaming_bytes = sum(plan.streaming_transfer_bytes for plan in plans)
    logical_pages = sum(plan.retrieval_logical_pages for plan in plans)
    actual_pages = sum(plan.retrieval_transfer_pages for plan in plans)

    actual_saved = full_retrieval_bytes - actual_retrieval_bytes
    estimated_saved = full_retrieval_bytes - estimated_retrieval_bytes
    print(f"requests: {len(plans)}")
    print(f"retrieval logical pages: {logical_pages}")
    print(f"actual retrieval transfer pages: {actual_pages}")
    print(f"full retrieval bytes: {format_bytes(full_retrieval_bytes)}")
    print(f"actual retrieval transfer bytes: {format_bytes(actual_retrieval_bytes)}")
    print(f"actual retrieval saved bytes: {format_bytes(actual_saved)}")
    print(f"streaming transfer bytes: {format_bytes(streaming_bytes)}")
    print(
        "estimated retrieval transfer bytes "
        f"({policy}, budget={page_budget}, stride={stride}): "
        f"{format_bytes(estimated_retrieval_bytes)}"
    )
    print(f"estimated retrieval saved bytes: {format_bytes(estimated_saved)}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the Phase 0 analyzer."""
    parser = argparse.ArgumentParser(
        description="Analyze LServe Unified KV Phase 0 request-plan logs."
    )
    parser.add_argument("logs", nargs="+", type=Path, help="Log files to parse.")
    parser.add_argument(
        "--policy",
        choices=("all", "stride", "recent", "score_topk"),
        default="stride",
        help="Warm-page policy to estimate offline.",
    )
    parser.add_argument(
        "--page-budget",
        type=int,
        default=0,
        help="Maximum warm retrieval pages per request; 0 means unlimited.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=3,
        help="Stride for the stride warm-page policy.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the Phase 0 analyzer from command-line arguments."""
    args = parse_args()
    plans = iter_request_plans(args.logs)
    print_summary(
        plans,
        policy=args.policy,
        page_budget=max(0, args.page_budget),
        stride=max(1, args.stride),
    )


if __name__ == "__main__":
    main()
