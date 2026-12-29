"""Compare the split-attention host path in two sets of profiler traces."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path


def _median_us(events: list[dict]) -> float | None:
    if not events:
        return None
    return round(statistics.median(event["dur"] for event in events), 3)


def _p95_us(events: list[dict]) -> float | None:
    if not events:
        return None
    durations = sorted(event["dur"] for event in events)
    return round(durations[math.ceil(0.95 * len(durations)) - 1], 3)


def _nested_count(parent: dict, events: list[dict]) -> int:
    end = parent["ts"] + parent["dur"]
    return sum(
        event.get("tid") == parent.get("tid")
        and parent["ts"] <= event["ts"]
        and event["ts"] + event.get("dur", 0) <= end
        for event in events
    )


def _summarize(path: Path) -> dict:
    with gzip.open(path, "rt") as source:
        events = json.load(source)["traceEvents"]
    cpu = [
        event
        for event in events
        if event.get("cat") == "python_function" and event.get("ph") == "X"
    ]
    forward = [
        event for event in cpu if "_forward_decode_split" in event.get("name", "")
    ]
    wait = [
        event
        for event in cpu
        if "staging_provider.py" in event.get("name", "")
        and "): wait_stream" in event["name"]
    ]
    remote = [
        event
        for event in cpu
        if "flashmla.py" in event.get("name", "")
        and event["name"].endswith("): _remote_tail")
    ]
    graph_run = [
        event
        for event in cpu
        if "eager_graph.py" in event.get("name", "")
        and "): run" in event["name"]
    ]
    launches = [
        event
        for event in events
        if event.get("cat") in ("cuda_runtime", "cuda_driver")
        and "cudaGraphLaunch" in event.get("name", "")
    ]
    kernels = [event for event in events if event.get("cat") == "kernel"]
    labels = Counter(
        event["name"]
        for event in events
        if event.get("name", "").startswith("inflight_reqs=")
    )
    return {
        "trace": str(path),
        "batch_labels": dict(labels),
        "forward_calls": len(forward),
        "forward_median_us": _median_us(forward),
        "forward_p95_us": _p95_us(forward),
        "wait_stream_calls": len(wait),
        "wait_stream_median_us": _median_us(wait),
        "remote_tail_python_calls": len(remote),
        "remote_tail_median_us": _median_us(remote),
        "graph_run_python_calls": len(graph_run),
        "graph_launch_inside_forward": sum(
            _nested_count(parent, launches) for parent in forward
        ),
        "in_graph_completion_wait_kernels": sum(
            "ukv_wait_completion_in_graph_kernel" in event.get("name", "")
            for event in kernels
        ),
        "writeback_copy_kernels": sum(
            "ukv_writeback_copy_pages" in event.get("name", "")
            for event in kernels
        ),
    }


def _traces(root: Path) -> dict[int, Path]:
    result = {}
    for path in root.glob("*rank*.trace.json.gz"):
        match = re.search(r"rank(\d+)\.", path.name)
        if match:
            result[int(match.group(1))] = path
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = _traces(args.baseline)
    current = _traces(args.current)
    if set(baseline) != set(current) or len(current) != 4:
        raise ValueError("Expected matching trace files for all four ranks")
    result = {
        str(rank): {
            "baseline": _summarize(baseline[rank]),
            "current": _summarize(current[rank]),
        }
        for rank in sorted(current)
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    for rank, pair in result.items():
        old, new = pair["baseline"], pair["current"]
        print(
            "rank", rank,
            "forward", old["forward_calls"], new["forward_calls"],
            "forward_median_us", old["forward_median_us"],
            new["forward_median_us"],
            "wait_stream", old["wait_stream_calls"],
            new["wait_stream_calls"],
            "remote_tail_python", old["remote_tail_python_calls"],
            new["remote_tail_python_calls"],
            "graph_launch_inside_forward", old["graph_launch_inside_forward"],
            new["graph_launch_inside_forward"],
        )


if __name__ == "__main__":
    main()
