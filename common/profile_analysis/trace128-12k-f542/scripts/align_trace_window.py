"""Align profiler steps with decode concurrency samples."""

import argparse
import gzip
import json
import time
from datetime import datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--bench", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.trace, "rt") as source:
        trace = json.load(source)
    bench = json.loads(args.bench.read_text())
    samples = bench["metrics_samples"]["decode"]
    steps = [
        event
        for event in trace["traceEvents"]
        if event.get("name", "").startswith("ProfilerStep#")
        and "ts" in event
        and event.get("dur", 0) >= 1000
    ]
    offset = time.time() - time.perf_counter()
    base_epoch = trace["baseTimeNanoseconds"] / 1e9
    print("trace", args.trace)
    print("step_events", len(steps))
    print("clock_offset_s", offset)
    for step in sorted(steps, key=lambda event: event["ts"]):
        start_epoch = base_epoch + step["ts"] / 1e6
        end_epoch = base_epoch + (step["ts"] + step["dur"]) / 1e6
        step_samples = [
            sample[1]
            for sample in samples
            if start_epoch - offset <= sample[0] <= end_epoch - offset
            and sample[1] >= 0
        ]
        closest = min(
            samples,
            key=lambda sample: abs(sample[0] - (start_epoch - offset)),
        )
        print(
            step["name"],
            "start=", datetime.fromtimestamp(start_epoch).isoformat(),
            "duration_ms=", round(step["dur"] / 1000, 3),
            "nearest_running=", closest[1],
            "running_inside=", f"{min(step_samples)}..{max(step_samples)}"
            if step_samples else "none",
        )


if __name__ == "__main__":
    main()
