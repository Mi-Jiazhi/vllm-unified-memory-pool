"""Match a profiled writeback launch to its native ticket and event status."""

from __future__ import annotations

import argparse
import bisect
import re
from collections import Counter
from pathlib import Path

from probe_writeback_spin import analyze


COPY = re.compile(
    r"ukv-edge copy_enqueued ns=(\d+) ticket=([^ ]+) layer=([^ ]+) "
    r"stream=(0x[0-9a-f]+)"
)
WAIT = re.compile(
    r"ukv-edge wait ns=(\d+) ticket=([^ ]+) layer=([^ ]+) "
    r"kind=([^ ]+)(?: event=(0x[0-9a-f]+) ready=(\d+))? "
    r"stream=(0x[0-9a-f]+)"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--stream", required=True)
    args = parser.parse_args()
    rows = sorted(analyze(args.trace)["rows"], key=lambda row: row["launch"]["ts"])
    copies = []
    waits = {}
    with args.log.open(errors="replace") as source:
        for line in source:
            if "ukv-edge copy_enqueued" in line:
                match = COPY.search(line)
                if match and match[4] == args.stream:
                    ns, ticket, layer, _ = match.groups()
                    copies.append((int(ns) / 1000, ticket, layer))
            elif "ukv-edge wait" in line:
                match = WAIT.search(line)
                if match and match[7] == args.stream:
                    ns, ticket, layer, kind, event, ready, _ = match.groups()
                    waits[ticket, layer] = (int(ns) / 1000, kind, event, ready)
    copies.sort()
    log_times = [copy[0] for copy in copies]
    first_launch = rows[0]["launch"]["ts"]
    candidates = [
        log_time - first_launch for log_time in log_times
        if 8502110000000 < log_time < 8502140000000
    ]

    def score(offset: float) -> tuple[int, float]:
        matched = 0
        error = 0.0
        for row in rows[:50]:
            expected = row["launch"]["ts"] + row["launch"]["dur"] + offset
            index = bisect.bisect_left(log_times, expected)
            nearby = log_times[max(0, index - 1):index + 2]
            if nearby:
                closest = min(abs(value - expected) for value in nearby)
                if closest < 100:
                    matched += 1
                    error += closest
        return matched, -error

    offset = max(candidates, key=score)
    print("log_copies", len(copies), "profiled_copies", len(rows))
    print("clock_offset_us", round(offset, 3), "score", score(offset))
    matched = []
    for row in rows:
        expected = row["launch"]["ts"] + row["launch"]["dur"] + offset
        index = bisect.bisect_left(log_times, expected)
        nearby = copies[max(0, index - 1):index + 2]
        candidate = min(nearby, key=lambda item: abs(item[0] - expected))
        error = abs(candidate[0] - expected)
        if error < 100:
            matched.append((row, candidate, error))
    print("matched", len(matched))
    print("event_query_status_all", dict(Counter(
        waits.get((copy[1], copy[2]), (None, None, None, "missing"))[3]
        for _, copy, _ in matched
    )))
    print("event_query_status_over_3ms", dict(Counter(
        waits.get((copy[1], copy[2]), (None, None, None, "missing"))[3]
        for row, copy, _ in matched if row["gap_ms"] > 3
    )))
    print("first_20_alignment_candidates")
    for row in rows[:20]:
        expected = row["launch"]["ts"] + row["launch"]["dur"] + offset
        index = bisect.bisect_left(log_times, expected)
        nearby = copies[max(0, index - 1):index + 2]
        candidate = min(nearby, key=lambda item: abs(item[0] - expected))
        print(
            "  launch={:.3f}ms ticket={} layer={} residual={:.1f}us".format(
                row["launch"]["ts"] / 1000, candidate[1], candidate[2],
                candidate[0] - expected,
            )
        )
    for row, log_copy, error in sorted(
        matched, key=lambda item: item[0]["gap_ms"], reverse=True
    )[:20]:
        _, ticket, layer = log_copy
        wait = waits.get((ticket, layer))
        print(
            "gap={:.3f}ms ticket={} layer={} log_alignment={:.1f}us "
            "wait={}".format(row["gap_ms"], ticket, layer, error, wait)
        )


if __name__ == "__main__":
    main()
