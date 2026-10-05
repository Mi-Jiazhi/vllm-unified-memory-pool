"""Correlate writeback launches, GPU starts, and source-event status."""

import bisect
import itertools
import re
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def percentile(values, percent):
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[round((len(ordered) - 1) * percent / 100)]


def main(database_path, log_path):
    db = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    name_ids = dict(db.execute("SELECT value, id FROM StringIds"))
    kernels = list(
        db.execute(
            "SELECT start, end, deviceId, streamId, correlationId, globalPid "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE shortName=? ORDER BY start",
            (name_ids["ukv_writeback_copy_pages"],),
        )
    )
    correlations = sorted({row["correlationId"] for row in kernels})
    placeholders = ",".join("?" for _ in correlations)
    launches = list(
        db.execute(
            "SELECT start, end, globalTid, correlationId "
            "FROM CUPTI_ACTIVITY_KIND_RUNTIME "
            f"WHERE correlationId IN ({placeholders}) AND nameId=?",
            (*correlations, name_ids["cudaLaunchKernel_v7000"]),
        )
    )
    launch_by_id = defaultdict(list)
    for row in launches:
        launch_by_id[row["correlationId"]].append(row)
    nvtx = defaultdict(list)
    for row in db.execute(
        "SELECT start, end, text, globalTid FROM NVTX_EVENTS "
        "WHERE text LIKE 'ukv/writeback ticket=%' AND end IS NOT NULL"
    ):
        nvtx[row["globalTid"]].append(row)
    for ranges in nvtx.values():
        ranges.sort(key=lambda row: row["start"])

    copy_rows = []
    for kernel in kernels:
        pid = kernel["globalPid"]
        candidates = [
            row
            for row in launch_by_id[kernel["correlationId"]]
            if row["globalTid"] & ~0xFFFFFF == pid
            and row["end"] <= kernel["start"]
        ]
        if not candidates:
            continue
        launch = max(candidates, key=lambda row: row["end"])
        ranges = nvtx.get(launch["globalTid"], [])
        possible = [
            row
            for row in ranges
            if row["start"] <= launch["start"] <= row["end"]
        ]
        label = min(possible, key=lambda row: row["end"] - row["start"])[
            "text"
        ] if possible else None
        copy_rows.append(
            {
                "kernel": kernel,
                "launch": launch,
                "label": label,
                "gap_ns": kernel["start"] - launch["end"],
            }
        )

    event_re = re.compile(
        r"ukv-edge (wait|copy_enqueued) ns=(\d+) ticket=([^ ]+) "
        r"layer=([^ ]+).*?stream=(0x[\da-f]+)"
    )
    arm_re = re.compile(
        r"ukv-edge arm ns=\d+ ticket=([^ ]+) layer=([^ ]+) "
        r"event=(0x[\da-f]+)"
    )
    wait_event_re = re.compile(
        r"ukv-edge wait ns=\d+ ticket=([^ ]+) layer=([^ ]+) "
        r"kind=event event=(0x[\da-f]+)"
    )
    log_wait = {}
    log_copies = []
    armed_events = set()
    waited_events = []
    for line in Path(log_path).open():
        if arm_match := arm_re.search(line):
            armed_events.add(arm_match.groups())
        if wait_match := wait_event_re.search(line):
            waited_events.append(wait_match.groups())
        match = event_re.search(line)
        if not match:
            continue
        kind, ns, ticket, layer, stream = match.groups()
        ready_match = re.search(r"ready=(\d+)", line)
        ready = ready_match.group(1) if ready_match else None
        key = ticket, layer, stream
        if kind == "wait":
            log_wait[key] = (int(ns), ready)
        else:
            log_copies.append(
                {
                    "ns": int(ns),
                    "ticket": ticket,
                    "layer": layer,
                    "stream": stream,
                    "wait": log_wait.get(key),
                }
            )

    label_re = re.compile(r"ticket=([^ ]+) layer=([^ ]+)")
    by_label = defaultdict(list)
    for row in copy_rows:
        if row["label"]:
            match = label_re.search(row["label"])
            if match:
                by_label[match.groups()].append(row)
    log_by_label = defaultdict(list)
    for row in log_copies:
        log_by_label[(row["ticket"], row["layer"])].append(row)

    kernel_ends = sorted(row["launch"]["end"] for row in copy_rows)
    log_times = sorted(row["ns"] for row in log_copies)
    offset = statistics.median(
        log_ns - runtime_ns
        for log_ns, runtime_ns in zip(log_times, kernel_ends)
    )
    paired = []
    unmatched = []
    for key, rows in by_label.items():
        logs = log_by_label.get(key, [])
        if len(rows) != len(logs) or len(rows) > 8:
            unmatched.append((key, len(rows), len(logs)))
            continue
        best = min(
            itertools.permutations(logs),
            key=lambda order: sum(
                abs(log["ns"] - row["launch"]["end"] - offset)
                for row, log in zip(rows, order)
            ),
        )
        paired.extend(zip(rows, best))

    wait_id = name_ids["cudaStreamWaitEvent_v3020"]
    relevant_tids = sorted({row["launch"]["globalTid"] for row in copy_rows})
    tid_placeholders = ",".join("?" for _ in relevant_tids)
    runtime_waits = defaultdict(list)
    for row in db.execute(
        "SELECT start, end, globalTid, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
        f"WHERE nameId=? AND globalTid IN ({tid_placeholders}) ORDER BY start",
        (wait_id, *relevant_tids),
    ):
        runtime_waits[row["globalTid"]].append(row)
    wait_starts = {
        tid: [row["start"] for row in rows]
        for tid, rows in runtime_waits.items()
    }

    relevant_wait_ids = {
        row["correlationId"] for rows in runtime_waits.values() for row in rows
    }
    sync_by_id = defaultdict(list)
    for row in db.execute(
        "SELECT correlationId, globalPid, deviceId, eventId, eventSyncId "
        "FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION WHERE syncType=2"
    ):
        if row["correlationId"] in relevant_wait_ids:
            sync_by_id[row["correlationId"]].append(row)
    completion_by_key = {}
    for row in db.execute(
        "SELECT timestamp, globalPid, deviceId, eventId, eventSyncId "
        "FROM CUPTI_ACTIVITY_KIND_CUDA_EVENT"
    ):
        completion_by_key[
            row["globalPid"], row["deviceId"], row["eventId"],
            row["eventSyncId"]
        ] = row["timestamp"]

    prior_ops = defaultdict(list)
    stream_ids = sorted({row["kernel"]["streamId"] for row in copy_rows})
    stream_placeholders = ",".join("?" for _ in stream_ids)
    for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY"):
        for row in db.execute(
            f"SELECT start, end, deviceId, streamId, globalPid FROM {table} "
            f"WHERE streamId IN ({stream_placeholders})",
            stream_ids,
        ):
            prior_ops[row["deviceId"], row["globalPid"], row["streamId"]].append(
                (row["start"], row["end"])
            )
    for ops in prior_ops.values():
        ops.sort()
    graphs_by_key = defaultdict(list)
    for graph in db.execute(
        "SELECT start, end, deviceId, globalPid "
        "FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE"
    ):
        graphs_by_key[graph["deviceId"], graph["globalPid"]].append(
            (graph["start"], graph["end"])
        )
    for graphs in graphs_by_key.values():
        graphs.sort()

    ready_counts = Counter()
    gap_by_ready = defaultdict(list)
    wait_before = 0
    mismatches = []
    source_completion = defaultdict(list)
    queued_predecessor = defaultdict(list)
    residual_after_source = defaultdict(list)
    missing_source = 0
    missing_examples = []
    details = []
    for row, log in paired:
        detail = {
            "row": row, "log": log, "source": None, "prior": None,
            "graph_coverage": 0.0, "last_graph_end": None,
        }
        details.append(detail)
        readiness = log["wait"][1] if log["wait"] else "missing"
        ready_counts[readiness] += 1
        gap_by_ready[readiness].append(row["gap_ns"] / 1e6)
        tid = row["launch"]["globalTid"]
        waits = runtime_waits[tid]
        idx = bisect.bisect_left(
            wait_starts[tid], row["launch"]["start"]
        ) - 1
        if idx >= 0 and row["launch"]["start"] - waits[idx]["start"] < 1_000_000:
            wait_before += 1
            wait_id = waits[idx]["correlationId"]
            syncs = [
                sync for sync in sync_by_id[wait_id]
                if sync["globalPid"] == row["kernel"]["globalPid"]
            ]
            if syncs:
                sync = syncs[0]
                completion = completion_by_key.get(
                    (
                        sync["globalPid"], row["kernel"]["deviceId"],
                        sync["eventId"], sync["eventSyncId"]
                    )
                )
                if completion is not None:
                    detail["source"] = completion
                    source_completion[readiness].append(
                        (completion - row["launch"]["end"]) / 1e6
                    )
                    residual_after_source[readiness].append(
                        (
                            row["kernel"]["start"]
                            - max(completion, row["launch"]["end"])
                        ) / 1e6
                    )
                else:
                    missing_source += 1
                    if len(missing_examples) < 5:
                        missing_examples.append((wait_id, tuple(sync), row["label"]))
            else:
                missing_source += 1
                if len(missing_examples) < 5:
                    missing_examples.append((wait_id, "no-sync", row["label"]))
        stream_key = (
            row["kernel"]["deviceId"], row["kernel"]["globalPid"],
            row["kernel"]["streamId"]
        )
        predecessors = [
            end for start, end in prior_ops[stream_key]
            if start < row["kernel"]["start"]
            and end <= row["kernel"]["start"]
        ]
        if predecessors:
            detail["prior"] = max(predecessors)
            queued_predecessor[readiness].append(
                (max(predecessors) - row["launch"]["end"]) / 1e6
            )
        graph_key = (row["kernel"]["deviceId"], row["kernel"]["globalPid"])
        lower = row["launch"]["end"]
        upper = row["kernel"]["start"]
        intersecting = sorted(
            (max(lower, start), min(upper, end))
            for start, end in graphs_by_key[graph_key]
            if start < upper and end > lower
        )
        merged_graphs = []
        for start, end in intersecting:
            if not merged_graphs or start > merged_graphs[-1][1]:
                merged_graphs.append([start, end])
            else:
                merged_graphs[-1][1] = max(end, merged_graphs[-1][1])
        detail["graph_coverage"] = sum(
            end - start for start, end in merged_graphs
        ) / (upper - lower)
        finished_graphs = [
            end for start, end in graphs_by_key[graph_key]
            if start < upper and lower < end <= upper
        ]
        if finished_graphs:
            detail["last_graph_end"] = max(finished_graphs)
        alignment_ms = (
            log["ns"] - row["launch"]["end"] - offset
        ) / 1e6
        if abs(alignment_ms) > 2:
            mismatches.append((row["label"], round(alignment_ms, 3)))

    print(f"GPU copy kernels: {len(kernels)}")
    print(
        f"Event waits with same-ticket, same-layer arm: "
        f"{sum(key in armed_events for key in waited_events)}/"
        f"{len(waited_events)}"
    )
    print(f"Kernels matched to launches: {len(copy_rows)}")
    print(f"Copied pages logged: {len(log_copies)}")
    print(f"Kernel/log matched by ticket and time: {len(paired)}")
    print(f"Unmatched ticket groups: {unmatched[:8]}")
    print(f"Large clock-alignment residuals (>2ms): {mismatches[:8]}")
    print(f"Preceding wait API within 1ms: {wait_before}/{len(paired)}")
    for readiness, gaps in sorted(gap_by_ready.items()):
        print(
            f"Event query status {readiness}: count={len(gaps)} "
            f"median={percentile(gaps, 50):.3f}ms "
            f"p90={percentile(gaps, 90):.3f}ms "
            f"max={max(gaps):.3f}ms "
            f">1ms={sum(gap > 1 for gap in gaps)} "
            f">3ms={sum(gap > 3 for gap in gaps)}"
        )
    print(f"Event query counts: {dict(ready_counts)}")
    print(f"Missing event completion marker: {missing_source}")
    print(f"Missing examples: {missing_examples}")
    for readiness in sorted(gap_by_ready):
        completions = source_completion[readiness]
        residuals = residual_after_source[readiness]
        predecessors = queued_predecessor[readiness]
        print(
            f"Status {readiness}: source event completed after launch return "
            f"{sum(value > 0 for value in completions)}/{len(completions)}, "
            f"event completion median rel launch={percentile(completions, 50)}ms, "
            f"max={max(completions) if completions else None}ms, "
            f"residual >3ms={sum(value > 3 for value in residuals)}/"
            f"{len(residuals)}, "
            f"earlier stream work still running after launch return "
            f"{sum(value > 0 for value in predecessors)}/{len(predecessors)}"
        )
    long_gaps = [
        detail for detail in details if detail["row"]["gap_ns"] > 3_000_000
    ]
    close_graph_count = sum(
        detail["last_graph_end"] is not None
        and 0 <= detail["row"]["kernel"]["start"] - detail["last_graph_end"] < 20_000
        for detail in long_gaps
    )
    print(
        f"Gaps >3ms: {len(long_gaps)}, graph trace covers >80% "
        f"in {sum(detail['graph_coverage'] > .8 for detail in long_gaps)}, "
        f"last graph ends <20us before copy in {close_graph_count}"
    )
    for device in sorted({detail["row"]["kernel"]["deviceId"] for detail in details}):
        group = [
            detail for detail in details
            if detail["row"]["kernel"]["deviceId"] == device
        ]
        delays = [detail["row"]["gap_ns"] / 1e6 for detail in group]
        print(
            f"Device {device}: copies={len(group)} "
            f"event_ready={sum(detail['log']['wait'][1] == '0' for detail in group)} "
            f">1ms={sum(delay > 1 for delay in delays)} "
            f">3ms={sum(delay > 3 for delay in delays)} "
            f"max={max(delays):.3f}ms"
        )
    print("Longest launch-to-GPU gaps:")
    for detail in sorted(
        details, key=lambda value: value["row"]["gap_ns"], reverse=True
    )[:16]:
        row, log = detail["row"], detail["log"]
        launch_end = row["launch"]["end"]
        source_rel = (
            (detail["source"] - launch_end) / 1e6
            if detail["source"] is not None else None
        )
        prior_rel = (
            (detail["prior"] - launch_end) / 1e6
            if detail["prior"] is not None else None
        )
        graph_end_gap_us = (
            (row["kernel"]["start"] - detail["last_graph_end"]) / 1e3
            if detail["last_graph_end"] is not None else None
        )
        print(
            f"  {row['gap_ns'] / 1e6:.3f}ms "
            f"status={log['wait'][1] if log['wait'] else 'missing'} "
            f"source_end={source_rel}ms "
            f"prior_end={prior_rel}ms "
            f"graph_cover={detail['graph_coverage']:.1%} "
            f"graph_end_before_copy={graph_end_gap_us}us "
            f"device={row['kernel']['deviceId']} "
            f"pid={row['kernel']['globalPid']} "
            f"launch_end={launch_end} gpu_start={row['kernel']['start']} "
            f"{row['label']}"
        )
    print("Other GPU kernels during selected gaps:")
    selected = sorted(
        details, key=lambda value: value["row"]["gap_ns"], reverse=True
    )[:3]
    for detail in selected:
        row = detail["row"]
        lower, upper = row["launch"]["end"], row["kernel"]["start"]
        other = list(
            db.execute(
                "SELECT start, end, streamId, shortName, globalPid "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=? "
                "AND start<? AND end>? ORDER BY start",
                (row["kernel"]["deviceId"], upper, lower),
            )
        )
        intervals = sorted(
            (max(lower, kernel["start"]), min(upper, kernel["end"]))
            for kernel in other
        )
        merged = []
        for start, end in intervals:
            if not merged or start > merged[-1][1]:
                merged.append([start, end])
            else:
                merged[-1][1] = max(end, merged[-1][1])
        covered = sum(end - start for start, end in merged)
        top_names = Counter(
            db.execute(
                "SELECT value FROM StringIds WHERE id=?",
                (kernel["shortName"],),
            ).fetchone()[0]
            for kernel in other
        ).most_common(5)
        same_process_count = sum(
            kernel["globalPid"] == row["kernel"]["globalPid"]
            for kernel in other
        )
        print(
            f"  device={row['kernel']['deviceId']} {row['label']} "
            f"other_kernels={len(other)} "
            f"covered={covered / (upper - lower):.1%} "
            f"same_process={same_process_count} "
            f"streams={sorted({kernel['streamId'] for kernel in other})} "
            f"names={top_names}"
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
