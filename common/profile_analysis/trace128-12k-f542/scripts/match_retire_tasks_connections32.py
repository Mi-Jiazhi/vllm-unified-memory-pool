import bisect
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


root = Path("profile_analysis/trace128-12k-f542")
trace = next((root / "traces-connections32").glob("*rank0*.gz"))
log = Path(
    "/tmp/trace128-12k-f542-analysis/"
    "fused-bs128-connections32-20260930/decode.log"
)
with gzip.open(trace, "rt") as source:
    events = json.load(source)["traceEvents"]
runtime = {
    e.get("args", {}).get("correlation"): e
    for e in events
    if e.get("cat") in ("cuda_runtime", "cuda_driver")
}
copies = sorted(
    (
        (e, runtime[e["args"]["correlation"]])
        for e in events
        if e.get("cat") == "kernel"
        and "ukv_writeback_copy_pages" in e["name"]
        and e.get("args", {}).get("correlation") in runtime
    ),
    key=lambda pair: pair[1]["ts"],
)
retires = sorted(
    (e for e in events
     if e.get("cat") == "python_function"
     and "_retire_writebacks_before_commit" in e["name"]),
    key=lambda e: e["ts"],
)
pattern = re.compile(
    r"ukv-edge (submit|arm|plan|wait|copy_enqueued) ns=(\d+) "
    r"ticket=(1:\d+) layer=([^ ]+)"
)
stream_pattern = re.compile(r" stream=(0x[0-9a-f]+)")
event_pattern = re.compile(r" event=(0x[0-9a-f]+)")
by_stream = defaultdict(list)
for line in log.open(errors="replace"):
    if "ukv-edge copy_enqueued" not in line:
        continue
    match = pattern.search(line)
    if not match:
        continue
    kind, ns, ticket, layer = match.groups()
    instant = int(ns) / 1000
    stream = stream_pattern.search(line)
    if kind == "copy_enqueued" and stream:
        by_stream[stream[1]].append((instant, ticket, layer))

first = copies[0][1]["ts"] + copies[0][1]["dur"]
winner = None
for stream, entries in by_stream.items():
    entries.sort()
    times = [entry[0] for entry in entries]
    for stamp in times:
        offset = stamp - first
        early_matches = 0
        for _, host in copies[1:7]:
            expected = host["ts"] + host["dur"] + offset
            pos = bisect.bisect_left(times, expected)
            near = times[max(pos - 1, 0):pos + 2]
            if near and min(abs(value - expected) for value in near) < 40:
                early_matches += 1
        if early_matches < 4:
            continue
        residuals = []
        for _, host in copies[:45]:
            expected = host["ts"] + host["dur"] + offset
            pos = bisect.bisect_left(times, expected)
            candidates = times[max(pos - 1, 0):pos + 2]
            if candidates:
                distance = min(abs(value - expected) for value in candidates)
                if distance < 40:
                    residuals.append(distance)
        score = (len(residuals), -sum(residuals))
        if winner is None or score > winner[0]:
            winner = (score, stream, offset)
score, stream, offset = winner
print("MATCH", score, stream, "offset_us", round(offset, 3))
entries = by_stream[stream]
times = [entry[0] for entry in entries]
aligned = []
for gpu, host in copies:
    expected = host["ts"] + host["dur"] + offset
    pos = bisect.bisect_left(times, expected)
    choices = entries[max(pos - 1, 0):pos + 2]
    closest = min(choices, key=lambda item: abs(item[0] - expected))
    if abs(closest[0] - expected) < 40:
        aligned.append((gpu, host, closest))
print("ALIGNED", len(aligned), "of", len(copies))
chosen = {entry[2][1] for entry in aligned}
by_event = defaultdict(dict)
for line in log.open(errors="replace"):
    if "ukv-edge" not in line:
        continue
    match = pattern.search(line)
    if not match:
        continue
    kind, ns, ticket, layer = match.groups()
    if ticket not in chosen:
        continue
    event = event_pattern.search(line)
    if event:
        by_event[event[1]][kind, ticket] = int(ns) / 1000
        if kind == "wait":
            found_stream = stream_pattern.search(line)
            if found_stream:
                by_event[event[1]]["stream", ticket] = found_stream[1]
events_for_task = {}
for event, phases in by_event.items():
    for ticket in chosen:
        if phases.get(("stream", ticket)) == stream:
            events_for_task[ticket] = (event, phases)
for retire in retires:
    start = retire["ts"]
    end = start + retire["dur"]
    print("\nRETIRE", round(start / 1000, 3), round(retire["dur"] / 1000, 3))
    for gpu, host, (stamp, ticket, layer) in aligned:
        if not start - 15000 <= gpu["ts"] < end + 1000:
            continue
        event_info = events_for_task.get(ticket)
        phases = event_info[1] if event_info else {}
        def rel(kind):
            stamp = phases.get((kind, ticket))
            return round((stamp - start - offset) / 1000, 3) if stamp else None
        print(
            ticket, layer, "submit", rel("submit"), "arm", rel("arm"),
            "wait", rel("wait"), "copy_host",
            round((host["ts"] - start) / 1000, 3), "copy_gpu",
            round((gpu["ts"] - start) / 1000, 3),
        )
