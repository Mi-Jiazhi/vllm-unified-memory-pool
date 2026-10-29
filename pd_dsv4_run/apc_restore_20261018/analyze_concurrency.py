"""Summarize a concurrency run: hits per round, restore outcomes, page bytes.

usage: analyze_concurrency.py <run_dir>

Byte check (needs UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1): the
pages of round 2 of a prompt installed on the producer, from page 0 on, on
the same physical blocks as round 1 were served from the prefix cache, so
their bytes must equal round 1's. A difference there is a wrong hit. Pages
recomputed after the hit get fresh blocks and are skipped.
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

run = Path(sys.argv[1])
rows = [json.loads(line) for line in (run / "outputs.jsonl").open()]
prefill = (run / "prefill.log").read_text(errors="replace")
decode = (run / "decode.log").read_text(errors="replace")

print("== rounds ==")
for row in rows:
    if row.get("summary"):
        ratio = row["producer_hit_tokens"] / max(row["prompt_tokens"], 1)
        print(
            f"  {row['scenario']:>9} bs={row['bs']:<3} round={row['round']} "
            f"hit={row['producer_hit_tokens']:>7} prompt={row['prompt_tokens']:>7} "
            f"({ratio:5.1%}) errors={row['errors']} t={row['seconds']}s"
        )

status = Counter(re.findall(r"kind=restore request=\S+ status=(\w+)", prefill))
print("\n== producer restore transactions ==", dict(status))
reasons = Counter()
for log in (prefill, decode):
    for reason in re.findall(
        r"kind=restore .*status=(?:cancelling|rejected) .*reason=(.*)", log
    ):
        reasons[re.sub(r"\d+", "N", reason)[:120]] += 1
print("restore cancel/reject reasons:", dict(reasons))
rejects = Counter(
    re.sub(r"\d+", "N", reason)[:120]
    for reason in re.findall(
        r"kind=- request=\S+ status=rejected .*reason=(.*)", decode
    )
)
print("consumer request_finished rejections:", dict(rejects))
race = sum(
    n for reason, n in reasons.items() if "disagrees with producer rows" in reason
)
print("rows disagreed with the plan (warm-release race signature):", race)
stages = re.findall(r"kind=restore .*status=committed .*worker_s=([0-9.]+)", prefill)
if stages:
    times = sorted(float(value) for value in stages)
    print(
        f"restore worker_s: n={len(times)} p50={times[len(times) // 2]:.3f} "
        f"max={times[-1]:.3f}"
    )

# prefill id per consumer request, and the producer's install-time hashes.
prefill_of = dict(
    re.findall(r"ukvhash: req=(\S+) prefill_req=(\d+) group=", decode)
)
installed: dict[str, dict[tuple[int, int, int], tuple[int, str]]] = defaultdict(dict)
pattern = re.compile(
    r"Worker_TP(\d).*ukvhash: req=(\d+) group=(\d+) idx=(\d+) src=(\d+) sha=(\w+)"
)
for line in prefill.splitlines():
    match = pattern.search(line)
    if match:
        rank, req, group, idx, src, sha = match.groups()
        installed[req][(int(rank), int(group), int(idx))] = (int(src), sha)

consumer_vs_producer = Counter()
dpattern = re.compile(
    r"Worker_TP(\d).*ukvhash: req=\S+ prefill_req=(\d+) group=(\d+) layer=\S+ "
    r"idx=(\d+) src=(\d+) sha=(\w+)"
)
for line in decode.splitlines():
    match = dpattern.search(line)
    if not match:
        continue
    rank, req, group, idx, src, sha = match.groups()
    expected = installed.get(req, {}).get((int(rank), int(group), int(idx)))
    if expected is None or expected[0] != int(src):
        consumer_vs_producer["unpaired"] += 1
    else:
        consumer_vs_producer["equal" if expected[1] == sha else "differ"] += 1
print("\n== consumer pages vs producer install hashes ==", dict(consumer_vs_producer))

by_key = defaultdict(dict)
for row in rows:
    if not row.get("summary") and row.get("id"):
        by_key[row["scenario"], row["bs"], row["index"]][row["round"]] = row["id"]


def prefill_id(response_id: str) -> str | None:
    for candidate in (response_id, response_id.removeprefix("chatcmpl-")):
        for consumer_id, prefill_req in prefill_of.items():
            if candidate in consumer_id:
                return prefill_req
    return None


print("\n== cached pages: round 2 vs round 1 on the same block ==")
totals = Counter()
for (scenario, bs, index), ids in sorted(by_key.items()):
    if 1 not in ids or 2 not in ids:
        continue
    first, second = prefill_id(ids[1]), prefill_id(ids[2])
    if first is None or second is None:
        totals["unmapped"] += 1
        continue
    pages_1, pages_2 = installed.get(first, {}), installed.get(second, {})
    # A hit is a prefix: pages from 0 on the same blocks as round 1. A block
    # matching only further on was freed, reallocated and recomputed.
    for rank, group in {(rank, group) for rank, group, _ in pages_2}:
        page = 0
        while True:
            new = pages_2.get((rank, group, page))
            old = pages_1.get((rank, group, page))
            # Null blocks (clipped window pages) match trivially.
            if new is None or old is None or new[0] != old[0] or new[0] <= 0:
                break
            totals[f"{scenario}:cached"] += 1
            if new[1] != old[1]:
                totals[f"{scenario}:DIFFER"] += 1
                if totals[f"{scenario}:DIFFER"] <= 5:
                    print(f"  DIFFER {scenario} bs={bs} idx={index} {rank=} {group=}")
            page += 1
print(" ", dict(totals))
print(
    "\nTracebacks:",
    prefill.count("Traceback"),
    decode.count("Traceback"),
    "| request errors:",
    sum("error" in row for row in rows if not row.get("summary")),
)
