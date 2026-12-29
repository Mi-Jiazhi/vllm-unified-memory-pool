"""Summarize one restore run: producer hits, restore outcomes, page bytes.

usage: analyze.py <run_dir>
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

run = Path(sys.argv[1])
rows = [json.loads(line) for line in (run / "outputs.jsonl").open()]
print(f"{'length':>6} {'try':>3} {'prompt':>6} {'P hit':>6} {'P query':>7}  text")
for row in rows:
    print(
        f"{row['length']:>6} {row['attempt']:>3} {row['prompt_tokens']:>6} "
        f"{row['producer_hit_tokens']:>6} {row['producer_query_tokens']:>7}  "
        f"{row['text'][:50]!r}"
    )

prefill = (run / "prefill.log").read_text(errors="replace")
decode = (run / "decode.log").read_text(errors="replace")
status = Counter(
    re.findall(r"UKV archive id=\S+ kind=restore request=\S+ status=(\w+)", prefill)
)
print("producer restore transactions:", dict(status))
print(
    "restored keys per commit:",
    re.findall(r"kind=restore .*status=committed .*reason=restored_keys=(\d+)", prefill),
)
reasons = Counter(
    re.findall(r"kind=restore .*status=(?:cancelling|rejected) .*reason=(.*)", prefill)
    + re.findall(r"kind=restore .*status=(?:cancelling|rejected) .*reason=(.*)", decode)
)
print("restore rejections:", dict(reasons))
consumer_rejects = Counter(
    re.findall(r"kind=- request=\S+ status=rejected .*reason=(.*)", decode)
)
print("consumer request_finished rejections:", dict(consumer_rejects))

hashes = defaultdict(dict)
pattern = re.compile(
    r"Worker_TP(\d).*ukvhash: req=(\d+) group=(\d+) idx=(\d+) src=\d+ sha=(\w+)"
)
for line in prefill.splitlines():
    match = pattern.search(line)
    if match:
        rank, req, group, idx, sha = match.groups()
        hashes[int(req)][(int(rank), int(group), int(idx))] = sha
if hashes:
    # Requests in install order; the driver sends each prompt twice in a row.
    big = [req for req in sorted(hashes) if len(hashes[req]) > 1000]
    for first, second, row in zip(big[0::2], big[1::2], rows[1::2], strict=False):
        hit_pages_c4a = row["producer_hit_tokens"] // 64
        common = [
            key
            for key in hashes[first].keys() & hashes[second].keys()
            if 1 <= key[1] <= 21 and key[2] < hit_pages_c4a
        ]
        differ = Counter(
            key[1] for key in common if hashes[first][key] != hashes[second][key]
        )
        print(
            f"length {row['length']}: C4A pages inside the hit compared="
            f"{len(common)} differing={sum(differ.values())} by group={dict(differ)}"
        )
