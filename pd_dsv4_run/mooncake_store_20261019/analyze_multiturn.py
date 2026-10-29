"""Summarize one multiturn_driver.py run.

usage: analyze_multiturn.py <run_dir>

- per conversation: turn-2 producer hits against turn 1's prompt boundary
  and its answer boundary, and the full-prefill repeat's hits;
- restore commits with their export outcome (generated / repair, filled or
  not) and skipped exports, from the producer log;
- with UKV_MC_SHA: every key got from the store must equal the latest
  earlier put of that key (the store is emptied between conversations);
- output agreement (top-5 TV) of turn 2 served from the store vs recomputed.
"""

import bisect
import glob
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

run = Path(sys.argv[1])
rows = [json.loads(line) for line in (run / "outputs.jsonl").open()]
by_key = {(r["sample_id"], r["mode"], r["phase"]): r for r in rows}

print(
    f"{'length':>6} {'mode':>8} {'p1':>6} {'gen1':>4} {'fin1':>6} "
    f"{'p2':>6} {'local2':>6} {'store2':>6} {'prompt_b':>8} {'answer_b':>8} "
    f"{'recompute':>9}"
)
for r in rows:
    if r["phase"] != "turn1":
        continue
    turn2 = by_key[(r["sample_id"], r["mode"], "turn2")]
    again = by_key.get((r["sample_id"], r["mode"], "recompute"))
    print(
        f"{r['length']:>6} {r['mode']:>8} {r['prompt_tokens']:>6} "
        f"{r['completion_tokens']:>4} {r['finish_reason']:>6} "
        f"{turn2['prompt_tokens']:>6} {turn2['local_hit_tokens']:>6} "
        f"{turn2['external_hit_tokens']:>6} {r['prompt_boundary']:>8} "
        f"{r['answer_boundary']:>8} "
        + (
            f"{again['local_hit_tokens']}/{again['external_hit_tokens']}"
            if again
            else "-"
        ).rjust(9)
    )

prefill = (run / "prefill.log").read_text(errors="replace")
reasons = re.findall(
    r"kind=restore request=\S+ status=committed .*reason=(.*)$", prefill, re.M
)
print(
    "restores committed:",
    len(reasons),
    "export outcomes:",
    dict(
        Counter(
            m.group(1) + ":" + m.group(2)
            for m in (re.search(r"export=(\w+):\d+:(\w+)", r) for r in reasons)
            if m
        )
    ),
)
print(
    "exports skipped in restore:",
    dict(
        Counter(
            re.sub(r"=\d+", "", m)
            for m in re.findall(
                r"UKV export id=\S+ request=\S+ skipped: (\S+)", prefill
            )
        )
    ),
)
print(
    "mooncake exports skipped:",
    dict(Counter(re.findall(r"Mooncake export skipped: .* reason=(\S+)", prefill))),
)

records = [
    line.split("\t")
    for path in glob.glob(str(run / "sha" / "*.tsv"))
    for line in Path(path).read_text().splitlines()
]
puts: dict[str, list[tuple[float, str]]] = defaultdict(list)
for op, key, sha, _, stamp in records:
    if op == "put":
        puts[key].append((float(stamp), sha))
for history in puts.values():
    history.sort()
gets = Counter()
for op, key, sha, _, stamp in records:
    if op != "get":
        continue
    history = puts.get(key, [])
    i = bisect.bisect_right(history, (float(stamp), "~")) - 1
    gets["no_put" if i < 0 else "same" if history[i][1] == sha else "differ"] += 1
if records:
    print(f"store round trip: {len(puts)} keys put, gets {dict(gets)}")


def tv_until_divergence(a: dict, b: dict) -> tuple[int, list[float]]:
    first = next(
        (i for i, (x, y) in enumerate(zip(a["token_ids"], b["token_ids"])) if x != y),
        -1
        if len(a["token_ids"]) == len(b["token_ids"])
        else min(len(a["token_ids"]), len(b["token_ids"])),
    )
    end = len(a["token_ids"]) if first < 0 else first + 1
    distances = []
    for top_a, top_b in zip(a["top5"][:end], b["top5"][:end]):
        pa = {t: math.exp(lp) for t, lp in top_a}
        pb = {t: math.exp(lp) for t, lp in top_b}
        distances.append(0.5 * sum(abs(pa.get(t, 0) - pb.get(t, 0)) for t in pa | pb))
    return first, distances


for r in rows:
    if r["phase"] != "turn1":
        continue
    a = by_key[(r["sample_id"], r["mode"], "turn2")]
    b = by_key.get((r["sample_id"], r["mode"], "recompute"))
    if b is None:
        continue
    first, tv = tv_until_divergence(a, b)
    print(
        f"TV {r['length']} {r['mode']} turn2 store({a['external_hit_tokens']}) "
        f"vs recompute: first diff {first}, token-0 {tv[0]:.3f}, "
        f"mean {sum(tv) / len(tv):.3f}"
    )
