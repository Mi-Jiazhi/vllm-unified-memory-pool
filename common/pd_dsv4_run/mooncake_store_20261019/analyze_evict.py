"""Who removed the replay keys of round-one prompts (UKV_EVICT_TRACE runs).

Usage: analyze_evict.py <run> [<run> ...]

Per run: hits per scenario round, every multiturn round-two lookup with the
round-one request it shares page 0 with and which of that request's replay
keys were absent, and every removal of a round-one replay key grouped by
cause, actor and key class, split at the round-one request's free.
"""

import ast
import collections
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAMP = re.compile(r" (\d\d-\d\d \d\d:\d\d:\d\d) ")
FIELD = re.compile(r"(\w+)=(\[[^\]]*\]|\{[^}]*\}|\S+)")


def key_class(group_id: int) -> str:
    if group_id == 0:
        return "g0"
    if group_id <= 21:
        return "c4a"
    return "swa" if group_id <= 31 else "state"


def stamp(line: str) -> float:
    match = STAMP.search(line)
    if not match:
        return 0.0
    year = time.localtime().tm_year
    return time.mktime(time.strptime(f"{year}-{match.group(1)}", "%Y-%m-%d %H:%M:%S"))


def fields(line: str, tag: str) -> dict:
    return dict(FIELD.findall(line[line.index(tag) + len(tag) :]))


def load(run: Path):
    labels, summaries = {}, {}
    for line in (run / "outputs.jsonl").read_text().splitlines():
        row = json.loads(line)
        name = {"distinct": "d", "multiturn": "mt", "abort": "ab"}.get(
            row["scenario"], row["scenario"]
        )
        phase = f"{name}{row['round']}"
        if row.get("summary"):
            summaries[phase] = row["producer_hit_tokens"]
        elif row.get("id"):
            labels[row["id"]] = f"{phase}#{row['index']}"
    events = collections.defaultdict(list)
    for line in (run / "prefill.log").read_text(errors="replace").splitlines():
        for tag in ("UKVWATCH", "UKVFREE", "UKVEVICT", "UKVLOOKUP"):
            if f"{tag} " in line:
                row = fields(line, tag)
                row["stamp"] = stamp(line)
                events[tag].append(row)
                break
        else:
            if "kind=restore" in line and "status=committed" in line:
                row = fields(line, "UKV archive")
                events["RESTORE"].append(row)
    return labels, summaries, events


def label_of(labels, request_id: str) -> str:
    if request_id in labels:
        return labels[request_id]
    if request_id.startswith("ukv-export:"):
        return "syn"
    if request_id in ("-", ""):
        return "-"
    return "warmup" if request_id.startswith("cmpl-") else "?"


def phase_of(label: str) -> str:
    return label.split("#", 1)[0]


def report(run: Path) -> None:
    labels, summaries, events = load(run)
    print(f"=== {run.name}")
    print("hits per round:", summaries)
    watch = {row["req"]: row for row in events["UKVWATCH"]}
    freed = {row["req"]: row for row in events["UKVFREE"]}

    lookups = [row for row in events["UKVLOOKUP"] if phase_of(label_of(labels, row["req"])) == "mt2"]
    best = {}
    for row in lookups:
        best[row["req"]] = row
    print(f"multiturn round two: {sum(int(r['hit']) > 0 for r in best.values())}/8 hit")
    for row in lookups:
        victim = row.get("victim", "-")
        print(
            f"  {label_of(labels, row['req']):7s} hit={row['hit']:>6s} "
            f"victim={label_of(labels, victim):7s} dead={row.get('dead', '?'):>6s} "
            f"busy={row.get('busy', '?')} first_dead={row.get('first_dead', '')}"
        )

    victims = {req for req in watch if phase_of(label_of(labels, req)) == "mt1"}
    mt2_start = min((row["stamp"] for row in lookups), default=float("inf"))
    by_cause = collections.Counter()
    first_breaks = []
    for req in sorted(victims, key=lambda r: label_of(labels, r)):
        free_t = float(freed[req]["t"]) if req in freed else float("inf")
        evicts = [row for row in events["UKVEVICT"] if row["victim"] == req]
        for row in evicts:
            t = float(row["t"])
            when = "alive" if t < free_t else ("freed<mt2" if t < mt2_start else "mt2+")
            actor = label_of(labels, row["actor"])
            cause = row["by"].split("@", 1)[0]
            by_cause[(when, cause, phase_of(actor), key_class(int(row["g"])))] += 1
        after = [row for row in evicts if float(row["t"]) >= free_t]
        first = min(after, key=lambda r: float(r["t"]), default=None)
        free_row = freed.get(req, {})
        first_breaks.append(
            (
                label_of(labels, req),
                watch[req].get("present"),
                watch[req].get("keys"),
                free_row.get("watched_alive", "?"),
                free_row.get("free", "?"),
                free_row.get("held", "?"),
                None
                if first is None
                else (
                    round(float(first["t"]) - free_t, 2),
                    key_class(int(first["g"])),
                    first["g"],
                    first["page"],
                    first["by"].split("@", 1)[0],
                    label_of(labels, first["actor"]),
                    first["free"],
                ),
            )
        )
    print("round-one requests: watch present/keys, alive at free, free blocks, held "
          "[g0,c4a,swa,state], first removal after free (dt, class, g, page, cause, "
          "actor, free blocks):")
    for row in first_breaks:
        print("  ", row)
    print("removals of round-one replay keys (when, cause, actor phase, key class):")
    for key, count in sorted(by_cause.items(), key=lambda kv: (kv[0][0], -kv[1])):
        print(f"   {count:5d}  {key}")

    timeline = []
    for row in events["UKVFREE"]:
        label = label_of(labels, row["req"])
        if phase_of(label) in ("mt1", "mt2", "syn", "d2"):
            timeline.append((float(row["t"]), label, row["free"], row.get("cached")))
    timeline.sort()
    print("frees around multiturn (t, label, free blocks before->after, cached):")
    base = timeline[0][0] if timeline else 0.0
    for t, label, free, cached in timeline:
        if label.startswith(("mt", "syn")):
            print(f"   {t - base:7.2f} {label:8s} {free:>13s} cached={cached}")
    counts = events["UKVFREE"][-1]["counts"] if events["UKVFREE"] else "{}"
    print("all removals by cause (cumulative at last free):", counts)
    print()


def main() -> None:
    for name in sys.argv[1:]:
        path = Path(name)
        report(path if path.is_absolute() or path.exists() else HERE / name)


if __name__ == "__main__":
    main()
