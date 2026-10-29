"""Stale reads of a partial last prompt page on the consumer (UKV_TAIL_TRACE).

Usage: analyze_tail.py <run> [<run> ...]

Reads <run>/miss_trace.jsonl (UNIFIED_KV_MISS_TRACE_STEADY with UKV_TAIL_TRACE).
Per (request, layer, rank) whose last prompt page is partial, the decode-written
entries are the compressed ids from ceil(prompt / 4) to the page end; the
producer never holds them. Counted:

* remote stale reads: steps whose miss tokens (read from the producer) include
  a decode-written entry;
* resident stale reads: later steps selecting a decode-written entry that was
  completed by the page's last miss (the consumer dropped its write while the
  page was not resident, so a page that came in holds the producer's bytes).
"""

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def report(run: Path) -> None:
    steps = collections.defaultdict(list)
    for line in (run / "miss_trace.jsonl").open():
        record = json.loads(line)
        if "requests" not in record:
            continue
        page = record["block_size"]
        for request in record["requests"]:
            key = (request["request_id"], record["layer_id"], record["device"])
            steps[key].append((record["step"], page, request))
    totals = collections.Counter()
    examples = []
    for key, rows in steps.items():
        rows.sort(key=lambda row: row[0])
        first_compressed = rows[0][2]["prompt_len"]
        page = rows[0][1]
        if not first_compressed or first_compressed % page == 0:
            totals["full_tail"] += 1
            continue
        tail = first_compressed // page
        end = (tail + 1) * page
        totals["partial_tail"] += 1
        totals["decode_steps"] += len(rows)
        totals["selected_steps"] += sum(bool(row[2]["tail_sel"]) for row in rows)
        missed = [index for index, row in enumerate(rows) if tail in row[2]["miss_page_ids"]]
        if not missed:
            continue
        totals["cold"] += 1
        remote = [
            index
            for index, row in enumerate(rows)
            if any(first_compressed <= tok < end for tok in row[2]["miss_token_ids"])
        ]
        # Completed by the last miss: written while the page was not resident.
        written = min(rows[missed[-1]][2]["seq_len"] // 4 - 1, end - 1)
        resident = [
            index
            for index in range(missed[-1] + 1, len(rows))
            if any(tok <= written for tok in rows[index][2]["tail_sel"])
        ]
        totals["remote_stale_steps"] += len(remote)
        totals["resident_stale_steps"] += len(resident)
        totals["cold_steps"] += len(rows)
        totals["cold_with_stale_read"] += bool(remote or resident)
        if (remote or resident) and len(examples) < 3:
            examples.append(
                (key[1], key[2], f"prompt~{4 * first_compressed}",
                 f"misses={len(missed)} last@{missed[-1]}",
                 f"remote_stale={len(remote)} resident_stale={len(resident)}/{len(rows)}")
            )
    print(f"=== {run.name}")
    print(
        "  (request, layer, rank) with a partial last page: "
        f"{totals['partial_tail']} (full last page: {totals['full_tail']})"
    )
    print(
        f"  decode steps traced: {totals['decode_steps']}, selecting a decode-written "
        f"last-page entry: {totals['selected_steps']}"
    )
    print(
        f"  last page missed at least once: {totals['cold']} "
        f"({totals['cold_steps']} decode steps); with a stale read: "
        f"{totals['cold_with_stale_read']}; steps reading a stale entry: remote "
        f"{totals['remote_stale_steps']}, resident {totals['resident_stale_steps']}"
    )
    for example in examples:
        print("   ", *example)


def main() -> None:
    for name in sys.argv[1:]:
        path = Path(name)
        report(path if path.is_absolute() or path.exists() else HERE / name)


if __name__ == "__main__":
    main()
