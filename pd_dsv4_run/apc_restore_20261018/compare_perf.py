"""Tabulate restore on/off perf launches (perf_driver.py summaries).

usage: compare_perf.py <run_dir> [<run_dir> ...]
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

FIELDS = (
    "req_per_s",
    "out_tok_per_s",
    "ttft_mean",
    "ttft_p50",
    "ttft_p90",
    "tpot_mean",
    "tpot_p50",
    "tpot_p90",
)

for arg in sys.argv[1:]:
    run = Path(arg)
    rows = [json.loads(line) for line in (run / "outputs.jsonl").open()]
    prefill = (run / "prefill.log").read_text(errors="replace")
    status = Counter(
        re.findall(r"kind=restore request=\S+ status=(committed|rejected)", prefill)
    )
    print(f"== {run.name}  restores {dict(status)}")
    print(f"  {'workload':<9}" + "".join(f"{f:>13}" for f in FIELDS) + "   hit%  err")
    for row in rows:
        if not row.get("summary"):
            continue
        hit = row["producer_hit_tokens"] / max(row["producer_query_tokens"], 1)
        print(
            f"  {row['workload']:<9}"
            + "".join(f"{row[f]:>13}" for f in FIELDS)
            + f" {hit:6.1%} {row['errors']:>4}"
        )
