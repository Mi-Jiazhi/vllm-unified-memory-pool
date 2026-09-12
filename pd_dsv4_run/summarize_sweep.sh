#!/usr/bin/env bash
# Tabulate one sweep directory produced by sweep_ttft_tpot_capacity.sh.
#
# TPOT is reported as the MEDIAN of the per-request tpot_s values (never a
# tail-N average and never the mean: a single warm-up request routinely lands
# at ~180ms and drags the mean by several ms).
set -euo pipefail

OUT="${1:?usage: summarize_sweep.sh <sweep dir>}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$REPO_ROOT/.vllm/bin/python" - "$OUT" <<'PY'
import json
import re
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1])
dec = json.JSONDecoder()


def summaries(path: Path):
    text = path.read_text(errors="ignore")
    for m in re.finditer(r'^\{\n  "label"', text, re.M):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        yield obj


header = (
    f"{'mode':9s} {'ptok':>5s} {'mtok':>5s} {'bs':>4s} | {'done':>4s} {'fail':>4s} "
    f"{'TTFT p50':>9s} {'TTFT max':>9s} | {'TPOT med':>9s} {'TPOT p90':>9s} | "
    f"{'tok/s':>7s} {'run pk':>6s} {'run avg':>7s} {'wait pk':>7s} "
    f"{'KV pk':>6s} {'preempt':>7s}"
)
for mode_dir in sorted(p for p in out.iterdir() if p.is_dir()):
    log = mode_dir / "bench.log"
    if not log.exists():
        continue
    rows = list(summaries(log))
    if not rows:
        print(f"{mode_dir.name}: no summaries in {log}")
        continue
    kv = re.search(
        r"GPU KV cache size: ([\d,]+) tokens",
        (mode_dir / "decode.log").read_text(errors="ignore")
        if (mode_dir / "decode.log").exists()
        else "",
    )
    print()
    print(f"### {mode_dir.name}"
          + (f"   decode KV pool = {kv.group(1)} tokens" if kv else ""))
    print(header)
    for s in rows:
        tpots = [
            r["tpot_s"] for r in s["per_request"] if r.get("tpot_s") is not None
        ]
        med = statistics.median(tpots) * 1000 if tpots else float("nan")
        p90 = (s["tpot_s"] or {}).get("p90")
        ttft = s["ttft_s"] or {}
        conc = s["decode_concurrency"]
        served = s.get("prompt_tokens_served") or {}
        ptok = served.get("max", s.get("prompt_tokens_arg", 0))
        print(
            f"{mode_dir.name:9s} {ptok:5d} {s['max_tokens']:5d} "
            f"{s['num_requests']:4d} | {s['completed_requests']:4d} "
            f"{s['failed_requests']:4d} "
            f"{ttft.get('p50', float('nan')):9.2f} "
            f"{ttft.get('max', float('nan')):9.2f} | "
            f"{med:9.1f} {p90 * 1000 if p90 else float('nan'):9.1f} | "
            f"{s.get('output_tok_s') or float('nan'):7.1f} "
            f"{conc['peak_running']:6d} "
            f"{conc['mean_running'] if conc['mean_running'] is not None else float('nan'):7.2f} "
            f"{conc['peak_waiting']:7d} "
            f"{conc.get('peak_kv_usage', -1) * 100:5.1f}% "
            f"{conc.get('preemptions', -1):7d}"
        )
print()
print("TTFT in seconds, TPOT in ms (median of per-request tpot_s), "
      "KV pk = peak decode kv_cache_usage_perc.")
PY
