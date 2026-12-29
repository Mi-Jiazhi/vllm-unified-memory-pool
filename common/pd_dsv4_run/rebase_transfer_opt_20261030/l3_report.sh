#!/usr/bin/env bash
# Judge lines for one L3 / two-node case directory: summarize_case.py plus the
# staging addressing resolution, arena registration, hot planner and fault
# lines this rebase added or changed. Usage: l3_report.sh <run_dir>...
ROOT=/dockerdata/vllm-unified-memory-pool
for run in "$@"; do
  "$ROOT/.venv/bin/python" "$ROOT/pd_dsv4_run/unified_kv_pp_2node/summarize_case.py" "$run"
  d="$run/decode.log"
  echo "  auto resolution: $(grep -ho 'staging addressing auto -> [a-z]*, eviction policy [a-z]*' "$d" | sort | uniq -c | tr '\n' ';')"
  echo "  auto fallback warnings: $(grep -c 'staging stays page-addressed' "$d")"
  grep -ho 'Registered [0-9]* Unified KV C4A staging providers over one [a-z]*-addressed arena: .*' "$d" \
    | sort | uniq -c | sed 's/^/  /'
  echo "  hot planner: $(grep -c 'Unified KV hot page replacement' "$d") lines"
  echo "  READY: $(grep -c 'peer fetch READY' "$d"), staging_addressing token in caps: $(grep -c "'staging_addressing': 'token'" "$d")"
  echo "  peer fetch faults / ineligible: $(grep -Eci 'fault_code=[1-9]|peer fetch ineligible|UKV_FAULT|fault 100[0-9]' "$d")"
  echo "  token buffer lines: $(grep -ci 'token buffer' "$d")"
done
