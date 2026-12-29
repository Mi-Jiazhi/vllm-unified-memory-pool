#!/usr/bin/env bash
# Once a minute, one block per tick for run dir RUN_SUBDIR/DIR on its group head
# (PLAN_agentx_64card_burst_p256_p384.md §6): orchestrator tail, newest case
# status, AIPerf phase line, proxy prefill failures / fd exhaustion, and per
# instance running / waiting (capacity, deferred) / KV % / preemptions from the
# sampler's last record. Appends to /root/.ukv12/monitor_<DIR>.log; stops once
# the orchestrator has logged SEGMENTS "all done" lines.
# Usage: monitor_burst.sh RUN_SUBDIR DIR [SEGMENTS]   (default 4)
set -u
SUB=${1:?run subdir}; DIR=${2:?run dir}; SEGMENTS=${3:-4}
declare -A HEADS=([Q]=28.12.27.241 [R]=28.12.128.59 [S]=28.12.26.15 [T]=28.12.26.15 [K]=28.12.25.88)
head=${HEADS[${DIR: -1}]}
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022"
LOG=/root/.ukv12/monitor_$DIR.log
while :; do
  # shellcheck disable=SC2016
  out=$($SSH root@"$head" bash -s -- "/dockerdata/ukv3m/agentx_repro/runs12n/$SUB/$DIR" <<'EOF'
R=$1
echo "$(date '+%F %T') done=$(grep -c 'all done' "$R/orchestrator.log" 2>/dev/null) | $(tail -n 1 "$R/orchestrator.log" 2>/dev/null | cut -c1-110)"
case=$(ls -td "$R"/*_p*/ 2>/dev/null | head -1); [[ -z $case ]] && exit 0
st=$(grep -o '"status": "[a-z]*"' "$case/status.json" 2>/dev/null | head -1 | cut -d'"' -f4)
cl=$(tail -c 4000 "$case/client.log" 2>/dev/null | tr '\r' '\n' | sed 's/\x1b\[[0-9;]*m//g' \
     | grep -E 'Warmup|Profiling|Grace|abort|Error' | tail -1 | cut -c1-90)
px=$(grep -c 'Prefill request.*failed' "$case/proxy.log" 2>/dev/null)
fd=$(grep -c 'Too many open files' "$case/proxy.log" 2>/dev/null)
echo "  $(basename "$case") status=$st prefill_failed=${px:-0} too_many_files=${fd:-0} | $cl"
[[ -s $case/metrics.jsonl ]] || exit 0
tail -n 1 "$case/metrics.jsonl" | /dockerdata/.vllm_main/bin/python -c '
import json, sys, time
r = json.loads(sys.stdin.read())
RUN, WAIT = "vllm:num_requests_running{", "vllm:num_requests_waiting{"
WR, KV, PRE = "vllm:num_requests_waiting_by_reason{", "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total"
def g(d, prefix, label=""):
    return sum(v for k, v in d.items() if k.startswith(prefix) and label in k and "_created" not in k)
cells = []
for name, d in sorted(r["inst"].items()):
    if not d:
        cells.append(name + ":-")
        continue
    cell = "%s:R%.0f W%.0f c%.0f d%.0f kv%.0f pre%.0f" % (
        name, g(d, RUN), g(d, WAIT), g(d, WR, "capacity"), g(d, WR, "deferred"),
        100 * g(d, KV), g(d, PRE))
    hits, misses = g(d, "vllm:hisparse_cache_hits_total"), g(d, "vllm:hisparse_cache_misses_total")
    if hits + misses:
        cell += " hs%.1f h2d%.0fG" % (100 * hits / (hits + misses), g(d, "vllm:hisparse_host_to_device_bytes_total") / 1e9)
    cells.append(cell)
print("  age %.0fs " % (time.time() - r["wall"]) + " | ".join(cells))
'
EOF
)
  echo "$out" >> "$LOG"
  n=$(sed -n '1s/.* done=\([0-9]*\) .*/\1/p' <<<"$out")
  [[ ${n:-0} -ge $SEGMENTS ]] && break
  sleep 60
done
