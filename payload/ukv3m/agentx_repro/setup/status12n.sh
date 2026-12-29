#!/usr/bin/env bash
# One-screen progress of the newest case in each run dir RUN_SUBDIR/<dir>
# (e.g. main_smoke A B C, main_formal r1_A r1_B r1_C); the dir's last letter
# names the group head. Orchestrator tail, per part KV capacity / ready /
# errors, hook results, AIPerf progress.
# Usage: status12n.sh RUN_SUBDIR [DIR ...]   (default dirs: A B C)
SUB=${1:?run subdir under runs12n}; shift
GROUPS_=("${@:-A B C}"); read -ra GROUPS_ <<<"${GROUPS_[*]}"
declare -A HEADS=([A]=28.12.130.71 [B]=28.12.131.123 [C]=28.12.26.15 [M]=28.12.25.175 [N]=28.12.27.241
                  [X]=28.12.27.241 [Y]=28.12.25.24
                  [U]=28.12.27.241 [V]=28.12.25.175 [G]=28.12.25.175 [W]=28.12.25.81
                  [Q]=28.12.27.241 [R]=28.12.128.59 [S]=28.12.26.15 [T]=28.12.26.15 [K]=28.12.25.88)
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022"
for g in "${GROUPS_[@]}"; do
  head=${HEADS[${g: -1}]}
  echo "===== $g ($head)"
  # shellcheck disable=SC2016
  $SSH root@"$head" bash -s -- "/dockerdata/ukv3m/agentx_repro/runs12n/$SUB/$g" <<'EOF'
R=$1
tail -n 4 "$R/orchestrator.log" 2>/dev/null
ls "$R" | grep -E '^(FAILED|PAUSE)' | sed 's/^/flag: /'
case=$(ls -td "$R"/*_p*/ 2>/dev/null | head -1); [[ -z $case ]] && exit 0
echo "case $(basename "$case") status=$(grep -o '"status": "[a-z]*"' "$case/status.json" 2>/dev/null | head -1)"
for log in "$case"/parts/*_r0.log; do
  [[ -f $log ]] || continue
  kv=$(grep -o 'GPU KV cache size: [0-9,]* tokens' "$log" | tail -1)
  up=$(grep -c 'Application startup complete' "$log")
  err=$(grep -cE 'Traceback|EngineCore encountered a fatal error|ERROR' "$log")
  eng=$(grep 'Engine 000:' "$log" | tail -1 | sed 's/.*Engine 000: //' | cut -c1-150)
  echo "  $(basename "$log" .log): ${kv:-no kv yet} up=$up err_lines=$err | $eng"
done
for h in "$case"/hook*.log; do [[ -f $h ]] && echo "  $(basename "$h"): $(grep -E 'FAILURES' "$h" | tail -1)"; done
[[ -f $case/smoke.json ]] && echo "  smoke failures: $(grep -o '"failures": \[[^]]*\]' "$case/smoke.json")"
[[ -f $case/client.log ]] && echo "  client: $(tail -c 2000 "$case/client.log" | tr '\r' '\n' | grep -v '^\s*$' | tail -2 | cut -c1-220)"
EOF
done
