#!/usr/bin/env bash
# Probe the guide's baseline for NaN outputs: start P (GPUs 0-3) and D (GPUs 4-7)
# as standalone servers with per-side overrides, send a greedy completion with
# logprobs to each, report, and stop both.
# Usage: baseline_probe.sh NAME "P_ENV" "P_EXTRA_ARGS" "D_ENV" "D_EXTRA_ARGS"
set -u
NAME=$1 P_ENV=$2 P_ARGS=$3 D_ENV=$4 D_ARGS=$5
. /dockerdata/agentx_repro/env.sh
OUT=/dockerdata/agentx_repro/runs/probe/$NAME
mkdir -p "$OUT"
S=/dockerdata/agentx_repro/scripts
# Append the extra serve arguments right after the --kv-transfer-config line
# of each role in a private copy of the guide's launcher.
make_launcher() {
  local role=$1 extra=$2 file=$OUT/start_$1.sh
  awk -v role="$role" -v extra="$extra" '
    /ROLE" == prefill/ { cur = "prefill" } /ROLE" == decode/ { cur = "decode" }
    { print }
    cur == role && /"\$\{COMMON\[@\]\}" --port/ && extra != "" { print "      " extra " \\" }
  ' "$S/start_pd_4p4d.sh" > "$file"
  echo "$file"
}
PL=$(make_launcher prefill "$P_ARGS")
DL=$(make_launcher decode "$D_ARGS")
env $P_ENV VLLM_PYTHON=$BASE_PY setsid bash "$PL" prefill > "$OUT/prefill.log" 2>&1 &
P=$!
env $D_ENV VLLM_PYTHON=$BASE_PY setsid bash "$DL" decode > "$OUT/decode.log" 2>&1 &
D=$!
probe() {
  local port=$1 log=$2
  for _ in $(seq 1 120); do
    curl --noproxy '*' -sf "127.0.0.1:$port/health" >/dev/null && break
    grep -qE " ERROR |Traceback" "$log" && { echo "$port startup failed: $(grep -m1 -E 'Error:' "$log" | cut -c1-200)"; return; }
    sleep 5
  done
  echo "$port $(curl --noproxy '*' -s "127.0.0.1:$port/v1/completions" -H 'Content-Type: application/json' \
    -d '{"model":"dsv4-flash","prompt":"The capital of France is","max_tokens":12,"temperature":0,"logprobs":1}' | head -c 400)"
}
probe 8100 "$OUT/prefill.log" > "$OUT/p_result.txt" &
PP=$!
probe 8200 "$OUT/decode.log" > "$OUT/d_result.txt" &
DP=$!
wait "$PP" "$DP"
cat "$OUT/p_result.txt" "$OUT/d_result.txt"
# Only this probe's process groups: the paused sweep must not be touched.
kill -TERM "$P" "$D" 2>/dev/null
sleep 30
kill -KILL -- -"$P" -"$D" 2>/dev/null
sleep 5
echo "probe $NAME done"
