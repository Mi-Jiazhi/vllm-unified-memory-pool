#!/usr/bin/env bash
# TraceLab PP2xTP4 native-vLLM baseline sweep (Mistral-Large-4 / DSV3.2 / GLM-5.1)
#
# Uses the SAME launcher that produced the AgentX figure's `vLLM (PP2×TP4)` line
# (run_2p2d_nonukv_pp2dp4_pp2tp4.py), so topology and speculative decoding are
# identical to the paper baseline by construction:
#   Prefill = PP2 x (DP4 + EP4)  on GPUs 0..3  (nnodes=8, one DP rank per GPU)
#   Decode  = PP2 x TP4          on GPUs 4..7  (nnodes=2)
#   spec    = MTP k=1 (DSV3.2 / GLM-5.1), DSpark k=3 (Mistral-Large-4)
#
# Only dataset and client max-context-length are overridden so the workload
# matches the TraceLab UnifiedKV runs.
#
# Usage:
#   $0 <mistral4|dsv32|glm51> <PAR> <FRONT_PORT> <H0> <H1> <H2> <H3> [DURATION]
set -uo pipefail
ulimit -c 0

if [ "$#" -lt 7 ] || [ "$#" -gt 8 ]; then
  echo "Usage: $0 <mistral4|dsv32|glm51> <PAR> <FRONT_PORT> <H0> <H1> <H2> <H3> [DURATION]" >&2
  exit 2
fi

MODEL="$1"
PAR="$2"
FRONT_PORT="$3"
H0="$4"; H1="$5"; H2="$6"; H3="$7"
DURATION="${8:-1800}"
HOSTS=("$H0" "$H1" "$H2" "$H3")

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
RUN_ROOT=/dockerdata/ukv3m/agentx_repro/runs12n/native_pp2tp4_tracelab_20261207
SSH_CMD=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

case "$MODEL" in
  mistral4)
    DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/tracelab-750k-v2-isl512k
    MAX_CTX=750000
    ;;
  dsv32)
    DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/tracelab-codex-160k-v2-isl135k
    MAX_CTX=160000
    ;;
  glm51)
    DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/tracelab-codex-196k-v2-isl149k
    MAX_CTX=196000
    ;;
  *)
    echo "Unknown model: $MODEL" >&2
    exit 2
    ;;
esac

TAG="p${PAR}_nonukv_pp2dp4_pp2tp4"
OUT="$RUN_ROOT/${MODEL}/$TAG"

mkdir -p "$RUN_ROOT/$MODEL"
if [[ -f "$OUT/summary_steady900.json" ]]; then
  echo "[$(date -Is)] SKIP ${MODEL} P${PAR}: already has summary_steady900.json"
  exit 0
fi

echo "[$(date -Is)] === Dropping caches on ${HOSTS[*]} ==="
for h in "${HOSTS[@]}"; do
  timeout 20 "${SSH_CMD[@]}" root@"$h" 'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
done
wait
sleep 3

echo "[$(date -Is)] === [TL ${MODEL} vLLM PP2xTP4 baseline] START P${PAR} ($TAG) on ${HOSTS[*]} (port=$FRONT_PORT) ==="
"$PY" -u "$S3/run_2p2d_nonukv_pp2dp4_pp2tp4.py" \
  --model "$MODEL" \
  --tag "$TAG" \
  --run-root "$RUN_ROOT/$MODEL" \
  --pairs "p1:${H0}:${H1}" "p2:${H2}:${H3}" \
  --parallel "$PAR" --duration "$DURATION" --grace 600 \
  --dataset-dir "$DATASET_DIR" \
  --max-context-length "$MAX_CTX" \
  --front-port "$FRONT_PORT" \
  --pool-gb 600 \
  || echo "WARN: ${MODEL} PP2xTP4 P${PAR} exited with $?"

echo "[$(date -Is)] === ANALYZING $OUT ==="
"$PY" "$SC/analyze_12n.py" --output "$OUT/summary_full.json" "$OUT" || true
"$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$OUT/summary_steady900.json" "$OUT" || true
echo "[$(date -Is)] === DONE ($TAG) ==="
