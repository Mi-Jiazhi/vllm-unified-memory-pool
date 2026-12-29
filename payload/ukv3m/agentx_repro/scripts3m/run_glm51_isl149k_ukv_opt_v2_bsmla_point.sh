#!/usr/bin/env bash
# Unified Opt v2 (WS-1A Batch-Split MLA) runner for GLM-5.1-FP8 ISL~149K (196K) UKV TP4 (P32/P40/P48/P56/P64)
# Usage: run_glm51_isl149k_ukv_opt_v2_bsmla_point.sh <PAR> <FRONT_PORT> <P1_A> <P1_B> <P2_A> <P2_B>
set -uo pipefail

if [ "$#" -ne 6 ]; then
  echo "Usage: $0 <PAR> <FRONT_PORT> <P1_A> <P1_B> <P2_A> <P2_B>" >&2
  exit 2
fi

PAR="$1"
FRONT_PORT="$2"
P1_A="$3"
P1_B="$4"
P2_A="$5"
P2_B="$6"

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/cc-traces-weka-062126-196k-clip-isl149k
HOSTS=("$P1_A" "$P1_B" "$P2_A" "$P2_B")
SSH_CMD=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

TAG="p${PAR}_r12_popt_c2k_minl512_sticky_opt_v2_bsmla"
mkdir -p "$BASE/ukv_tp4"

for h in "${HOSTS[@]}"; do
  timeout 20 "${SSH_CMD[@]}" root@"$h" \
    'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
done
wait
sleep 5

rm -rf "$BASE/ukv_tp4/$TAG"
echo "[$(date -Is)] === Opt v2 (WS-1A) Sweep: GLM-5.1 P${PAR} (ISL~149K) UKV TP4 ($TAG) on ${HOSTS[*]} (front_port=$FRONT_PORT) ==="

export UKV_PROXY_STICKY_P_KV_CAP=0.92
export UKV_PROXY_STICKY_IGNORE_P_WAIT=1

"$PY" -u "$S3/run_4p4d_glm51_dp4.py" \
  --run-root "$BASE/ukv_tp4" \
  --tag "$TAG" \
  --dataset-dir "$DATASET_DIR" \
  --front-port "$FRONT_PORT" \
  --pairs "g1:${P1_A}:${P1_B}" "g2:${P2_A}:${P2_B}" \
  --parallel "$PAR" --duration 1800 --grace 600 \
  --max-context-length 196000 \
  --enable-mtp --mtp-k 1 \
  --sticky-prefill --c4a-permute-keys swap \
  --nvls --nvls-leader-only --persistent-ctas 4 \
  --ratio 0.12 --p-util 0.94 --d-util 0.93 --d-watermark 0.02 \
  --p-chunk 2048 --pp-async-metadata 1 \
  --producer-sjf 1 --producer-sjf-aging-tok-s 512.0 \
  --pp-partition 40,38 \
  --pool-all-hosts --pool-gb 600 \
  --max-new-reqs-per-decode-step 4 \
  --numa-pin --live-soft-caps-only --session-balance-weight 2.0 \
  --extra-p-env "UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S=0.0 UNIFIED_KV_PRODUCER_SJF_STARVE_AFTER_S=0.0 UNIFIED_KV_PRODUCER_SJF_MAX_KV_USAGE=0.0 UNIFIED_KV_PRODUCER_SJF_MAX_COLD_RUNNING=0 UNIFIED_KV_PRODUCER_SJF_COLD_PROGRESS_EVERY=0 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512 UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1 UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP=2 VLLM_HOST_STEP_TRACE=1 VLLM_HOST_STEP_TRACE_WINDOW=100" \
  --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1 UNIFIED_KV_MLA_BATCH_SPLIT=1 UNIFIED_KV_MLA_BATCH_SPLIT_MIN_TOKENS=10 UNIFIED_KV_MLA_BATCH_SPLIT_GROUP_SIZE=0 UNIFIED_KV_MLA_BATCH_SPLIT_P2P=1 UNIFIED_KV_MLA_BATCH_SPLIT_CTAS=32 UNIFIED_KV_MLA_BATCH_SPLIT_PDL=1" \
  || echo "WARN: GLM-5.1 P${PAR} Opt v2 exited with $?"

echo "[$(date -Is)] === ANALYZING $BASE/ukv_tp4/$TAG ==="
"$PY" "$SC/analyze_12n.py" --output "$BASE/ukv_tp4/$TAG/summary_full.json" "$BASE/ukv_tp4/$TAG" || true
"$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$BASE/ukv_tp4/$TAG/summary_steady900.json" "$BASE/ukv_tp4/$TAG" || true
echo "[$(date -Is)] === DONE ($TAG) ==="
