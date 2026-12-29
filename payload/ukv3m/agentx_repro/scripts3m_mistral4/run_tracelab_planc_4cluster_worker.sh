#!/usr/bin/env bash
# Plan C: Full 43-point TraceLab Grid Completion across 4 x 32-GPU H20-3e Clusters
# Matches AgentX concurrency grids on all 3 models (Mistral-4, DeepSeek-V3.2, GLM-5.1) x 4 systems:
#   - Mistral-4 (8 pts: 4,8,12,16,20,24,28,32) with UKV Opt v7 ECFast
#   - DSV32     (9 pts: 32,40,48,56,64,72,80,88,96) with UKV Opt v2 BSMLA
#   - GLM-5.1   (8 pts: 8,16,24,32,40,48,56,64) with UKV Opt v2 BSMLA
#
# Usage: run_tracelab_planc_4cluster_worker.sh <c1|c2|c3|c4>
set -uo pipefail
ulimit -c 0

CLUSTER="${1:?Usage: $0 <c1|c2|c3|c4>}"

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
VLLM_PY=/dockerdata/ukv3m/venv_hk0118/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SM=/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
SSH_CMD=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

DSV_BASE=/dockerdata/ukv3m/agentx_repro/runs12n/tracelab_2p2d_mtp1_20261205_isl135k/dsv32
DSV_DS=/dockerdata/ukv3m/agentx_repro/datasets/tracelab-codex-160k-v2-isl135k
DSV_SHA=3b0153e1f4c791b5b9cd49b42b06da02a3d43880c0a6408631082e5fe295de28

GLM_BASE=/dockerdata/ukv3m/agentx_repro/runs12n/tracelab_2p2d_mtp1_20261205_isl149k/glm51
GLM_DS=/dockerdata/ukv3m/agentx_repro/datasets/tracelab-codex-196k-v2-isl149k
GLM_SHA=8f201879bb37fee966c2e57b49c763740415895648e4a06daa47cb1c936f63a6

M4_BASE=/dockerdata/ukv3m/agentx_repro/runs12n/tracelab_2p2d_mistral4_nvfp4_dspark3_isl512k_20261205/mistral4
M4_DS=/dockerdata/ukv3m/agentx_repro/datasets/tracelab-750k-v2-isl512k

NONUKV_POINT="$SM/run_tracelab_native_pp2tp4_point.sh"
M4_V7_POINT="$SM/run_tracelab_mistral4_ukv_v7_ecfast_point.sh"

case "$CLUSTER" in
  c1)
    HOSTS=(28.12.24.218 28.12.128.37 28.12.27.154 28.12.27.87)
    HEAD=28.12.24.218
    GROUP_NAME=TL1
    FRONT_PORT=8191
    ;;
  c2)
    HOSTS=(28.12.24.7 28.12.27.109 28.12.131.138 28.12.129.234)
    HEAD=28.12.24.7
    GROUP_NAME=TL2
    FRONT_PORT=8192
    ;;
  c3)
    HOSTS=(28.12.130.156 28.12.26.167 28.12.25.181 28.12.129.138)
    HEAD=28.12.130.156
    GROUP_NAME=TL3
    FRONT_PORT=8193
    ;;
  c4)
    HOSTS=(28.12.25.81 28.12.128.85 28.12.128.166 28.12.27.86)
    HEAD=28.12.25.81
    GROUP_NAME=TL4
    FRONT_PORT=8194
    ;;
  *)
    echo "Unknown cluster: $CLUSTER" >&2
    exit 2
    ;;
esac

H0="${HOSTS[0]}"; H1="${HOSTS[1]}"; H2="${HOSTS[2]}"; H3="${HOSTS[3]}"

drop_caches() {
  for h in "${HOSTS[@]}"; do
    timeout 20 "${SSH_CMD[@]}" root@"$h" 'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
  done
  wait
  sleep 3
}

analyze_dir() {
  local dir=$1
  echo "[$(date -Is)] === [$CLUSTER] ANALYZING $dir ==="
  "$PY" "$SC/analyze_12n.py" --output "$dir/summary_full.json" "$dir" || true
  "$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$dir/summary_steady900.json" "$dir" || true
}

run_dsv32_ukv() {
  local PAR=$1
  local TAG="p${PAR}_r12_popt_c2k_minl512_sticky_opt_v2_bsmla"
  local OUT="$DSV_BASE/ukv_tp4/$TAG"
  mkdir -p "$DSV_BASE/ukv_tp4"
  if [[ -f "$OUT/summary_steady900.json" ]]; then
    echo "[$(date -Is)] SKIP [$CLUSTER DSV32 UKV] P${PAR}: already done"
    return 0
  fi
  drop_caches
  rm -rf "$OUT"
  echo "[$(date -Is)] === [$CLUSTER DSV32 UKV Opt v2] START P${PAR} on ${HOSTS[*]} (port=$FRONT_PORT) ==="
  export UKV_PROXY_STICKY_P_KV_CAP=0.92
  export UKV_PROXY_STICKY_IGNORE_P_WAIT=1
  "$PY" -u "$S3/run_4p4d_dsv32_dp4.py" \
    --run-root "$DSV_BASE/ukv_tp4" \
    --tag "$TAG" \
    --dataset-dir "$DSV_DS" \
    --front-port "$FRONT_PORT" \
    --pairs "p1:${H0}:${H1}" "p2:${H2}:${H3}" \
    --parallel "$PAR" --duration 1800 --grace 600 \
    --max-context-length 160000 \
    --enable-mtp --mtp-k 1 \
    --sticky-prefill --c4a-permute-keys swap \
    --nvls --nvls-leader-only --persistent-ctas 4 \
    --ratio 0.12 --p-util 0.94 --d-util 0.93 --d-watermark 0.02 \
    --p-chunk 2048 --pp-async-metadata 1 \
    --producer-sjf 1 --producer-sjf-aging-tok-s 512.0 \
    --pp-partition 31,30 \
    --pool-all-hosts --pool-gb 600 \
    --max-new-reqs-per-decode-step 4 \
    --numa-pin --live-soft-caps-only --session-balance-weight 2.0 \
    --extra-p-env "UNIFIED_KV_PRODUCER_SJF_RUNNING_AGING_TOK_S=0.0 UNIFIED_KV_PRODUCER_SJF_STARVE_AFTER_S=0.0 UNIFIED_KV_PRODUCER_SJF_MAX_KV_USAGE=0.0 UNIFIED_KV_PRODUCER_SJF_MAX_COLD_RUNNING=0 UNIFIED_KV_PRODUCER_SJF_COLD_PROGRESS_EVERY=0 UNIFIED_KV_STORE_MIN_LOAD_TOKENS=512 UNIFIED_KV_LOAD_LOOKAHEAD_SJF_IGNORE_COLD=1 UNIFIED_KV_MAX_ASYNC_LOADS_PER_STEP=2 VLLM_HOST_STEP_TRACE=1 VLLM_HOST_STEP_TRACE_WINDOW=100" \
    --extra-d-env "UNIFIED_KV_IPC_WARM_PULL=1 UNIFIED_KV_IPC_WARM_CTAS=8 UNIFIED_KV_PACK_IPC_ARRAYS=1 UNIFIED_KV_MLA_BATCH_SPLIT=1 UNIFIED_KV_MLA_BATCH_SPLIT_MIN_TOKENS=12 UNIFIED_KV_MLA_BATCH_SPLIT_GROUP_SIZE=0 UNIFIED_KV_MLA_BATCH_SPLIT_P2P=1 UNIFIED_KV_MLA_BATCH_SPLIT_CTAS=32 UNIFIED_KV_MLA_BATCH_SPLIT_PDL=1" \
    || echo "WARN: [$CLUSTER DSV32 UKV] P${PAR} exited with $?"
  analyze_dir "$OUT"
}

run_dsv32_dp8() {
  local SYS=$1 PAR=$2
  local OUT_PAR="$DSV_BASE/$SYS/p${PAR}"
  local CASE_DIR="$OUT_PAR/${SYS}_p${PAR}"
  mkdir -p "$DSV_BASE/$SYS"
  if [[ -f "$CASE_DIR/summary_steady900.json" ]]; then
    echo "[$(date -Is)] SKIP [$CLUSTER DSV32 $SYS] P${PAR}: already done"
    return 0
  fi
  drop_caches
  rm -rf "$OUT_PAR"
  echo "[$(date -Is)] === [$CLUSTER DSV32 $SYS] START P${PAR} on ${HOSTS[*]} (head=$HEAD, group=$GROUP_NAME) ==="
  "${SSH_CMD[@]}" root@"$HEAD" "bash -lc '
    set -uo pipefail
    export DATASET_DIR=$DSV_DS
    export AGX_DATASET_SHA256=$DSV_SHA
    export AGX_STORE_POOL_PORT=19554
    rm -rf \"$OUT_PAR\"
    bash /dockerdata/ukv3m/agentx_repro/scripts3m/run_2p2d_dp8_mtp1.sh \
      dsv32 $SYS \"$OUT_PAR\" $SYS ${PAR}:1800 600 0 $GROUP_NAME
  '" || echo "WARN: [$CLUSTER DSV32 $SYS] P${PAR} exited with $?"
  mkdir -p "$OUT_PAR"
  "${SSH_CMD[@]}" root@"$HEAD" "tar -C \"$OUT_PAR\" -cf - ." | tar -C "$OUT_PAR" -xf - || true
  analyze_dir "$CASE_DIR"
}

run_glm51_ukv() {
  local PAR=$1
  local TAG="p${PAR}_r12_popt_c2k_minl512_sticky_opt_v2_bsmla"
  local OUT="$GLM_BASE/ukv_tp4/$TAG"
  mkdir -p "$GLM_BASE/ukv_tp4"
  if [[ -f "$OUT/summary_steady900.json" ]]; then
    echo "[$(date -Is)] SKIP [$CLUSTER GLM51 UKV] P${PAR}: already done"
    return 0
  fi
  drop_caches
  rm -rf "$OUT"
  echo "[$(date -Is)] === [$CLUSTER GLM51 UKV Opt v2] START P${PAR} on ${HOSTS[*]} (port=$FRONT_PORT) ==="
  export UKV_PROXY_STICKY_P_KV_CAP=0.92
  export UKV_PROXY_STICKY_IGNORE_P_WAIT=1
  "$PY" -u "$S3/run_4p4d_glm51_dp4.py" \
    --run-root "$GLM_BASE/ukv_tp4" \
    --tag "$TAG" \
    --dataset-dir "$GLM_DS" \
    --front-port "$FRONT_PORT" \
    --pairs "g1:${H0}:${H1}" "g2:${H2}:${H3}" \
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
    || echo "WARN: [$CLUSTER GLM51 UKV] P${PAR} exited with $?"
  analyze_dir "$OUT"
}

run_glm51_dp8() {
  local SYS=$1 PAR=$2
  local OUT_PAR="$GLM_BASE/$SYS/p${PAR}"
  local CASE_DIR="$OUT_PAR/${SYS}_p${PAR}"
  mkdir -p "$GLM_BASE/$SYS"
  if [[ -f "$CASE_DIR/summary_steady900.json" ]]; then
    echo "[$(date -Is)] SKIP [$CLUSTER GLM51 $SYS] P${PAR}: already done"
    return 0
  fi
  drop_caches
  rm -rf "$OUT_PAR"
  echo "[$(date -Is)] === [$CLUSTER GLM51 $SYS] START P${PAR} on ${HOSTS[*]} (head=$HEAD, group=$GROUP_NAME) ==="
  "${SSH_CMD[@]}" root@"$HEAD" "bash -lc '
    set -uo pipefail
    export DATASET_DIR=$GLM_DS
    export AGX_DATASET_SHA256=$GLM_SHA
    export AGX_STORE_POOL_PORT=19554
    rm -rf \"$OUT_PAR\"
    bash /dockerdata/ukv3m/agentx_repro/scripts3m/run_2p2d_dp8_mtp1.sh \
      glm51 $SYS \"$OUT_PAR\" $SYS ${PAR}:1800 600 0 $GROUP_NAME
  '" || echo "WARN: [$CLUSTER GLM51 $SYS] P${PAR} exited with $?"
  mkdir -p "$OUT_PAR"
  "${SSH_CMD[@]}" root@"$HEAD" "tar -C \"$OUT_PAR\" -cf - ." | tar -C "$OUT_PAR" -xf - || true
  analyze_dir "$CASE_DIR"
}

run_m4_ukv_v7() {
  local PAR=$1
  local OUT="$M4_BASE/ukv_tp4/p${PAR}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v7_ecfast"
  if [[ -f "$OUT/summary_steady900.json" ]]; then
    echo "[$(date -Is)] SKIP [$CLUSTER M4 UKV v7] P${PAR}: already done"
    return 0
  fi
  bash "$M4_V7_POINT" "$PAR" "$FRONT_PORT" "$H0" "$H1" "$H2" "$H3" 1800
}

run_m4_dp8() {
  local SYS=$1 PAR=$2
  local CASE_DIR="$M4_BASE/$SYS/p${PAR}/${SYS}_dspark3_p${PAR}"
  mkdir -p "$M4_BASE/$SYS/p${PAR}"
  if [[ -f "$CASE_DIR/summary_steady900.json" ]]; then
    echo "[$(date -Is)] SKIP [$CLUSTER M4 $SYS] P${PAR}: already done"
    return 0
  fi
  drop_caches
  rm -rf "$CASE_DIR"
  local MAX_LEN=768000 D_UTIL=0.955 HOST_POOL=0 MASTER_PORT=50059
  if [[ "$SYS" == "hisparse_dp8" ]]; then
    MAX_LEN=786432
    D_UTIL=0.97
    HOST_POOL=64
    MASTER_PORT=50056
  fi
  echo "[$(date -Is)] === [$CLUSTER M4 $SYS] START P${PAR} on ${HOSTS[*]} (port=$FRONT_PORT) ==="
  "$PY" -u "$SM/run_2p2d_mistral4_dp8_agentx.py" \
    --sys-tag "$SYS" \
    --run-dir "$CASE_DIR" \
    --dataset-dir "$M4_DS" \
    --p-hosts "$H0" "$H1" \
    --d-hosts "$H2" "$H3" \
    --proxy-port "$FRONT_PORT" \
    --store-master-port "$MASTER_PORT" \
    --store-shard-gb 600 --lease-ttl 60000 \
    --max-model-len "$MAX_LEN" --max-context-length 750000 \
    --parallel "$PAR" --duration 1800 --grace 600 \
    --p-util 0.97 --d-util "$D_UTIL" --d-watermark 0.05 \
    --p-chunk 2048 --d-chunk 2048 \
    --host-pool-gib-per-dp "$HOST_POOL" \
    --spec-method dspark --spec-k 3 \
    --runner-branch v2_upstream || echo "WARN: [$CLUSTER M4 $SYS] P${PAR} exited with $?"
  analyze_dir "$CASE_DIR"
}

run_nonukv() {
  local MODEL=$1 PAR=$2
  bash "$NONUKV_POINT" "$MODEL" "$PAR" "$FRONT_PORT" "$H0" "$H1" "$H2" "$H3" 1800
}

echo "[$(date -Is)] ========== PLAN C WORKER [$CLUSTER] START (hosts=${HOSTS[*]}, port=$FRONT_PORT) =========="

case "$CLUSTER" in
  c1)
    # 12 runs: DSV32 [40, 56, 72, 88] x (ukv, base_dp8, hisparse_dp8)
    for P in 40 56 72 88; do
      run_dsv32_ukv "$P"
      run_dsv32_dp8 base_dp8 "$P"
      run_dsv32_dp8 hisparse_dp8 "$P"
    done
    ;;
  c2)
    # 9 runs: M4 UKV v7 P32 -> M4 base/hs [P20, P12, P28] -> DSV32 nonukv [P40, P88]
    run_m4_ukv_v7 32
    for P in 20 12 28; do
      run_m4_dp8 base_dp8 "$P"
      run_m4_dp8 hisparse_dp8 "$P"
    done
    run_nonukv dsv32 40
    run_nonukv dsv32 88
    ;;
  c3)
    # 10 runs: M4 UKV v7 [P4, P8, P20, P12, P28] -> M4 nonukv [P20, P12, P28] -> DSV32 nonukv [P56, P72]
    for P in 4 8 20 12 28; do
      run_m4_ukv_v7 "$P"
    done
    for P in 20 12 28; do
      run_nonukv mistral4 "$P"
    done
    run_nonukv dsv32 56
    run_nonukv dsv32 72
    ;;
  c4)
    # 12 runs: GLM51 [P56, P24, P8] x (ukv, nonukv, base_dp8, hisparse_dp8)
    for P in 56 24 8; do
      run_glm51_ukv "$P"
      run_nonukv glm51 "$P"
      run_glm51_dp8 base_dp8 "$P"
      run_glm51_dp8 hisparse_dp8 "$P"
    done
    ;;
esac

echo "[$(date -Is)] ========== PLAN C WORKER [$CLUSTER] ALL DONE =========="
