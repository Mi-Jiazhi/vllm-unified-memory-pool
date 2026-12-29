#!/usr/bin/env bash
# TraceLab Codex (ISL ~135K, 160K) 3-System Sweep on Cluster 1 (32x H20-3e, 2P2D)
# Model: DeepSeek-V3.2 (61L + 1L MTP) | Systems: UKV TP4 Opt v2, Base DP8, HiSparse DP8
# Waits for prov_c1_dsv32 provisioning to finish, syncs TraceLab dataset & configs to head, then sweeps.
# Concurrencies: P64 -> P32 -> P80 -> P48 -> P96 (interleaved 3 systems per concurrency)
set -uo pipefail
ulimit -c 0

HEAD=28.12.24.218
P1_A=28.12.24.218
P1_B=28.12.128.37
P2_A=28.12.27.154
P2_B=28.12.27.87
HOSTS=("$P1_A" "$P1_B" "$P2_A" "$P2_B")
FRONT_PORT=8191

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
BASE=/dockerdata/ukv3m/agentx_repro/runs12n/tracelab_2p2d_mtp1_20261205_isl135k/dsv32
DATASET_DIR=/dockerdata/ukv3m/agentx_repro/datasets/tracelab-codex-160k-v2-isl135k
DATASET_SHA=3b0153e1f4c791b5b9cd49b42b06da02a3d43880c0a6408631082e5fe295de28
SSH_CMD=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

PARS=("$@")
if [ "${#PARS[@]}" -eq 0 ]; then
  PARS=(64 32 80 48 96)
fi

echo "[$(date -Is)] === Syncing TraceLab DS-V3.2 dataset & updated scripts12n to Cluster 1 head ($HEAD) ==="
tar -C /dockerdata/ukv3m/agentx_repro -cf - \
  scripts3m/run_2p2d_dp8_mtp1.sh \
  experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n/common12n.env \
  experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n/run_case_12n.py \
  datasets/tracelab-codex-160k-v2-isl135k \
  | "${SSH_CMD[@]}" root@"$HEAD" 'tar -C /dockerdata/ukv3m/agentx_repro -xf -'

echo "[$(date -Is)] === Verifying all 4 Cluster 1 hosts have 163 safetensors ==="
for h in "${HOSTS[@]}"; do
  cnt=$("${SSH_CMD[@]}" root@"$h" 'ls /dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2/snapshots/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/*.safetensors 2>/dev/null | wc -l')
  echo "  $h: safetensors=$cnt/163"
  if [[ "$cnt" -ne 163 ]]; then
    echo "ERROR: $h missing safetensors ($cnt != 163)" >&2
    exit 1
  fi
done

mkdir -p "$BASE/ukv_tp4" "$BASE/base_dp8" "$BASE/hisparse_dp8"

drop_caches() {
  for h in "${HOSTS[@]}"; do
    timeout 20 "${SSH_CMD[@]}" root@"$h" \
      'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
  done
  wait
  sleep 5
}

analyze_dir() {
  local dir=$1
  echo "[$(date -Is)] === [TL-DSV32] ANALYZING $dir ==="
  "$PY" "$SC/analyze_12n.py" --output "$dir/summary_full.json" "$dir" || true
  "$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$dir/summary_steady900.json" "$dir" || true
}

run_ukv() {
  local PAR=$1
  local TAG="p${PAR}_r12_popt_c2k_minl512_sticky_opt_v2_bsmla"
  local OUT="$BASE/ukv_tp4/$TAG"
  if [[ -f "$OUT/summary_steady900.json" ]]; then
    echo "[$(date -Is)] SKIP [TL-DSV32 UKV] P${PAR}: already has summary_steady900.json"
    return 0
  fi
  drop_caches
  rm -rf "$OUT"
  echo "[$(date -Is)] === [TL-DSV32 UKV Opt v2] START P${PAR} on ${HOSTS[*]} (port=$FRONT_PORT) ==="
  export UKV_PROXY_STICKY_P_KV_CAP=0.92
  export UKV_PROXY_STICKY_IGNORE_P_WAIT=1
  "$PY" -u "$S3/run_4p4d_dsv32_dp4.py" \
    --run-root "$BASE/ukv_tp4" \
    --tag "$TAG" \
    --dataset-dir "$DATASET_DIR" \
    --front-port "$FRONT_PORT" \
    --pairs "p1:${P1_A}:${P1_B}" "p2:${P2_A}:${P2_B}" \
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
    || echo "WARN: [TL-DSV32 UKV] P${PAR} exited with $?"
  analyze_dir "$OUT"
}

run_dp8() {
  local SYS=$1 PAR=$2
  local OUT_PAR="$BASE/$SYS/p${PAR}"
  local CASE_DIR="$OUT_PAR/${SYS}_p${PAR}"
  if [[ -f "$CASE_DIR/summary_steady900.json" ]]; then
    echo "[$(date -Is)] SKIP [TL-DSV32 $SYS] P${PAR}: already has summary_steady900.json"
    return 0
  fi
  drop_caches
  rm -rf "$OUT_PAR"
  echo "[$(date -Is)] === [TL-DSV32 $SYS] START P${PAR} on ${HOSTS[*]} (head=$HEAD, group=TL1) ==="
  "${SSH_CMD[@]}" root@"$HEAD" "bash -lc '
    set -uo pipefail
    export DATASET_DIR=$DATASET_DIR
    export AGX_DATASET_SHA256=$DATASET_SHA
    export AGX_STORE_POOL_PORT=19554
    rm -rf \"$OUT_PAR\"
    bash /dockerdata/ukv3m/agentx_repro/scripts3m/run_2p2d_dp8_mtp1.sh \
      dsv32 $SYS \
      \"$OUT_PAR\" \
      $SYS \
      ${PAR}:1800 600 0 TL1
  '" || echo "WARN: [TL-DSV32 $SYS] P${PAR} exited with $?"

  mkdir -p "$OUT_PAR"
  "${SSH_CMD[@]}" root@"$HEAD" "tar -C \"$OUT_PAR\" -cf - ." | tar -C "$OUT_PAR" -xf - || true
  analyze_dir "$CASE_DIR"
}

echo "[$(date -Is)] === Starting TraceLab DeepSeek-V3.2 3-System Sweep: PARS=(${PARS[*]}) ==="
for PAR in "${PARS[@]}"; do
  run_ukv "$PAR"
  run_dp8 base_dp8 "$PAR"
  run_dp8 hisparse_dp8 "$PAR"
done
echo "[$(date -Is)] === ALL TraceLab DeepSeek-V3.2 SWEEP DONE ==="
