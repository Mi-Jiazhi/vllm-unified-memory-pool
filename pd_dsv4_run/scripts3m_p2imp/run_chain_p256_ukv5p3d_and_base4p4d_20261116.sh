#!/usr/bin/env bash
# Sequential 64-card P256 chain on Group S (head 28.12.27.89):
#   Leg 1: 5P3D UKV (hg15 + Scheme 2 CG288 + BASELINE_NIXL_SPEC strict alignment), P256 (1800s + 600s grace)
#   Leg 2: 4P4D Baseline (vllm_main_ab12 + NIXL, layout A8m = 4P4D TP8), P256 (1800s + 600s grace)
set -uo pipefail

AGX=/dockerdata/ukv3m/agentx_repro
HOSTS="28.12.27.89 28.12.130.156 28.12.25.24 28.12.131.237 28.12.131.123 28.12.24.176 28.12.129.138 28.12.26.16"
UKV_TAG=${UKV_TAG:-ukvhg15_nixlspec_5p3d_p256}
BASE_DIR=${BASE_DIR:-/dockerdata/ukv3m/agentx_repro/runs12n/nixlspec_4p4d_ab12_20261116}
CHAIN_STATUS=/dockerdata/ukv3m/agentx_repro/runs4p4d/chain_p256_ukv5p3d_and_base4p4d_20261116.status

log() {
  echo "$(date -Is) $*" | tee -a "$CHAIN_STATUS"
}

wait_cluster_clean() {
  log "Ensuring all 8 hosts have idle GPUs, stopped Mooncake stores, and flushed page caches..."
  for h in $HOSTS; do
    ssh -p 36022 -o BatchMode=yes -o StrictHostKeyChecking=no root@"$h" '
      pkill -f "mooncake_client|mooncake_master" 2>/dev/null || true
      sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
    ' &
  done
  wait
  for attempt in $(seq 1 36); do
    busy=0
    for h in $HOSTS; do
      max_used=$(ssh -p 36022 -o BatchMode=yes -o StrictHostKeyChecking=no root@"$h" \
        "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -nr | head -n1")
      if [[ -z "$max_used" ]] || (( max_used >= 2048 )); then
        busy=1
        break
      fi
    done
    (( busy == 0 )) && return 0
    log "Waiting for GPUs to clear (attempt $attempt/36)..."
    sleep 10
  done
  log "ERROR: GPUs still busy after 6 minutes"
  return 1
}

: > "$CHAIN_STATUS"
log "=== CHAIN P256 START: [1] $UKV_TAG -> [2] $BASE_DIR (base_ab12_nixl_4p4d_p256) ==="

# ------------------------------------------------------------------------------
# Leg 1: 5P3D UKV (hg15 + Scheme 2 + NIXL Spec aligned) @ P256
# ------------------------------------------------------------------------------
wait_cluster_clean || exit 1
log "[Leg 1/2] Starting 5P3D UKV P256: TAG=$UKV_TAG"
PARALLEL=256 TAG="$UKV_TAG" STORE_DROP_CACHES=1 \
  bash "$AGX/scripts3m/launch_5p3d_p320_p2imp_v3_nixlspec.sh"
rc_ukv=$?
log "[Leg 1/2] Finished 5P3D UKV P256: TAG=$UKV_TAG exit=$rc_ukv"

# ------------------------------------------------------------------------------
# Leg 2: 4P4D Baseline (vllm_main_ab12 + NIXL, BASELINE_NIXL_SPEC §2.2) @ P256
# ------------------------------------------------------------------------------
wait_cluster_clean || exit 1
mkdir -p "$BASE_DIR"
log "[Leg 2/2] Starting 4P4D Baseline (ab12 + NIXL, A8m) P256: DIR=$BASE_DIR"

COMMON_ENV="UKV_STACK=main \
MAIN_PD_TRANSPORT=nixl \
MAIN_EP=0 \
MAIN_P_GPU_MEM_UTIL=0.90 \
MAIN_D_GPU_MEM_UTIL=0.90 \
MAIN_RUNNER_V2=1 \
MAIN_SPEC_METHOD=mtp \
MAIN_SPEC_K=2 \
MAIN_P_MOE=humming \
MAIN_D_MOE=humming \
MAIN_P_W4A8=1 \
MAIN_D_W4A8=1 \
MAIN_D_MAX_BATCHED_TOKENS=2048 \
MAIN_RETENTION=2048 \
AGX_STORE_POOL=1800GB \
AGX_BURST_PHASE_STARTS=1 \
STORE_DROP_CACHES=1"

AB12_NIXL_ENV="$COMMON_ENV \
MAIN_TREE=/dockerdata/vllm_main_ab12 \
MAIN_PYTHON=/dockerdata/.vllm_main/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/.vllm_main/bin/python \
MAIN_HUMMING_GEMM_TYPE=1"

cd "$AGX"
UKV_OVERRIDE_ENV="$AB12_NIXL_ENV" \
RUN_LAYOUT="A8m" \
RUN_LABEL="base_ab12_nixl_4p4d" \
bash "$AGX/scripts12n/run_group.sh" S "$BASE_DIR" "256:1800"
rc_base=$?
log "[Leg 2/2] Finished 4P4D Baseline P256: DIR=$BASE_DIR exit=$rc_base"

# Auto-generate 3-window summaries for the 4P4D Baseline runs (covers p256, p320, and p384)
if [[ $rc_base -eq 0 && -f "$AGX/scripts12n/analyze_12n.py" ]]; then
  PY="$AGX/aiperf-venv/bin/python"
  AN="$AGX/scripts12n/analyze_12n.py"
  "$PY" "$AN" --skip-seconds 900 --output "$BASE_DIR/summary_skip900.json" "$BASE_DIR"/base_* || true
  "$PY" "$AN" --skip-seconds 300 --output "$BASE_DIR/summary_skip300.json" "$BASE_DIR"/base_* || true
  "$PY" "$AN" --skip-seconds 0   --output "$BASE_DIR/summary_skip0.json"   "$BASE_DIR"/base_* || true
  log "[Leg 2/2] Updated summary_skip{900,300,0}.json in $BASE_DIR"
fi

log "=== CHAIN P256 DONE: rc_ukv=$rc_ukv rc_base=$rc_base ==="
exit $(( rc_ukv != 0 ? rc_ukv : rc_base ))
