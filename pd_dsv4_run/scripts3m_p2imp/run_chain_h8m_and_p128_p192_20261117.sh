#!/usr/bin/env bash
# Sequential 64-card NIXL-Spec continuation chain on Group S (head 28.12.27.89):
#   Leg 1: 5P3D Baseline (ab12 + NIXL, layout H8m = 2P + 3P3D, all PP2xTP4) @ P320
#   Leg 2: 5P3D Baseline (ab12 + NIXL, layout H8m) @ P384
#   Leg 3: 4P4D Baseline (ab12 + NIXL, layout A8m = TP8) @ P128
#   Leg 4: 4P4D Baseline (ab12 + NIXL, layout A8m = TP8) @ P192
#   Leg 5: 5P3D UKV (hg15 + Scheme 2 + NIXL-Spec aligned) @ P128
#   Leg 6: 5P3D UKV (hg15 + Scheme 2 + NIXL-Spec aligned) @ P192
set -uo pipefail

AGX=/dockerdata/ukv3m/agentx_repro
HOSTS="28.12.27.89 28.12.130.156 28.12.25.24 28.12.131.237 28.12.131.123 28.12.24.176 28.12.129.138 28.12.26.16"
BASE_5P3D_DIR=/dockerdata/ukv3m/agentx_repro/runs12n/nixlspec_5p3d_ab12_h8m_20261117
BASE_4P4D_DIR=/dockerdata/ukv3m/agentx_repro/runs12n/nixlspec_4p4d_ab12_20261116
CHAIN_STATUS=/dockerdata/ukv3m/agentx_repro/runs4p4d/chain_h8m_and_p128_p192_20261117.status

log() {
  echo "$(date -Is) $*" | tee -a "$CHAIN_STATUS"
}

wait_cluster_clean() {
  log "Cleaning Mooncake stores, MPS daemons, and page caches across all 8 hosts..."
  for h in $HOSTS; do
    ssh -p 36022 -o BatchMode=yes -o StrictHostKeyChecking=no root@"$h" '
      echo quit | CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps/pipe nvidia-cuda-mps-control 2>/dev/null || true
      pkill -f "mooncake_client|mooncake_master|nvidia-cuda-mps" 2>/dev/null || true
      sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
    '
  done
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

AB12_NIXL_ENV="UKV_STACK=main \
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
STORE_DROP_CACHES=1 \
MAIN_TREE=/dockerdata/vllm_main_ab12 \
MAIN_PYTHON=/dockerdata/.vllm_main/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/.vllm_main/bin/python \
MAIN_HUMMING_GEMM_TYPE=1"

run_analyze_12n() {
  local dir="$1"
  local PY="$AGX/aiperf-venv/bin/python"
  local AN="$AGX/scripts12n/analyze_12n.py"
  "$PY" "$AN" --skip-seconds 900 --output "$dir/summary_skip900.json" "$dir"/base_* || true
  "$PY" "$AN" --skip-seconds 300 --output "$dir/summary_skip300.json" "$dir"/base_* || true
  "$PY" "$AN" --skip-seconds 0   --output "$dir/summary_skip0.json"   "$dir"/base_* || true
}

: > "$CHAIN_STATUS"
log "=== CHAIN START (6 runs): 5P3D Base H8m (P320,P384) -> 4P4D Base (P128,P192) -> 5P3D UKV (P128,P192) ==="

# ------------------------------------------------------------------------------
# Leg 1 & 2: 5P3D Baseline (ab12 + NIXL, H8m) @ P320, P384
# ------------------------------------------------------------------------------
mkdir -p "$BASE_5P3D_DIR"
for P in 320 384; do
  wait_cluster_clean || exit 1
  log "[5P3D Base H8m] Starting P${P} -> $BASE_5P3D_DIR"
  cd "$AGX"
  UKV_OVERRIDE_ENV="$AB12_NIXL_ENV" \
  RUN_LAYOUT="H8m" \
  RUN_LABEL="base_ab12_nixl_5p3d_h8m" \
  bash "$AGX/scripts12n/run_group.sh" S "$BASE_5P3D_DIR" "${P}:1800"
  rc=$?
  log "[5P3D Base H8m] Finished P${P} exit=$rc"
  run_analyze_12n "$BASE_5P3D_DIR"
done

# ------------------------------------------------------------------------------
# Leg 3 & 4: 4P4D Baseline (ab12 + NIXL, A8m) @ P128, P192
# ------------------------------------------------------------------------------
mkdir -p "$BASE_4P4D_DIR"
for P in 128 192; do
  wait_cluster_clean || exit 1
  log "[4P4D Base A8m] Starting P${P} -> $BASE_4P4D_DIR"
  cd "$AGX"
  UKV_OVERRIDE_ENV="$AB12_NIXL_ENV" \
  RUN_LAYOUT="A8m" \
  RUN_LABEL="base_ab12_nixl_4p4d" \
  bash "$AGX/scripts12n/run_group.sh" S "$BASE_4P4D_DIR" "${P}:1800"
  rc=$?
  log "[4P4D Base A8m] Finished P${P} exit=$rc"
  run_analyze_12n "$BASE_4P4D_DIR"
done

# ------------------------------------------------------------------------------
# Leg 5 & 6: 5P3D UKV (hg15 + Scheme 2 + NIXL-Spec) @ P128, P192
# ------------------------------------------------------------------------------
for P in 128 192; do
  wait_cluster_clean || exit 1
  TAG="ukvhg15_nixlspec_5p3d_p${P}"
  log "[5P3D UKV hg15] Starting P${P}: TAG=$TAG"
  PARALLEL="$P" TAG="$TAG" STORE_DROP_CACHES=1 \
    bash "$AGX/scripts3m/launch_5p3d_p320_p2imp_v3_nixlspec.sh"
  rc=$?
  log "[5P3D UKV hg15] Finished P${P}: TAG=$TAG exit=$rc"
done

log "=== ALL 6 RUNS IN CHAIN DONE ==="
