#!/usr/bin/env bash
# Follow-up chain on Group S (head 28.12.27.89):
# Runs AFTER chain_p128_p192_20261117.sh finishes.
# Evaluates 5P3D Non-UKV (hg15 tree with UNIFIED_KV=0, H8m = 2P + 3P3D all PP2xTP4,
# NixlConnector + MooncakeStoreConnector, BASELINE_NIXL_SPEC aligned) across
# P384, P320, P256, P192, P128.
set -uo pipefail

AGX=/dockerdata/ukv3m/agentx_repro
HOSTS="28.12.27.89 28.12.130.156 28.12.25.24 28.12.131.237 28.12.131.123 28.12.24.176 28.12.129.138 28.12.26.16"
OUT_DIR=/dockerdata/ukv3m/agentx_repro/runs12n/nixlspec_5p3d_hg15_nonukv_h8m_20261117
STATUS_FILE=/dockerdata/ukv3m/agentx_repro/runs4p4d/chain_5p3d_nonukv_hg15_20261117.status

log() {
  echo "$(date -Is) $*" | tee -a "$STATUS_FILE"
}

wait_pid_exit() {
  local pid="$1"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    log "Waiting for chain_p128_p192_20261117.sh (PID=$pid) to finish..."
    while kill -0 "$pid" 2>/dev/null; do
      sleep 30
    done
    sleep 10
  fi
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

HG15_NONUKV_ENV="UKV_STACK=main \
MAIN_TREE=/dockerdata/ukv3m/agentx_repro/trees/hg15 \
MAIN_PYTHON=/dockerdata/ukv3m/venv/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/ukv3m/venv/bin/python \
MAIN_PD_TRANSPORT=nixl \
MAIN_EP=0 \
MAIN_P_GPU_MEM_UTIL=0.90 \
MAIN_D_GPU_MEM_UTIL=0.90 \
MAIN_RUNNER_V2=0 \
MAIN_SPEC_METHOD=mtp \
MAIN_SPEC_K=2 \
MAIN_P_MOE=humming \
MAIN_D_MOE=humming \
MAIN_P_W4A8=1 \
MAIN_D_W4A8=1 \
MAIN_HUMMING_GEMM_TYPE=indexed \
MAIN_D_MAX_BATCHED_TOKENS=2048 \
MAIN_D_CG_SIZES=[3,6,12,24,36,48,72,96,120,144,168,192,240,288] \
MAIN_RETENTION=2048 \
AGX_STORE_POOL=1800GB \
AGX_BURST_PHASE_STARTS=1 \
STORE_DROP_CACHES=1 \
MAIN_ESTIMATE_CUDAGRAPHS=0"

run_analyze_12n() {
  local dir="$1"
  local PY="$AGX/aiperf-venv/bin/python"
  local AN="$AGX/scripts12n/analyze_12n.py"
  "$PY" "$AN" --skip-seconds 900 --output "$dir/summary_skip900.json" "$dir"/hg15_nonukv_* || true
  "$PY" "$AN" --skip-seconds 300 --output "$dir/summary_skip300.json" "$dir"/hg15_nonukv_* || true
  "$PY" "$AN" --skip-seconds 0   --output "$dir/summary_skip0.json"   "$dir"/hg15_nonukv_* || true
}

: > "$STATUS_FILE"
P128_PID=$(pgrep -f "chain_p128_p192_20261117.sh" | head -n 1 || true)
wait_pid_exit "$P128_PID"

log "=== START 5P3D Non-UKV (hg15 + UNIFIED_KV=0 + H8m PP2xTP4 + NIXL) P384/320/256/192/128 ==="
mkdir -p "$OUT_DIR"

for P in 384 320 256 192 128; do
  wait_cluster_clean || exit 1
  log "[5P3D Non-UKV hg15 H8m] Starting P${P} -> $OUT_DIR"
  cd "$AGX"
  UKV_OVERRIDE_ENV="$HG15_NONUKV_ENV" \
  RUN_LAYOUT="H8m" \
  RUN_LABEL="hg15_nonukv_5p3d_h8m" \
  bash "$AGX/scripts12n/run_group.sh" S "$OUT_DIR" "${P}:1800"
  rc=$?
  log "[5P3D Non-UKV hg15 H8m] Finished P${P} exit=$rc"
  run_analyze_12n "$OUT_DIR"
done

log "=== ALL 5P3D Non-UKV (hg15) RUNS DONE ==="
