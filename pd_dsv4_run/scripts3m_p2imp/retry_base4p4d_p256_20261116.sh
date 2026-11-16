#!/usr/bin/env bash
set -uo pipefail
AGX=/dockerdata/ukv3m/agentx_repro
BASE_DIR=/dockerdata/ukv3m/agentx_repro/runs12n/nixlspec_4p4d_ab12_20261116
HOSTS="28.12.27.89 28.12.130.156 28.12.25.24 28.12.131.237 28.12.131.123 28.12.24.176 28.12.129.138 28.12.26.16"
CHAIN_STATUS=/dockerdata/ukv3m/agentx_repro/runs4p4d/chain_p256_ukv5p3d_and_base4p4d_20261116.status

log() { echo "$(date -Is) $*" | tee -a "$CHAIN_STATUS"; }

for h in $HOSTS; do
  ssh -p 36022 -o BatchMode=yes -o StrictHostKeyChecking=no root@"$h" '
    echo quit | CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps/pipe nvidia-cuda-mps-control 2>/dev/null || true
    sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
  '
done

log "[Leg 2 Clean Launch] Starting 4P4D Baseline (ab12 + NIXL, A8m) P256: DIR=$BASE_DIR"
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
log "[Leg 2 Clean Launch] Finished 4P4D Baseline P256: exit=$rc_base"

if [[ $rc_base -eq 0 && -f "$AGX/scripts12n/analyze_12n.py" ]]; then
  PY="$AGX/aiperf-venv/bin/python"
  AN="$AGX/scripts12n/analyze_12n.py"
  "$PY" "$AN" --skip-seconds 900 --output "$BASE_DIR/summary_skip900.json" "$BASE_DIR"/base_* || true
  "$PY" "$AN" --skip-seconds 300 --output "$BASE_DIR/summary_skip300.json" "$BASE_DIR"/base_* || true
  "$PY" "$AN" --skip-seconds 0   --output "$BASE_DIR/summary_skip0.json"   "$BASE_DIR"/base_* || true
  log "[Leg 2 Clean Launch] Updated summary_skip{900,300,0}.json in $BASE_DIR"
fi
exit $rc_base
