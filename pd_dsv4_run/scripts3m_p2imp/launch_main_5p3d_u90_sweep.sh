#!/usr/bin/env bash
# 64-card Native vLLM 5P3D Baseline (H8m, util=0.90) formal sweep: P256 -> P320 -> P384
# Strictly aligned with 4P4D Baseline (runs12n/main_formal/humtp_u90_4p4d_Y):
# - Hosts: Group Y (28.12.27.89 .. 28.12.26.16)
# - Layout: H8m (3 pairs PP2xTP4 P+D on hosts 0..5, 2 single-host PP2xTP4 P on hosts 6, 7)
# - Stack: UKV_STACK=main, MAIN_TREE=/dockerdata/vllm_main_ab12, MAIN_RUNNER_V2=1
# - Model & Backend: MTP k=2, MAIN_EP=0, MAIN_P_MOE=humming, MAIN_D_MOE=humming
# - Memory & Batch: MAIN_D_GPU_MEM_UTIL=0.90, MAIN_D_MAX_BATCHED_TOKENS=2048, MAIN_RETENTION=2048
# - Store & Workload: AGX_STORE_POOL=1600GB, AGX_BURST_PHASE_STARTS=1, STORE_DROP_CACHES=1, 1800s + 600s grace
set -euo pipefail

cd /dockerdata/ukv3m/agentx_repro
RUN_DIR=/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/humtp_u90_5p3d_Y
mkdir -p "$RUN_DIR"

export UKV_OVERRIDE_ENV="UKV_STACK=main MAIN_TREE=/dockerdata/vllm_main_ab12 MAIN_RUNNER_V2=1 MAIN_SPEC_METHOD=mtp MAIN_SPEC_K=2 MAIN_EP=0 MAIN_P_MOE=humming MAIN_D_MOE=humming MAIN_D_GPU_MEM_UTIL=0.90 MAIN_D_MAX_BATCHED_TOKENS=2048 MAIN_RETENTION=2048 AGX_STORE_POOL=1600GB AGX_BURST_PHASE_STARTS=1 STORE_DROP_CACHES=1"
export RUN_LAYOUT=H8m
export RUN_LABEL=H8m_u90_5p3d

echo "$(date -Is) start 5P3D Baseline sweep (P256 -> P320 -> P384) in $RUN_DIR"
bash scripts12n/run_group.sh Y "$RUN_DIR" 256:1800 320:1800 384:1800 \
  -- '"/dockerdata/.vllm_main/bin/python" /dockerdata/ukv3m/agentx_repro/scripts12n/smoke_3m.py'
rc=$?
echo "$(date -Is) end 5P3D Baseline sweep exit=$rc"
exit $rc
