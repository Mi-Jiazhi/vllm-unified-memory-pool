#!/usr/bin/env bash
set -euo pipefail

EXP=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126
SC="$EXP/scripts12n"
RUN_ROOT=/dockerdata/ukv3m/agentx_repro/runs12n/glm51_4p4d_d_dp8ep8_ab_p320_20261126
mkdir -p "$RUN_ROOT" /dockerdata/ukv3m/agentx_repro/aiperf_mmap_cache

export MODEL_PATH=/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db
export DATASET_DIR=/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740
export AIPERF_DATASET_MMAP_BASE_PATH=/dockerdata/ukv3m/agentx_repro/aiperf_mmap_cache
export AGX_STORE_DEVICES="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
export AGX_STORE_PAIR_POOLS=all
export AGX_STORE_SHARD_POOL="600 GB"

# Both P and D use BLHNC (required for NIXL compatibility when HiSparse is ON or OFF)
export MAIN_P_EXTRA_ENV="VLLM_KV_CACHE_LAYOUT=BLHNC"
export MAIN_D_EXTRA_ENV="VLLM_KV_CACHE_LAYOUT=BLHNC"
export MAIN_P_ATTN_CFG='{"sparse_mla_prefill_workspace_factor":2}'

COMMON_OVERRIDE="UKV_STACK=main \
MODEL_PATH=$MODEL_PATH \
MAIN_MODEL_KIND=glm51 \
MAIN_SERVED_MODEL=glm-5.1 \
MAIN_PD_TRANSPORT=nixl \
MAIN_RUNNER_V2=1 \
MAIN_TREE=/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull \
MAIN_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_HS_RUNTIME=/dockerdata/hisparse_run \
MAIN_P_EP=1 \
MAIN_D_EP=1 \
MAIN_P_MOE=humming \
MAIN_D_MOE=humming \
MAIN_P_W4A8=1 \
MAIN_D_W4A8=1 \
MAIN_P_HUMMING_GEMM_TYPE=auto \
MAIN_HUMMING_GEMM_TYPE=indexed \
MAIN_P_API_SERVERS=1 \
MAIN_D_API_SERVERS=1 \
MAIN_KV_DTYPE=fp8_ds_mla \
MAIN_P_GPU_MEM_UTIL=0.95 \
MAIN_D_GPU_MEM_UTIL=0.93 \
MAIN_D_CG_SIZES=[1,2,3,4,6,8,10,12,16,20,24,28,32,40,48,64] \
MAIN_D_WATERMARK=0.05 \
MAIN_D_STORE_ROLE=none \
MAIN_SPEC_METHOD=none \
MAIN_MAX_BATCHED_TOKENS=4096 \
MAIN_D_MAX_BATCHED_TOKENS=2048 \
MAIN_RETENTION=none \
MAIN_RETENTION_CLI=0 \
AGX_STORE_POOL=4800GB \
STORE_LEASE_TTL=60000 \
AGX_BURST_PHASE_STARTS=1 \
STORE_DROP_CACHES=1"

export RUN_LAYOUT=A8dp8d
SMOKE_HOOK="mkdir -p \"\$CASE_DIR/p0\" && CASE_DIR=\"\$CASE_DIR/p0\" SMOKE_ROUTE=0:0,0 MAIN_SERVED_MODEL=glm-5.1 \"\$VLLM_PYTHON\" $SC/smoke_3m.py"

echo "============================================================"
echo "$(date -Is) [EXP 1] Starting HiSparse D-DP8EP8 (MAIN_D_HISPARSE=1, 64G/rank) P320..."
echo "============================================================"
UKV_OVERRIDE_ENV="$COMMON_OVERRIDE MAIN_D_HISPARSE=1 MAIN_D_HISPARSE_GIB=64" \
RUN_LABEL=exp1_hisparse_d_dp8ep8 \
  bash "$SC/run_group.sh" H2D "$RUN_ROOT/exp1_hisparse" 320:1800 -- "$SMOKE_HOOK"

/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python "$SC/analyze_12n.py" \
  --output "$RUN_ROOT/exp1_hisparse/summary_full.json" \
  "$RUN_ROOT/exp1_hisparse/exp1_hisparse_d_dp8ep8_p320" || true
/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python "$SC/analyze_12n.py" \
  --skip-seconds 900 \
  --output "$RUN_ROOT/exp1_hisparse/summary_steady900.json" \
  "$RUN_ROOT/exp1_hisparse/exp1_hisparse_d_dp8ep8_p320" || true

echo "============================================================"
echo "$(date -Is) [EXP 2] Starting Baseline No-HiSparse D-DP8EP8 (MAIN_D_HISPARSE=0) P320..."
echo "============================================================"
UKV_OVERRIDE_ENV="$COMMON_OVERRIDE MAIN_D_HISPARSE=0" \
RUN_LABEL=exp2_nohisparse_d_dp8ep8 \
  bash "$SC/run_group.sh" H2D "$RUN_ROOT/exp2_nohisparse" 320:1800 -- "$SMOKE_HOOK"

/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python "$SC/analyze_12n.py" \
  --output "$RUN_ROOT/exp2_nohisparse/summary_full.json" \
  "$RUN_ROOT/exp2_nohisparse/exp2_nohisparse_d_dp8ep8_p320" || true
/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python "$SC/analyze_12n.py" \
  --skip-seconds 900 \
  --output "$RUN_ROOT/exp2_nohisparse/summary_steady900.json" \
  "$RUN_ROOT/exp2_nohisparse/exp2_nohisparse_d_dp8ep8_p320" || true

echo "============================================================"
echo "$(date -Is) ALL DONE! Both Exp 1 and Exp 2 completed."
echo "============================================================"
