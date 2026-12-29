#!/usr/bin/env bash
# Usage: run_dsv32_hisparse_4p4d_a8dp8_nomtp.sh <GROUP: C2|S> <RUN_DIR> <CASE ...>
# Example: run_dsv32_hisparse_4p4d_a8dp8_nomtp.sh C2 /dockerdata/ukv3m/agentx_repro/runs12n/dsv32_hisparse_4p4d_A8dp8_nomtp_p192_p256_20261124 192:1800 256:1800
set -euo pipefail

GROUP=${1:?group C2|S}
RUN_DIR=${2:?run dir}
shift 2
CASES=("$@")

EXP=/dockerdata/ukv3m/agentx_repro/experiments/dsv32_hisparse_4p4d_dp8ep8_20261124
SC="$EXP/scripts12n"
mkdir -p "$RUN_DIR" /dockerdata/ukv3m/agentx_repro/aiperf_mmap_cache

export MODEL_PATH=/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2/snapshots/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6
export DATASET_DIR=/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740
export AIPERF_DATASET_MMAP_BASE_PATH=/dockerdata/ukv3m/agentx_repro/aiperf_mmap_cache
export AGX_STORE_DEVICES="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
export AGX_STORE_PAIR_POOLS=1
export AGX_STORE_SHARD_POOL="450 GB"

# PP=1: no VLLM_PP_LAYER_PARTITION; keep BLHNC to match HiSparse D
export MAIN_P_EXTRA_ENV="VLLM_KV_CACHE_LAYOUT=BLHNC"
export MAIN_P_ATTN_CFG='{"sparse_mla_prefill_workspace_factor":2}'

export UKV_OVERRIDE_ENV="UKV_STACK=main \
MODEL_PATH=$MODEL_PATH \
MAIN_MODEL_KIND=dsv32 \
MAIN_SERVED_MODEL=deepseek-v3.2 \
MAIN_PD_TRANSPORT=nixl \
MAIN_RUNNER_V2=1 \
MAIN_TREE=/dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull \
MAIN_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_HS_RUNTIME=/dockerdata/hisparse_run \
MAIN_P_EP=1 \
MAIN_D_EP=0 \
MAIN_P_MOE=humming \
MAIN_D_MOE=humming \
MAIN_P_W4A8=1 \
MAIN_D_W4A8=1 \
MAIN_P_HUMMING_GEMM_TYPE=auto \
MAIN_HUMMING_GEMM_TYPE=indexed \
MAIN_P_API_SERVERS=1 \
MAIN_KV_DTYPE=fp8_ds_mla \
MAIN_P_GPU_MEM_UTIL=0.95 \
MAIN_D_GPU_MEM_UTIL=0.93 \
MAIN_D_HISPARSE=1 \
MAIN_D_HISPARSE_GIB=256 \
MAIN_D_WATERMARK=0.05 \
MAIN_D_STORE_ROLE=none \
MAIN_SPEC_METHOD=none \
MAIN_MAX_BATCHED_TOKENS=4096 \
MAIN_D_MAX_BATCHED_TOKENS=2048 \
MAIN_RETENTION=none \
MAIN_RETENTION_CLI=0 \
AGX_STORE_POOL=1800GB \
STORE_LEASE_TTL=60000 \
AGX_BURST_PHASE_STARTS=1 \
STORE_DROP_CACHES=1"

export RUN_LAYOUT=A8dp8
export RUN_LABEL=dsv32_4p4d_A8dp8_hs_nomtp_hum_p95_d93_wm05_nostore_nixl

SMOKE_HOOK="mkdir -p \"\$CASE_DIR/p0\" && CASE_DIR=\"\$CASE_DIR/p0\" SMOKE_ROUTE=0:0,0 MAIN_SERVED_MODEL=deepseek-v3.2 \"\$VLLM_PYTHON\" $SC/smoke_3m.py"

exec bash "$SC/run_group.sh" "$GROUP" "$RUN_DIR" "${CASES[@]}" -- "$SMOKE_HOOK"
