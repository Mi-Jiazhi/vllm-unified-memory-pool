#!/usr/bin/env bash
set -euo pipefail

# Usage: run_2p2d_dp8_mtp1.sh <glm51|dsv32> <base_dp8|hisparse_dp8> <run_dir> <label> <parallel:duration> [grace] [with_smoke3m]
MODEL_TAG=${1:?glm51|dsv32}
SYS_TAG=${2:?base_dp8|hisparse_dp8}
RUN_DIR=${3:?run dir}
LABEL=${4:?label}
CASE_SPEC=${5:?parallel:duration}
GRACE=${6:-600}
WITH_SMOKE3M=${7:-0}
HOST_GROUP=${8:-H2D4}

EXP=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126
SC="$EXP/scripts12n"
mkdir -p "$RUN_DIR" /dockerdata/ukv3m/agentx_repro/aiperf_mmap_cache

case "$MODEL_TAG" in
  glm51)
    export MODEL_PATH=/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db
    MAIN_MODEL_KIND=glm51
    MAIN_SERVED_MODEL=glm-5.1
    MAX_CTX=196000
    ;;
  dsv32)
    export MODEL_PATH=/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2/snapshots/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6
    MAIN_MODEL_KIND=dsv32
    MAIN_SERVED_MODEL=deepseek-v3.2
    MAX_CTX=160000
    ;;
  *)
    echo "Unknown MODEL_TAG: $MODEL_TAG" >&2
    exit 2
    ;;
esac

case "$SYS_TAG" in
  base_dp8)
    HISPARSE_ENV="MAIN_D_HISPARSE=0"
    ;;
  hisparse_dp8)
    HISPARSE_ENV="MAIN_D_HISPARSE=1 MAIN_D_HISPARSE_GIB=64"
    ;;
  *)
    echo "Unknown SYS_TAG: $SYS_TAG" >&2
    exit 2
    ;;
esac

export DATASET_DIR="${DATASET_DIR:-/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740}"
export AIPERF_DATASET_MMAP_BASE_PATH=/dockerdata/ukv3m/agentx_repro/aiperf_mmap_cache
export AGX_STORE_DEVICES="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
export AGX_STORE_PAIR_POOLS=all
export AGX_STORE_SHARD_POOL="600 GB"

# Both P and D use BLHNC (strict 1-bit parity between Base DP8 and HiSparse DP8)
export MAIN_P_EXTRA_ENV="VLLM_KV_CACHE_LAYOUT=BLHNC"
export MAIN_D_EXTRA_ENV="VLLM_KV_CACHE_LAYOUT=BLHNC"
export MAIN_P_ATTN_CFG='{"sparse_mla_prefill_workspace_factor":2}'

DATASET_OVERRIDE="DATASET_DIR=$DATASET_DIR"
if [[ -n "${AGX_DATASET_SHA256:-}" ]]; then
  DATASET_OVERRIDE="$DATASET_OVERRIDE AGX_DATASET_SHA256=$AGX_DATASET_SHA256"
fi

export UKV_OVERRIDE_ENV="UKV_STACK=main \
$DATASET_OVERRIDE \
MODEL_PATH=$MODEL_PATH \
MAIN_MODEL_KIND=$MAIN_MODEL_KIND \
MAIN_SERVED_MODEL=$MAIN_SERVED_MODEL \
AGX_MAX_CONTEXT_LENGTH=$MAX_CTX \
AGX_GRACE=$GRACE \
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
MAIN_D_CG_SIZES=[2,4,6,8,10,12,16,20,24,28,32,40,48,64,96,128] \
MAIN_D_WATERMARK=0.05 \
MAIN_D_STORE_ROLE=none \
MAIN_SPEC_METHOD=mtp \
MAIN_SPEC_K=1 \
MAIN_SPEC_DRAFT_SAMPLE=probabilistic \
MAIN_MAX_BATCHED_TOKENS=4096 \
MAIN_D_MAX_BATCHED_TOKENS=2048 \
MAIN_RETENTION=none \
MAIN_RETENTION_CLI=0 \
AGX_STORE_POOL=2400GB \
STORE_LEASE_TTL=60000 \
AGX_BURST_PHASE_STARTS=1 \
STORE_DROP_CACHES=1 \
$HISPARSE_ENV"

export RUN_LAYOUT=A4dp8d
export RUN_LABEL="$LABEL"

QA_HOOK="\"\$VLLM_PYTHON\" - <<'PY'
import json, os, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
proxy = os.environ['PROXY_URL']
model = os.environ['MAIN_SERVED_MODEL']
for p in (0, 1):
    for d in (0, 1):
        req = urllib.request.Request(
            f'{proxy}/v1/chat/completions',
            data=json.dumps({
                'model': model,
                'messages': [{'role': 'user', 'content': 'Compute 19 * 27. Reply with just the number.'}],
                'max_tokens': 256,
                'temperature': 0.0,
            }).encode(),
            headers={'Content-Type': 'application/json', 'X-PD-Route': f'{p}:0,{d}'},
        )
        with opener.open(req, timeout=300) as resp:
            out = json.loads(resp.read().decode())
        msg = out['choices'][0]['message']
        txt = (msg.get('content') or '') + (msg.get('reasoning') or '') + (msg.get('reasoning_content') or '')
        assert '513' in txt, f'QA failed on route {p}:0,{d}: {txt!r}'
        print(f'QA route P{p}:0 -> D{d} PASS (513)')
PY"

HOOKS=("$QA_HOOK")
if [[ "$WITH_SMOKE3M" == 1 ]]; then
  HOOKS+=("mkdir -p \"\$CASE_DIR/p0\" && CASE_DIR=\"\$CASE_DIR/p0\" SMOKE_ROUTE=0:0,0 MAIN_SERVED_MODEL=$MAIN_SERVED_MODEL \"\$VLLM_PYTHON\" $SC/smoke_3m.py")
fi

exec bash "$SC/run_group.sh" "$HOST_GROUP" "$RUN_DIR" "$CASE_SPEC" -- "${HOOKS[@]}"
