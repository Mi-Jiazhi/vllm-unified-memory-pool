#!/usr/bin/env bash
# E8m arm rerun: PP2 x TP4 co-located (GPU 0-3 = P, GPU 4-7 = D per host pair),
# hg15 tree with UNIFIED_KV=0, NIXL pull + 8-NIC Mooncake Store (4 x 450 GB).
# D adds the PP decode cadence the V1 runner requires to pass MTP drafts
# between pipeline stages (exactly what the UKV stack sets on its own D).
set -uo pipefail

AGX=/dockerdata/ukv3m/agentx_repro
HOSTS="28.12.27.89 28.12.130.156 28.12.25.24 28.12.131.237 28.12.131.123 28.12.24.176 28.12.129.138 28.12.26.16"
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
EXEC_ROOT=$(dirname "$SCRIPTS")
RUN_DIR="$AGX/runs12n/nonukv_e8m_1m_full_wm08_graphfix_p320_20261118"
LABEL="hg15_graphfix_nonukv_4p4d_E8m_8nic_1m_full_wm08"
[[ ! -e "$RUN_DIR" ]] || { echo "run directory already exists: $RUN_DIR" >&2; exit 1; }
DATASET="$EXEC_ROOT/dataset"
EXPECTED_SHA256=29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276
printf '%s  %s\n' "$EXPECTED_SHA256" "$DATASET/traces.jsonl" | sha256sum -c - || exit 1
GRAPH_SHA256=$(sha256sum "$EXEC_ROOT/layout_graph.py" | cut -d ' ' -f1)
printf '%s  %s\n' "$GRAPH_SHA256" "$EXEC_ROOT/tree/vllm/compilation/layout_graph.py" | sha256sum -c - || exit 1

BASE_ENV="UKV_STACK=main \
MAIN_TREE=$EXEC_ROOT/tree \
AGX_GRAPH_POOL_FIX_SHA256=$GRAPH_SHA256 \
MAIN_TREE_EXT=$AGX/trees/hg15_ext \
MAIN_PYTHON=$EXEC_ROOT/server/.venv/bin/python \
MAIN_VLLM_PYTHON=$EXEC_ROOT/server/.venv/bin/python \
CLIENT_PY=$EXEC_ROOT/client/.venv/bin/python \
DATASET_DIR=$DATASET \
AGX_DATASET_SHA256=$EXPECTED_SHA256 \
AGX_DATASET_REVISION=23f152f6f0f9399a85901b89a6458def0ef16729 \
AGX_DATASET_ENTRIES=393 \
MAIN_MAX_MODEL_LEN=1048576 \
MAIN_PD_TRANSPORT=nixl \
MAIN_EP=0 \
MAIN_P_GPU_MEM_UTIL=0.90 \
MAIN_D_GPU_MEM_UTIL=0.90 \
MAIN_D_WATERMARK=0.08 \
MAIN_RUNNER_V2=0 \
MAIN_SPEC_METHOD=mtp \
MAIN_SPEC_K=2 \
MAIN_P_MOE=humming \
MAIN_D_MOE=humming \
MAIN_P_W4A8=1 \
MAIN_D_W4A8=1 \
MAIN_HUMMING_GEMM_TYPE=indexed \
MAIN_D_MAX_BATCHED_TOKENS=2048 \
MAIN_D_CG_MODE=FULL_AND_PIECEWISE \
MAIN_D_CG_SIZES=[3,6,12,24,36,48,72,96,120,144,168,192,240,288] \
MAIN_ESTIMATE_CUDAGRAPHS=0 \
MAIN_RETENTION=2048 \
AGX_STORE_POOL=1800GB \
AGX_BURST_PHASE_STARTS=1 \
STORE_DROP_CACHES=1"

export MAIN_EXTRA_ENV="UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0 VLLM_DISABLE_LAYOUT_GRAPH=0"
export MAIN_D_EXTRA_ENV="VLLM_V1_PP_DECODE_CADENCE=1 VLLM_PP_ASYNC_METADATA=1"
export AGX_STORE_DEVICES="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
export AGX_STORE_PAIR_POOLS=1
export AGX_STORE_SHARD_POOL="450 GB"

cd "$AGX"
echo "$(date -Is) === START E8m rerun ($LABEL) P320 ==="
UKV_OVERRIDE_ENV="$BASE_ENV" RUN_LAYOUT=E8m RUN_LABEL="$LABEL" \
  bash "$SCRIPTS/run_group.sh" S "$RUN_DIR" 320:1800
rc=$?
printf '%s\n' "$rc" > "$EXEC_ROOT/run.exit"
echo "$(date -Is) === END E8m rerun exit=$rc ==="

if [[ $rc == 0 ]]; then
  "$EXEC_ROOT/server/.venv/bin/python" "$SCRIPTS/analyze_gate2_matrix.py" \
    "$RUN_DIR/${LABEL}_p320" \
    "$AGX/runs12n/nonukv_e8m_1m_full_wm08_graphfix_p256_20261118/${LABEL}_p256" \
    "$AGX/runs12n/nonukv_e8m_1m_full_p320_20261118/hg15_nonukv_4p4d_E8m_8nic_1m_full_p320" \
    > "$RUN_DIR/matrix_E8m_1m_graphfix_wm08_p320_vs_p256_and_original_p320.json" 2> "$RUN_DIR/analysis.log"
  printf '%s\n' "$?" > "$RUN_DIR/analysis.exit"
fi
exit "$rc"
