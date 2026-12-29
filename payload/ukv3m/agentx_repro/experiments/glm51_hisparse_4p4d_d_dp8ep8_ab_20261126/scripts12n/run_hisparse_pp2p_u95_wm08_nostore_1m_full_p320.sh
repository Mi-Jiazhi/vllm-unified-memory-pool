#!/usr/bin/env bash
set -uo pipefail

AGX=/dockerdata/ukv3m/agentx_repro
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
EXEC_ROOT=$(dirname "$SCRIPTS")
RUN_DIR="$AGX/runs12n/hisparse_pp2p_u95_wm08_nostore_1m_full_p320_20261120"
LABEL="B8p2_5p3d_hs_pp2p_u95_wm08_nostore_1m_full_nixl"
[[ ! -e "$RUN_DIR" ]] || { echo "run directory already exists: $RUN_DIR" >&2; exit 1; }

DATASET="$AGX/experiments/nonukv_e8m_1m_full_p320_20261118/dataset"
EXPECTED_SHA256=29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276
printf '%s  %s\n' "$EXPECTED_SHA256" "$DATASET/traces.jsonl" | sha256sum -c - || exit 1

BASE_ENV="UKV_STACK=main \
MAIN_TREE=$AGX/trees/hisparse_pp_pull \
MAIN_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_VLLM_PYTHON=/dockerdata/.vllm_hisparse/bin/python \
MAIN_HS_RUNTIME=/dockerdata/hisparse_run \
DATASET_DIR=$DATASET \
AGX_DATASET_SHA256=$EXPECTED_SHA256 \
AGX_DATASET_ENTRIES=393 \
MAIN_MAX_MODEL_LEN=1048576 \
MAIN_PD_TRANSPORT=nixl \
MAIN_EP=0 \
MAIN_RUNNER_V2=1 \
MAIN_P_GPU_MEM_UTIL=0.90 \
MAIN_D_GPU_MEM_UTIL=0.95 \
MAIN_D_HISPARSE=1 \
MAIN_D_HISPARSE_GIB=256 \
MAIN_D_WATERMARK=0.08 \
MAIN_D_STORE_ROLE=none \
MAIN_SPEC_METHOD=mtp \
MAIN_SPEC_K=2 \
MAIN_P_MOE=humming \
MAIN_D_MOE=humming \
MAIN_P_W4A8=1 \
MAIN_D_W4A8=1 \
MAIN_HUMMING_GEMM_TYPE=indexed \
MAIN_D_MAX_BATCHED_TOKENS=2048 \
MAIN_RETENTION=2048 \
MAIN_RETENTION_CLI=1 \
AGX_STORE_POOL=1800GB \
AGX_BURST_PHASE_STARTS=1 \
STORE_DROP_CACHES=1"

export AGX_STORE_DEVICES="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
export AGX_STORE_PAIR_POOLS=1
export AGX_STORE_SHARD_POOL="450 GB"

mkdir -p "$RUN_DIR"
cd "$AGX"
echo "$(date -Is) === START HiSparse ($LABEL) P320 1M ==="
UKV_OVERRIDE_ENV="$BASE_ENV" RUN_LAYOUT=B8p2 RUN_LABEL="$LABEL" \
  bash "$SCRIPTS/run_group.sh" S "$RUN_DIR" 320:1800
rc=$?
printf '%s\n' "$rc" > "$EXEC_ROOT/run.exit"
echo "$(date -Is) === END HiSparse ($LABEL) P320 1M exit=$rc ==="

PY="$AGX/aiperf-venv/bin/python"
AN="$SCRIPTS/analyze_12n.py"
if [[ -d "$RUN_DIR/${LABEL}_p320" ]]; then
  "$PY" "$AN" --skip-seconds 900 --output "$RUN_DIR/summary_${LABEL}_p320_skip900.json" "$RUN_DIR/${LABEL}_p320" || true
  "$PY" "$AN" --skip-seconds 300 --output "$RUN_DIR/summary_${LABEL}_p320_skip300.json" "$RUN_DIR/${LABEL}_p320" || true
  "$PY" "$AN" --skip-seconds 0   --output "$RUN_DIR/summary_${LABEL}_p320_skip0.json"   "$RUN_DIR/${LABEL}_p320" || true
  echo "$(date -Is) === ANALYZE DONE ==="
fi
exit "$rc"
