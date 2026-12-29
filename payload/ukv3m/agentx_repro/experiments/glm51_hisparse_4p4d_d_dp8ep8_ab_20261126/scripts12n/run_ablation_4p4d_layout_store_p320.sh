#!/usr/bin/env bash
# 4P4D ablation (P320): decompose the PR #53592 Baseline -> UKV gap into
#   (a) parallelism layout  A8m (PP1 x TP8, P and D on separate hosts)
#                        vs E8m (PP2 x TP4, GPU 0-3 = P / GPU 4-7 = D per pair)
#   (b) Mooncake Store width 1 NIC x 1800 GB vs 8 NIC x 4 pools x 450 GB
# Native (non-UKV) engine on the hg15 tree with UNIFIED_KV=0: its NixlConnector
# and MooncakeStoreConnector are the only PP-capable pair on these hosts
# (PR #53592 pull path rejects PP>1 + hybrid KV, push path rejects PP>1 on D).
set -uo pipefail

AGX=/dockerdata/ukv3m/agentx_repro
HOSTS="28.12.27.89 28.12.130.156 28.12.25.24 28.12.131.237 28.12.131.123 28.12.24.176 28.12.129.138 28.12.26.16"
RUN_DIR="$AGX/runs12n/ablation_4p4d_layout_store_p320_20261117"
mkdir -p "$RUN_DIR"

clean_cluster() {
  echo "$(date -Is) [clean] cleaning all 8 GROUP_S nodes..."
  for h in $HOSTS; do
    ssh -p 36022 -o BatchMode=yes -o StrictHostKeyChecking=no root@"$h" "
      /tmp/killvllm.sh >/dev/null 2>&1 || true
      pkill -f \"mooncake_client|mooncake_master|mc_proxy|ukv_pair_proxy\" 2>/dev/null || true
      sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
    " &
  done
  wait
  sleep 5
}

# BASELINE_NIXL_SPEC-aligned knobs; hg15 tree runs the V1 runner (RUNNER_V2=0).
BASE_ENV="UKV_STACK=main \
MAIN_TREE=$AGX/trees/hg15 \
MAIN_TREE_EXT=$AGX/trees/hg15_ext \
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
MAIN_D_CG_MODE=FULL_AND_PIECEWISE \
MAIN_D_CG_SIZES=[3,6,12,24,36,48,72,96,120,144,168,192,240,288] \
MAIN_ESTIMATE_CUDAGRAPHS=0 \
MAIN_RETENTION=2048 \
AGX_STORE_POOL=1800GB \
AGX_BURST_PHASE_STARTS=1 \
STORE_DROP_CACHES=1"

# UNIFIED_KV=0: plain vLLM P/D on the hg15 tree (no conserve pool, no peer fetch).
export MAIN_EXTRA_ENV="UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0"
# 8-NIC Mooncake Store sharded over the four pair-A hosts, 4 x 450 GB = 1800 GB.
export AGX_STORE_DEVICES="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
export AGX_STORE_PAIR_POOLS=1
export AGX_STORE_SHARD_POOL="450 GB"

cd "$AGX"
for ARM in A8m E8m; do
  clean_cluster
  LABEL="hg15_nonukv_4p4d_${ARM}_8nic"
  echo "$(date -Is) === START $ARM ($LABEL) P320 ==="
  UKV_OVERRIDE_ENV="$BASE_ENV" RUN_LAYOUT="$ARM" RUN_LABEL="$LABEL" \
    bash scripts12n/run_group.sh S "$RUN_DIR" 320:1800
  echo "$(date -Is) === END $ARM exit=$? ==="
  /dockerdata/ukv3m/venv/bin/python "$AGX/scripts3m/analyze_gate2_matrix.py" \
    "$RUN_DIR/${LABEL}_p320" > "$RUN_DIR/matrix_${ARM}.json" 2>/dev/null || true
done

echo "$(date -Is) === ABLATION DONE ==="
