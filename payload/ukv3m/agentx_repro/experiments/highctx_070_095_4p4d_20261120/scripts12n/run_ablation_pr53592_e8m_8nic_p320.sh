#!/usr/bin/env bash
set -uo pipefail

AGX=/dockerdata/ukv3m/agentx_repro
HOSTS="28.12.27.89 28.12.130.156 28.12.25.24 28.12.131.237 28.12.131.123 28.12.24.176 28.12.129.138 28.12.26.16"
RUN_DIR="$AGX/runs12n/ablation_pr53592_e8m_8nic_p320_20261117"
mkdir -p "$RUN_DIR"

echo "$(date -Is) Cleaning all 8 GROUP_S nodes before ablation..."
for h in $HOSTS; do
  ssh -p 36022 -o BatchMode=yes -o StrictHostKeyChecking=no root@"$h" '
    /tmp/killvllm.sh >/dev/null 2>&1 || true
    pkill -f "mooncake_client|mooncake_master|mc_proxy|ukv_pair_proxy" 2>/dev/null || true
    sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
  ' &
done
wait
sleep 5

cd "$AGX"
export AGX_STORE_DEVICES="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
export AGX_STORE_PAIR_POOLS=1
export AGX_STORE_SHARD_POOL="450 GB"
export AGX_STORE_MC_DIR="/dockerdata/ukv3m/venv/lib/python3.12/site-packages/mooncake"

UKV_OVERRIDE_ENV="UKV_STACK=main MAIN_PD_TRANSPORT=nixl MAIN_EP=0 MAIN_P_GPU_MEM_UTIL=0.90 MAIN_D_GPU_MEM_UTIL=0.90 MAIN_RUNNER_V2=1 MAIN_SPEC_METHOD=mtp MAIN_SPEC_K=2 MAIN_P_MOE=humming MAIN_D_MOE=humming MAIN_P_W4A8=1 MAIN_D_W4A8=1 MAIN_D_MAX_BATCHED_TOKENS=2048 MAIN_RETENTION=2048 MAIN_RETENTION_CLI=1 MAIN_HUMMING_GEMM_TYPE=indexed MAIN_TREE=/dockerdata/.vllm_hisparse_pp_e8m MAIN_PYTHON=/dockerdata/.vllm_hisparse/bin/python MAIN_VLLM_PYTHON=/dockerdata/.vllm_hisparse/bin/python MAIN_HS_RUNTIME=/dockerdata/hisparse_run AGX_STORE_POOL=1800GB AGX_BURST_PHASE_STARTS=1 STORE_DROP_CACHES=1" \
  RUN_LAYOUT=E8m \
  RUN_LABEL=pr53592_nixl_4p4d_e8m_8nic \
  bash scripts12n/run_group.sh S "$RUN_DIR" 320:1800
rc=$?
echo "$(date -Is) Ablation E8m 8-NIC P320 finished exit=$rc"

if [[ $rc -eq 0 ]]; then
  cd "$AGX/scripts12n"
  /dockerdata/ukv3m/venv/bin/python analyze_12n.py --skip-seconds 900 --output "$RUN_DIR/summary_skip900.json" "$RUN_DIR/pr53592_nixl_4p4d_e8m_8nic_p320" || true
  /dockerdata/ukv3m/venv/bin/python analyze_12n.py --skip-seconds 300 --output "$RUN_DIR/summary_skip300.json" "$RUN_DIR/pr53592_nixl_4p4d_e8m_8nic_p320" || true
  /dockerdata/ukv3m/venv/bin/python analyze_12n.py --skip-seconds 0   --output "$RUN_DIR/summary_skip0.json"   "$RUN_DIR/pr53592_nixl_4p4d_e8m_8nic_p320" || true
  /dockerdata/ukv3m/venv/bin/python "$AGX/scripts3m/analyze_gate2_matrix.py" "$RUN_DIR/pr53592_nixl_4p4d_e8m_8nic_p320" > "$RUN_DIR/matrix_summary.json" || true
fi
exit $rc
