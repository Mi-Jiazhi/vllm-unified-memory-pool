#!/usr/bin/env bash
set -euo pipefail

AGX=/dockerdata/ukv3m/agentx_repro
SCRIPTS=$AGX/scripts12n
ROOT=$AGX/runs12n/prof_p_3way_20261118
MODEL=/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1
MC_BIN=/dockerdata/ukv3m/venv/lib/python3.12/site-packages/mooncake
DEVS="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
SSH=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

for h in 28.12.27.89 28.12.25.24 28.12.131.237 28.12.131.123; do
  "${SSH[@]}" "root@$h" "
    /tmp/killvllm.sh >/dev/null 2>&1 || true
    killall -9 mooncake_client mooncake_master 2>/dev/null || true
    rm -rf $ROOT
    mkdir -p $ROOT/{hg15_tp8,hg15_pp2tp4,pr53592_tp8}/traces
  " &
done
wait
sleep 2

start_local_store() {
  local master_ip=$1
  local target_hosts=$2
  local log_dir=$3
  for th in $target_hosts; do
    "${SSH[@]}" "root@$th" "mkdir -p $log_dir && cat > /tmp/mooncake_12n.json <<JSON
{
  \"mode\": \"standalone-store\",
  \"metadata_server\": \"P2PHANDSHAKE\",
  \"master_server_address\": \"$master_ip:50051\",
  \"local_hostname\": \"$th\",
  \"global_segment_size\": 0,
  \"local_buffer_size\": \"2GB\",
  \"protocol\": \"rdma\",
  \"device_name\": \"$DEVS\",
  \"enable_offload\": false
}
JSON"
  done
  "${SSH[@]}" -n -f "root@$master_ip" "(setsid $MC_BIN/mooncake_master --rpc_address $master_ip --rpc_port 50051 >$log_dir/master.log 2>&1 < /dev/null &)"
  sleep 2
  "${SSH[@]}" -n -f "root@$master_ip" "export MC_MAX_MR_SIZE=1073741824; (setsid $MC_BIN/mooncake_client --host $master_ip --port 50052 --master_server_address $master_ip:50051 --metadata_server P2PHANDSHAKE --protocol rdma --device_names $DEVS --global_segment_size \"64 GB\" >$log_dir/client.log 2>&1 < /dev/null &)"
}

start_local_store 28.12.27.89  "28.12.27.89"               "$ROOT/hg15_tp8/store"
start_local_store 28.12.25.24  "28.12.25.24 28.12.131.237" "$ROOT/hg15_pp2tp4/store"
start_local_store 28.12.131.123 "28.12.131.123"            "$ROOT/pr53592_tp8/store"

echo "Waiting for all 3 64GB 8-NIC Mooncake Stores to open :50052..."
for ip in 28.12.27.89 28.12.25.24 28.12.131.123; do
  for _ in $(seq 180); do
    (exec 3<>"/dev/tcp/$ip/50052") 2>/dev/null && break
    sleep 1
  done
  (exec 3<>"/dev/tcp/$ip/50052") 2>/dev/null || { echo "Store on $ip failed"; exit 1; }
  echo "Store up on $ip:50052"
done

COMMON_HG15="export MODEL_PATH=$MODEL HF_HOME=/dockerdata/.cache/huggingface HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 AGX_ROOT=$AGX MAIN_PD_TRANSPORT=nixl MAIN_EP=0 MAIN_P_GPU_MEM_UTIL=0.90 MAIN_RUNNER_V2=0 MAIN_SPEC_METHOD=mtp MAIN_SPEC_K=2 MAIN_P_MOE=humming MAIN_P_W4A8=1 MAIN_HUMMING_GEMM_TYPE=indexed MAIN_MAX_BATCHED_TOKENS=8192 MAIN_RETENTION=2048 MAIN_TREE=$AGX/trees/hg15 MAIN_TREE_EXT=$AGX/trees/hg15_ext MAIN_PYTHON=/dockerdata/ukv3m/venv/bin/python MAIN_EXTRA_ENV=\"UNIFIED_KV=0 UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0\""

# 1) hg15 Non-UKV PP1 x TP8 on 28.12.27.89
"${SSH[@]}" -n -f "root@28.12.27.89" "$COMMON_HG15 GROUP_HOSTS=28.12.27.89 INST_HOSTS=28.12.27.89 INST_NODE_RANK=0 INST_TP=8 INST_PP=1 INST_GPUS=0,1,2,3,4,5,6,7 INST_PORT=8100 INST_MASTER_PORT=29610 INST_SIDE_PORT=5559 INST_BOOTSTRAP_PORT=8998 MAIN_PROFILER_DIR=$ROOT/hg15_tp8/traces; (setsid bash $SCRIPTS/start_main.sh prefill >$ROOT/hg15_tp8/p0.log 2>&1 < /dev/null &)"

# 2) hg15 Non-UKV PP2 x TP4 on 28.12.25.24 + 28.12.131.237 (GPUs 0-3)
"${SSH[@]}" -n -f "root@28.12.25.24" "$COMMON_HG15 GROUP_HOSTS=\"28.12.25.24 28.12.131.237\" INST_HOSTS=\"28.12.25.24 28.12.131.237\" INST_NODE_RANK=0 INST_TP=4 INST_PP=2 INST_GPUS=0,1,2,3 INST_PORT=8100 INST_MASTER_PORT=29610 INST_SIDE_PORT=5559 INST_BOOTSTRAP_PORT=8998 MAIN_PROFILER_DIR=$ROOT/hg15_pp2tp4/traces; (setsid bash $SCRIPTS/start_main.sh prefill >$ROOT/hg15_pp2tp4/p0_r0.log 2>&1 < /dev/null &)"
"${SSH[@]}" -n -f "root@28.12.131.237" "$COMMON_HG15 GROUP_HOSTS=\"28.12.25.24 28.12.131.237\" INST_HOSTS=\"28.12.25.24 28.12.131.237\" INST_NODE_RANK=1 INST_TP=4 INST_PP=2 INST_GPUS=0,1,2,3 INST_PORT=8100 INST_MASTER_PORT=29610 INST_SIDE_PORT=5559 INST_BOOTSTRAP_PORT=8998 MAIN_PROFILER_DIR=$ROOT/hg15_pp2tp4/traces; (setsid bash $SCRIPTS/start_main.sh prefill >$ROOT/hg15_pp2tp4/p0_r1.log 2>&1 < /dev/null &)"

# 3) PR #53592 PP1 x TP8 on 28.12.131.123
COMMON_PR="export MODEL_PATH=$MODEL HF_HOME=/dockerdata/.cache/huggingface HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 AGX_ROOT=$AGX MAIN_PD_TRANSPORT=nixl MAIN_EP=0 MAIN_P_GPU_MEM_UTIL=0.90 MAIN_RUNNER_V2=1 MAIN_SPEC_METHOD=mtp MAIN_SPEC_K=2 MAIN_P_MOE=humming MAIN_P_W4A8=1 MAIN_HUMMING_GEMM_TYPE=indexed MAIN_MAX_BATCHED_TOKENS=8192 MAIN_RETENTION=2048 MAIN_RETENTION_CLI=1 MAIN_TREE=/dockerdata/.vllm_hisparse/lib/python3.12/site-packages MAIN_PYTHON=/dockerdata/.vllm_hisparse/bin/python MAIN_HS_RUNTIME=/dockerdata/hisparse_run"
"${SSH[@]}" -n -f "root@28.12.131.123" "$COMMON_PR GROUP_HOSTS=28.12.131.123 INST_HOSTS=28.12.131.123 INST_NODE_RANK=0 INST_TP=8 INST_PP=1 INST_GPUS=0,1,2,3,4,5,6,7 INST_PORT=8100 INST_MASTER_PORT=29610 INST_SIDE_PORT=5559 INST_BOOTSTRAP_PORT=8998 MAIN_PROFILER_DIR=$ROOT/pr53592_tp8/traces; (setsid bash $SCRIPTS/start_main.sh prefill >$ROOT/pr53592_tp8/p0.log 2>&1 < /dev/null &)"

echo "Launched all 3 Prefill servers!"
