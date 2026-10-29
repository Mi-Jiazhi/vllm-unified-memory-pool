#!/usr/bin/env bash
# One P/D case for the pipeline-parallel plan. Usage:
#   case.sh <name> <ukv 0|1> <conserve 0|1> <apc 0|1> <restore 0|1> <store 0|1> \
#           [VAR=val...]
# Mirrors mooncake_store_20261019/run_pd.sh (C4A permutation off), launching
# run_pd_pp.sh; outputs go to runs/<name>/. Pass UKV_TREE=... to load a frozen
# tree, UKV_P_PP=2 UKV_P_TP=2 UKV_D_PP=2 UKV_D_TP=2 for PP2 x TP2, and
# UKV_DRIVER=<path> for the driver (default: accuracy_driver.py).
set -uo pipefail
NAME="$1"; UKV="$2"; CONSERVE="$3"; APC="$4"; RESTORE="$5"; STORE="$6"
shift 6
DRIVER="${UKV_DRIVER:-}"
for var in $(compgen -e | grep -E '^(UNIFIED_KV|DSV4_REGRESSION|UKV_)'); do unset "$var"; done
ROOT=/dockerdata/vllm-unified-memory-pool
HERE="$ROOT/pd_dsv4_run/unified_kv_pp_20261027"
STORE_DIR="$ROOT/pd_dsv4_run/mooncake_store_20261019"
OUT="$HERE/runs/$NAME"
mkdir -p "$OUT"
export UKV_HOOKS="$STORE_DIR/hooks"
export PYTHONHASHSEED=0
export NIXL_BACKEND=UCX
export UCX_NET_DEVICES="${UCX_NET_DEVICES_OVERRIDE:-bond1}"
export HF_HOME=/dockerdata/.cache/huggingface
export UNIFIED_KV_PD_MAX_MODEL_LEN=49152
export UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL=0.78
export UNIFIED_KV_PD_DRIVER="${DRIVER:-$ROOT/pd_dsv4_run/apc_restore_20261018/accuracy_driver.py}"
export UKV_ENABLE="$UKV"
if [[ "$UKV" == "1" ]]; then
  export UNIFIED_KV_CONSERVE_POOL="$CONSERVE"
  export UNIFIED_KV_APC_RESTORE="$RESTORE"
  export UNIFIED_KV_PRODUCER_C4A_PERMUTE=0
fi
if [[ "$APC" == "1" ]]; then
  export UNIFIED_KV_PD_PREFILL_PREFIX_CACHING=1
  [[ "$UKV" == "1" ]] && export UNIFIED_KV_PRODUCER_APC=1
fi
for var in UKV_EXPORT_OUT UKV_ACC_OUT UKV_CC_OUT UKV_PERF_OUT UKV_PR_OUT UKV_MT_OUT \
  UKV_TF_OUT UKV_SIB_OUT UKV_MF_OUT; do
  export "$var=$OUT/outputs.jsonl"
done
export UNIFIED_KV_PD_PREFILL_LOG="$OUT/prefill.log"
export UNIFIED_KV_PD_DECODE_LOG="$OUT/decode.log"
export UNIFIED_KV_PD_PROXY_LOG="$OUT/proxy.log"
for assignment in "$@"; do export "$assignment"; done
if [[ -n "${UKV_DRIVER:-}" ]]; then
  export UNIFIED_KV_PD_DRIVER="$UKV_DRIVER"
fi
if [[ "$STORE" == "1" ]]; then
  export UNIFIED_KV_STORE_EXPORT="${UNIFIED_KV_STORE_EXPORT:-1}"
  export MOONCAKE_CONFIG_PATH="${MOONCAKE_CONFIG_PATH:-$STORE_DIR/mooncake_rdma.json}"
  export UNIFIED_KV_PD_PREFILL_KV_TRANSFER_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_producer"},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"save_on_finalize":true,"lookup_rpc_port":11}}]}}'
  # The store outlives launches; UKV_STORE_FRESH=1 starts this run empty.
  if [[ "${UKV_STORE_FRESH:-0}" == "1" ]] || ! (exec 3<>/dev/tcp/127.0.0.1/50052) 2>/dev/null; then
    bash "$STORE_DIR/master.sh" "$OUT/store" "${UKV_STORE_POOL:-64 GB}" rdma || exit 1
  fi
fi
if [[ -n "${UKV_P_BLOCKS:-}" ]]; then
  export UNIFIED_KV_PD_PREFILL_EXTRA_ARGS="${UNIFIED_KV_PD_PREFILL_EXTRA_ARGS:-} --num-gpu-blocks-override $UKV_P_BLOCKS"
fi
# A previous engine can leave MPS client contexts behind; bounce the daemon.
# The daemon must see every GPU: the launch script pins devices itself.
unset CUDA_VISIBLE_DEVICES
MPS_PIPE=/tmp/ukv-mps/pipe MPS_LOG=/tmp/ukv-mps/log
(echo quit | timeout 10 env CUDA_MPS_PIPE_DIRECTORY=$MPS_PIPE \
  CUDA_MPS_LOG_DIRECTORY=$MPS_LOG nvidia-cuda-mps-control >/dev/null 2>&1) || true
sleep 3
pkill -f nvidia-cuda-mps 2>/dev/null || true
sleep 2
rm -f $MPS_PIPE/control $MPS_PIPE/control_lock $MPS_PIPE/control_privileged
if [[ "$UKV" == "1" ]]; then
  mkdir -p $MPS_PIPE $MPS_LOG
  env CUDA_MPS_PIPE_DIRECTORY=$MPS_PIPE CUDA_MPS_LOG_DIRECTORY=$MPS_LOG \
    nvidia-cuda-mps-control -d
  sleep 2
fi
env | grep -E '^(UNIFIED_KV|UKV|UCX|NIXL|MOONCAKE|PYTHONHASHSEED|VLLM)' | sort > "$OUT/env.txt"
start=$SECONDS
timeout "${RUN_TIMEOUT:-5400}" bash "$HERE/run_pd_pp.sh" > "$OUT/run.log" 2>&1
rc=$?
echo "exit=$rc elapsed=$((SECONDS - start))s" | tee -a "$OUT/run.log"
exit $rc
