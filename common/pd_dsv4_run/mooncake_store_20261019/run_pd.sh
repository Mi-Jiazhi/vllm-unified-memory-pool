#!/usr/bin/env bash
# One Unified KV P/D launch, optionally exporting finalized producer prefixes
# to a Mooncake store. Usage:
#   run_pd.sh <name> <conserve 0|1> <apc 0|1> <permute 0|1> <restore 0|1> \
#             <store 0|1> [VAR=val...]
# store=1: P runs MultiConnector[NixlConnector, MooncakeStoreConnector with
# save_on_finalize] and both engines get UNIFIED_KV_STORE_EXPORT=1; the store
# (master + pool owner) is started if absent, or restarted with UKV_STORE_FRESH=1.
# The driver defaults to export_driver.py; override with UKV_DRIVER=<path>.
set -uo pipefail
NAME="$1"; CONSERVE="$2"; APC="$3"; PERMUTE="$4"; RESTORE="$5"; STORE="$6"
shift 6
DRIVER="${UKV_DRIVER:-}"
for var in $(compgen -e | grep -E '^(UNIFIED_KV|DSV4_REGRESSION|UKV_)'); do unset "$var"; done
ROOT=/dockerdata/vllm-unified-memory-pool
HERE="$ROOT/pd_dsv4_run/mooncake_store_20261019"
OUT="$HERE/$NAME"
mkdir -p "$OUT"
cd "$ROOT"
export PYTHONPATH="$HERE/hooks:$ROOT"
export PYTHONHASHSEED=0
export NIXL_BACKEND=UCX
export UCX_NET_DEVICES="${UCX_NET_DEVICES_OVERRIDE:-bond1}"
export HF_HOME=/dockerdata/.cache/huggingface
export UNIFIED_KV_PD_MAX_MODEL_LEN=49152
export UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL=0.78
export UNIFIED_KV_PD_DRIVER="${DRIVER:-$HERE/export_driver.py}"
export UNIFIED_KV_CONSERVE_POOL="$CONSERVE"
if [[ "$APC" == "1" ]]; then
  export UNIFIED_KV_PD_PREFILL_EXTRA_ARGS="--enable-prefix-caching"
  export UNIFIED_KV_PRODUCER_APC=1
fi
export UNIFIED_KV_APC_RESTORE="$RESTORE"
export UNIFIED_KV_PRODUCER_C4A_PERMUTE="$PERMUTE"
for var in UKV_EXPORT_OUT UKV_ACC_OUT UKV_CC_OUT UKV_PERF_OUT UKV_PR_OUT UKV_MT_OUT \
  UKV_TF_OUT UKV_SIB_OUT UKV_MF_OUT; do
  export "$var=$OUT/outputs.jsonl"
done
export UNIFIED_KV_PD_PREFILL_LOG="$OUT/prefill.log"
export UNIFIED_KV_PD_DECODE_LOG="$OUT/decode.log"
export UNIFIED_KV_PD_PROXY_LOG="$OUT/proxy.log"
for assignment in "$@"; do export "$assignment"; done
if [[ "$STORE" == "1" ]]; then
  # P builds generated / repaired prefixes in its restores; D keeps the
  # window tails of the latest generated boundary and offers extra pages.
  export UNIFIED_KV_STORE_EXPORT="${UNIFIED_KV_STORE_EXPORT:-1}"
  export MOONCAKE_CONFIG_PATH="${MOONCAKE_CONFIG_PATH:-$HERE/mooncake_rdma.json}"
  export UNIFIED_KV_PD_PREFILL_KV_TRANSFER_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_producer"},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"save_on_finalize":true,"lookup_rpc_port":11}}]}}'
  # The store outlives launches; UKV_STORE_FRESH=1 starts this run empty.
  if [[ "${UKV_STORE_FRESH:-0}" == "1" ]] || ! (exec 3<>/dev/tcp/127.0.0.1/50052) 2>/dev/null; then
    bash "$HERE/master.sh" "$OUT/store" "64 GB" rdma || exit 1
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
mkdir -p $MPS_PIPE $MPS_LOG
env CUDA_MPS_PIPE_DIRECTORY=$MPS_PIPE CUDA_MPS_LOG_DIRECTORY=$MPS_LOG \
  nvidia-cuda-mps-control -d
sleep 2
env | grep -E '^(UNIFIED_KV|UKV|UCX|NIXL|MOONCAKE|PYTHONHASHSEED)' | sort > "$OUT/env.txt"
start=$SECONDS
timeout "${RUN_TIMEOUT:-5400}" bash pd_dsv4_run/run_unified_kv_pd_longbench.sh > "$OUT/run.log" 2>&1
rc=$?
echo "exit=$rc elapsed=$((SECONDS - start))s" | tee -a "$OUT/run.log"
exit $rc
