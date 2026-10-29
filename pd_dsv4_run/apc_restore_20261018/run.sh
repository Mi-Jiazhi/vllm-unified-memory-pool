#!/usr/bin/env bash
# One P/D launch for the restore accuracy/robustness checks.
# Usage: run.sh <name> <conserve 0|1> <apc 0|1> <permute 0|1> <restore 0|1> \
#          [VAR=val...]
# apc=1 enables --enable-prefix-caching and UNIFIED_KV_PRODUCER_APC on P.
# The driver defaults to accuracy_driver.py; override with UKV_DRIVER=<path>.
set -uo pipefail
NAME="$1"; CONSERVE="$2"; APC="$3"; PERMUTE="$4"; RESTORE="$5"; shift 5
DRIVER="${UKV_DRIVER:-}"
# Only the settings below and the explicit assignments may reach the engines.
for var in $(compgen -e | grep -E '^(UNIFIED_KV|DSV4_REGRESSION|UKV_)'); do unset "$var"; done
ROOT=/dockerdata/vllm-unified-memory-pool
HERE="$ROOT/pd_dsv4_run/apc_restore_20261018"
OUT="$HERE/$NAME"
mkdir -p "$OUT"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export NIXL_BACKEND=UCX
export UCX_NET_DEVICES="${UCX_NET_DEVICES_OVERRIDE:-bond1}"
export HF_HOME=/dockerdata/.cache/huggingface
export UNIFIED_KV_PD_MAX_MODEL_LEN=49152
export UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL=0.78
export UNIFIED_KV_PD_DRIVER="${DRIVER:-$HERE/accuracy_driver.py}"
export UNIFIED_KV_CONSERVE_POOL="$CONSERVE"
if [[ "$APC" == "1" ]]; then
  export UNIFIED_KV_PD_PREFILL_EXTRA_ARGS="--enable-prefix-caching"
  export UNIFIED_KV_PRODUCER_APC=1
fi
export UNIFIED_KV_APC_RESTORE="$RESTORE"
export UNIFIED_KV_PRODUCER_C4A_PERMUTE="$PERMUTE"
export UKV_ACC_OUT="$OUT/outputs.jsonl"
export UKV_RESTORE_OUT="$OUT/outputs.jsonl"
export UKV_CC_OUT="$OUT/outputs.jsonl"
export UKV_PERF_OUT="$OUT/outputs.jsonl"
export UKV_PR_OUT="$OUT/outputs.jsonl"
export UNIFIED_KV_PD_PREFILL_LOG="$OUT/prefill.log"
export UNIFIED_KV_PD_DECODE_LOG="$OUT/decode.log"
export UNIFIED_KV_PD_PROXY_LOG="$OUT/proxy.log"
for assignment in "$@"; do export "$assignment"; done
if [[ -n "${UKV_P_BLOCKS:-}" ]]; then
  export UNIFIED_KV_PD_PREFILL_EXTRA_ARGS="${UNIFIED_KV_PD_PREFILL_EXTRA_ARGS:-} --num-gpu-blocks-override $UKV_P_BLOCKS"
fi
# A previous engine can leave MPS client contexts behind; bounce the daemon.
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
env | grep -E '^(UNIFIED_KV|UKV|UCX|NIXL)' | sort > "$OUT/env.txt"
start=$SECONDS
timeout "${RUN_TIMEOUT:-5400}" bash pd_dsv4_run/run_unified_kv_pd_longbench.sh > "$OUT/run.log" 2>&1
rc=$?
echo "exit=$rc elapsed=$((SECONDS - start))s" | tee -a "$OUT/run.log"
exit $rc
