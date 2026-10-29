#!/usr/bin/env bash
# One P/D accuracy run for the producer C4A permutation A/B.
# Usage: run_ab.sh <name> <permute 0|1> [extra env assignments...]
set -uo pipefail
NAME="$1"; PERMUTE="$2"; shift 2
# Only the settings below and the explicit assignments may reach the engines.
for var in $(compgen -e | grep -E '^(UNIFIED_KV|DSV4_REGRESSION|UKV_)'); do unset "$var"; done
ROOT=/dockerdata/vllm-unified-memory-pool
OUT="$ROOT/pd_dsv4_run/c4aperm_20261017/$NAME"
mkdir -p "$OUT"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export NIXL_BACKEND=UCX
export UCX_NET_DEVICES="${UCX_NET_DEVICES_OVERRIDE:-bond1}"
export HF_HOME=/dockerdata/.cache/huggingface
export UNIFIED_KV_PD_MAX_MODEL_LEN="${UNIFIED_KV_PD_MAX_MODEL_LEN:-49152}"
export UNIFIED_KV_PD_DRIVER=/tmp/c4aperm/ab_dump_driver.py
export DSV4_REGRESSION_SAMPLE_IDS="${DSV4_REGRESSION_SAMPLE_IDS:-66f41348821e116aacb30c89,66f9625fbb02136c067c5456,6703933bbb02136c067ccd78,66f3b843821e116aacb2e692,66f7a96cbb02136c067c3255,66ed0cb0821e116aacb1e6c1}"
export UKV_AB_OUT="$OUT/outputs.jsonl"
export UNIFIED_KV_PRODUCER_C4A_PERMUTE="$PERMUTE"
export UNIFIED_KV_PERMUTE_LOG_INTERVAL=1
export UNIFIED_KV_PD_PREFILL_LOG="$OUT/prefill.log"
export UNIFIED_KV_PD_DECODE_LOG="$OUT/decode.log"
export UNIFIED_KV_PD_PROXY_LOG="$OUT/proxy.log"
for assignment in "$@"; do export "$assignment"; done
rm -f "$UKV_AB_OUT"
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
env | grep -E '^(UNIFIED_KV|DSV4|UCX|NIXL)' | sort > "$OUT/env.txt"
start=$SECONDS
timeout "${RUN_TIMEOUT:-5400}" bash pd_dsv4_run/run_unified_kv_pd_longbench.sh --mode pd > "$OUT/run.log" 2>&1
rc=$?
echo "exit=$rc elapsed=$((SECONDS - start))s" | tee -a "$OUT/run.log"
exit $rc
