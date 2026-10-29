#!/usr/bin/env bash
# One TTFT/TPOT bench run for the producer C4A permutation A/B.
# Usage: run_bench.sh <name> <permute 0|1> [extra env assignments...]
set -uo pipefail
NAME="$1"; PERMUTE="$2"; shift 2
for var in $(compgen -e | grep -E '^(UNIFIED_KV|BENCH_|UKV_)'); do unset "$var"; done
ROOT=/dockerdata/vllm-unified-memory-pool
OUT="$ROOT/pd_dsv4_run/c4aperm_20261017/bench/$NAME"
mkdir -p "$OUT"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export NIXL_BACKEND=UCX
export UCX_NET_DEVICES=bond1
export HF_HOME=/dockerdata/.cache/huggingface
export UKV_MODE=unified
export BENCH_MAX_MODEL_LEN=49152
export BENCH_REQUIRE_HANDOFF=1
export BENCH_PROFILE_STEPS=0
export BENCH_PLAN="${BENCH_PLAN_OVERRIDE:-12000:512:1 12000:512:4 12000:512:16 32000:512:1 32000:512:4 32000:512:16 44000:512:1 44000:512:4}"
export BENCH_OUTPUT_FILE="$OUT/bench.json"
export BENCH_LOG_DIR="$OUT"
export UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL=0.78
export UNIFIED_KV_PRODUCER_C4A_PERMUTE="$PERMUTE"
for assignment in "$@"; do export "$assignment"; done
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
env | grep -E '^(UNIFIED_KV|BENCH|UKV|UCX|NIXL)' | sort > "$OUT/env.txt"
start=$SECONDS
timeout "${RUN_TIMEOUT:-5400}" bash pd_dsv4_run/bench_pd_ttft_tpot.sh > "$OUT/run.log" 2>&1
rc=$?
echo "exit=$rc elapsed=$((SECONDS - start))s" | tee -a "$OUT/run.log"
exit $rc
