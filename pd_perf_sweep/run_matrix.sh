#!/usr/bin/env bash
# Run a list of sweep configurations back to back.
#
#   run_matrix.sh MODEL:CFG[:BATCH,BATCH,...] [...]
#
# CFG selects Unified KV and the decode kernel set:
#   base0 / ukv0  default kernels
#   base1 / ukv1  tuned MoE Triton configs (PERF_TUNED_DIR)
#   base2 / ukv2  tuned MoE Triton configs + DeepGEMM dense FP8 block GEMMs
# Letters after the digit of a ukv* config add Unified KV features:
#   c  pool conservation on both roles (UNIFIED_KV_CONSERVE_POOL=1), with the
#      writeback capacity in PERF_WRITEBACK_ENV
#   h  worker-side hot page replacement on decode (UNIFIED_KV_EVICTION_POLICY=hot)
# An explicit batch list is added to an existing run directory.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNS="${PERF_RUNS_DIR:-/dockerdata/perf_sweep/runs}"
TUNED="${PERF_TUNED_DIR:-/dockerdata/perf_sweep/tuned_moe/final}"
# One descriptor slot per partial layer (DeepSeek V3.2 has 61).
WRITEBACK_ENV="${PERF_WRITEBACK_ENV:-UNIFIED_KV_WRITEBACK_DESCRIPTOR_SLOTS=64 UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=64 UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=4096}"

reset_gpus() {
  pkill -f "vllm.entrypoints.cli.main serve" 2>/dev/null
  pkill -f toy_proxy_server.py 2>/dev/null
  sleep 10
  pkill -9 -f "vllm.entrypoints.cli.main serve" 2>/dev/null
  pkill -9 -f "VLLM::" 2>/dev/null
  if pgrep -f nvidia-cuda-mps-control >/dev/null; then
    echo quit | CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps/pipe nvidia-cuda-mps-control
    sleep 3
  fi
  pkill -9 -f nvidia-cuda-mps-server 2>/dev/null
  sleep 5
}

for item in "$@"; do
  IFS=: read -r model cfg batches <<<"$item"
  out="$RUNS/${model}_${cfg}"
  env_args=(PERF_MODEL="$model" PERF_OUT="$out")
  case "$cfg" in
    base*) env_args+=(PERF_UKV=0) ;;
    ukv*) env_args+=(PERF_UKV=1) ;;
  esac
  kernels="${cfg//[!0-9]/}"
  features="${cfg##*[0-9]}"
  decode_env=""
  case "$kernels" in
    1) decode_env="VLLM_TUNED_CONFIG_FOLDER=$TUNED" ;;
    2) decode_env="VLLM_TUNED_CONFIG_FOLDER=$TUNED VLLM_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=full" ;;
  esac
  if [[ "$features" == *h* ]]; then
    decode_env+=" UNIFIED_KV_EVICTION_POLICY=hot"
  fi
  if [[ -n "$decode_env" ]]; then
    env_args+=(PERF_DECODE_ENV="${decode_env# }")
  fi
  if [[ "$features" == *c* ]]; then
    # shellcheck disable=SC2206
    env_args+=(UNIFIED_KV_CONSERVE_POOL=1 $WRITEBACK_ENV)
  else
    env_args+=(UNIFIED_KV_CONSERVE_POOL=0)
  fi
  reset_gpus
  if [[ -n "$batches" ]]; then
    env_args+=(PERF_BATCH_SIZES="${batches//,/ }")
  else
    rm -rf "$out"
  fi
  mkdir -p "$out"
  echo "=== $(date +%T) $item -> $out"
  env "${env_args[@]}" "$REPO_ROOT/pd_perf_sweep/run_pd_perf.sh" >>"$out/run.log" 2>&1
  echo "=== $(date +%T) $item exit $?"
done
reset_gpus
echo MATRIX_DONE
