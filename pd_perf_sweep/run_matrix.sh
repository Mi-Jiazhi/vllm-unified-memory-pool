#!/usr/bin/env bash
# Run a list of sweep configurations back to back.
#
#   run_matrix.sh MODEL:CFG[:BATCH,BATCH,...] [...]
#
# CFG selects Unified KV and the decode kernel set:
#   base0 / ukv0  default kernels
#   base1 / ukv1  tuned MoE Triton configs (PERF_TUNED_DIR)
#   base2 / ukv2  tuned MoE Triton configs + DeepGEMM dense FP8 block GEMMs
# An explicit batch list is added to an existing run directory.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNS="${PERF_RUNS_DIR:-/dockerdata/perf_sweep/runs}"
TUNED="${PERF_TUNED_DIR:-/dockerdata/perf_sweep/tuned_moe/final}"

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
  case "$cfg" in
    *1) env_args+=(PERF_DECODE_ENV="VLLM_TUNED_CONFIG_FOLDER=$TUNED") ;;
    *2) env_args+=(PERF_DECODE_ENV="VLLM_TUNED_CONFIG_FOLDER=$TUNED VLLM_USE_DEEP_GEMM=1 VLLM_DEEP_GEMM_WARMUP=full") ;;
  esac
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
