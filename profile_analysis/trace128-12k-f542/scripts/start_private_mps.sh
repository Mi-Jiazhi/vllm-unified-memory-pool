#!/usr/bin/env bash
set -euo pipefail

MPS_ROOT="${UKV_EDGE_PRIVATE_MPS_ROOT:-/tmp/trace128-12k-f542-analysis/private-mps-20260930}"
mkdir -p "$MPS_ROOT/pipe" "$MPS_ROOT/log"

env CUDA_MPS_PIPE_DIRECTORY="$MPS_ROOT/pipe" \
  CUDA_MPS_LOG_DIRECTORY="$MPS_ROOT/log" \
  nvidia-cuda-mps-control -d
