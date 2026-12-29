#!/usr/bin/env bash
# Effective writeback poll floor with UNIFIED_KV_WRITEBACK_POLL_FLOOR_US unset:
# a short decode-heavy run with the wait trace on, which prints floor_us once
# every 500 non-trivial waits per phase.
set -uo pipefail
cd /dockerdata/vllm-unified-memory-pool
D=/tmp/defaults-verify-20261003
unset CUDA_DEVICE_MAX_CONNECTIONS UNIFIED_KV_ADMISSION_PLAN_THREADS \
  UNIFIED_KV_WRITEBACK_HIGH_PRIORITY UNIFIED_KV_WRITEBACK_POLL_FLOOR_US \
  UKV_EDGE_EXTENSION_LIB
env UKV_EDGE_PRIVATE_MPS_ROOT=$D/private-mps \
  bash profile_analysis/trace128-12k-f542/scripts/start_private_mps.sh
sleep 2
env UKV_EDGE_OUTPUT_DIR=$D/floor UKV_EDGE_NSYS=0 UKV_EDGE_TORCH_PROFILE=0 \
  UKV_EDGE_BENCH_PLAN=0:512:16 \
  UKV_EDGE_MPS_PIPE=$D/private-mps/pipe UKV_EDGE_MPS_LOG=$D/private-mps/log \
  UNIFIED_KV_WRITEBACK_WAIT_TRACE=1 \
  UKV_EDGE_DECODE_EXTRA_ARGS='--compilation-config {"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128],"max_cudagraph_capture_size":128,"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  bash profile_analysis/trace128-12k-f542/scripts/run_edge_real_validation.sh \
  > $D/floor-runner.log 2>&1
echo $? > $D/floor.exit
printf 'quit\n' | env CUDA_MPS_PIPE_DIRECTORY=$D/private-mps/pipe \
  CUDA_MPS_LOG_DIRECTORY=$D/private-mps/log nvidia-cuda-mps-control
echo done > $D/floor.done
