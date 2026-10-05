#!/usr/bin/env bash
# Default-configuration check after making the plan4 settings the defaults:
# no CUDA_DEVICE_MAX_CONNECTIONS / plan threads / writeback priority / poll
# floor variables and no extension override, so every one must come from code.
#   1. 0:4480:128 TPOT run (same workload as the plan4 and block-table runs).
#   2. bs=4 LongBench exact-match gate, with the wait trace on to print the
#      effective poll floor.
set -uo pipefail
cd /dockerdata/vllm-unified-memory-pool
D=/tmp/defaults-verify-20261003
APP=/dockerdata/vllm-unified-memory-pool:/dockerdata/.vllm/lib/python3.12/site-packages:/usr/local/lib/python3.12/dist-packages:/usr/local/lib/python3.12/dist-packages/nvidia_cutlass_dsl/python_packages
CAPTURE='--compilation-config {"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128],"max_cudagraph_capture_size":128,"cudagraph_mode":"FULL_AND_PIECEWISE"}'
unset CUDA_DEVICE_MAX_CONNECTIONS UNIFIED_KV_ADMISSION_PLAN_THREADS \
  UNIFIED_KV_WRITEBACK_HIGH_PRIORITY UNIFIED_KV_WRITEBACK_POLL_FLOOR_US \
  UKV_EDGE_EXTENSION_LIB

mps_bounce() {
  printf 'quit\n' | env CUDA_MPS_PIPE_DIRECTORY=$D/private-mps/pipe \
    CUDA_MPS_LOG_DIRECTORY=$D/private-mps/log nvidia-cuda-mps-control
  sleep 4
  env UKV_EDGE_PRIVATE_MPS_ROOT=$D/private-mps \
    bash profile_analysis/trace128-12k-f542/scripts/start_private_mps.sh
  sleep 2
}

record_connections() {
  # Children of the API server inherit what env_override set at import time.
  seen=" "
  for _ in $(seq 60); do
    for pid in $(pgrep -f "VLLM::EngineCore|VLLM::Worker" || true); do
      case "$seen" in *" $pid "*) continue ;; esac
      seen="$seen$pid "
      echo "pid=$pid $(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | cut -c1-40)" \
        "$(tr '\0' '\n' < /proc/$pid/environ 2>/dev/null \
          | grep -E '^(CUDA_DEVICE_MAX_CONNECTIONS|UNIFIED_KV|CUDA_VISIBLE_DEVICES)=' \
          | tr '\n' ' ')"
    done
    sleep 10
  done
}

mps_bounce
mkdir -p $D/tpot
env NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 .venv/bin/python \
  profile_analysis/trace128-12k-f542/scripts/poll30_inflight_tpot.py --url http://127.0.0.1:8200/metrics \
  --output $D/tpot/inflight_samples.tsv --done-file $D/tpot/bench.json \
  --interval-ms 100 --max-seconds 1500 > $D/tpot-sampler.log 2>&1 &
sampler=$!
record_connections > $D/tpot-connections.txt 2>&1 &
env UKV_EDGE_OUTPUT_DIR=$D/tpot UKV_EDGE_NSYS=0 UKV_EDGE_TORCH_PROFILE=0 \
  UKV_EDGE_BENCH_PLAN=0:4480:128 \
  UKV_EDGE_MPS_PIPE=$D/private-mps/pipe UKV_EDGE_MPS_LOG=$D/private-mps/log \
  UNIFIED_KV_ADMISSION_TRACE=1 UKV_EDGE_DECODE_EXTRA_ARGS="$CAPTURE" \
  BENCH_THINK=1 TRACE_BATCH_TAG=1 \
  bash profile_analysis/trace128-12k-f542/scripts/run_edge_real_validation.sh \
  > $D/tpot-runner.log 2>&1
echo $? > $D/tpot.exit
wait $sampler
echo $? > $D/tpot-sampler.exit
wait

for _ in $(seq 120); do
  held=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ "${held:-0}" -le 5000 ] && break
  sleep 5
done
mps_bounce
env -u CUDA_MPS_PIPE_DIRECTORY -u CUDA_MPS_LOG_DIRECTORY .venv/bin/python \
  profile_analysis/trace128-12k-f542/scripts/run_accuracy.py defaults-b4 4 \
  PYTHONPATH=$APP \
  CUDA_MPS_PIPE_DIRECTORY=$D/private-mps/pipe CUDA_MPS_LOG_DIRECTORY=$D/private-mps/log \
  UNIFIED_KV_PD_MPS_PIPE_DIRECTORY=$D/private-mps/pipe \
  UNIFIED_KV_PD_MPS_LOG_DIRECTORY=$D/private-mps/log \
  UNIFIED_KV_WRITEBACK_WAIT_TRACE=1 UNIFIED_KV_PD_DECODE_EXTRA_ARGS="$CAPTURE" \
  > $D/acc-b4.console 2>&1
echo $? > $D/acc-b4.exit

printf 'quit\n' | env CUDA_MPS_PIPE_DIRECTORY=$D/private-mps/pipe \
  CUDA_MPS_LOG_DIRECTORY=$D/private-mps/log nvidia-cuda-mps-control
echo done > $D/defaults.done
