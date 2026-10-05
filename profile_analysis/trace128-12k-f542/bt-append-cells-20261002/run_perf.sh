#!/usr/bin/env bash
# Trace run (10000:5120:128, torch profiler) then TPOT run (0:4480:128), each
# with a concurrency sampler; same configuration as the plan4-20261002 runs.
set -uo pipefail
cd /dockerdata/vllm-unified-memory-pool
D=/tmp/bt-append-cells-20261002
while [ ! -f $D/acc.done ]; do sleep 10; done
for run in trace tpot; do
  for _ in $(seq 120); do
    held=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${held:-0}" -le 5000 ] && break
    sleep 5
  done
  mkdir -p $D/$run
  if [ $run = trace ]; then
    extra=(UKV_EDGE_BENCH_PLAN=10000:5120:128 UKV_EDGE_TORCH_PROFILE=1
           BENCH_PROFILE_WAIT_ITERS=6 BENCH_PROFILE_WARMUP_ITERS=2
           BENCH_PROFILE_ACTIVE_ITERS=4 BENCH_PROFILE_IGNORE_FRONTEND=true)
  else
    extra=(UKV_EDGE_BENCH_PLAN=0:4480:128 UKV_EDGE_TORCH_PROFILE=0)
  fi
  env NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 .venv/bin/python profile_analysis/trace128-12k-f542/scripts/poll30_inflight_tpot.py --url http://127.0.0.1:8200/metrics --output $D/$run/inflight_samples.tsv --done-file $D/$run/bench.json --interval-ms 100 --max-seconds 1500 > $D/$run-sampler.log 2>&1 &
  sampler=$!
  env CUDA_DEVICE_MAX_CONNECTIONS=32 UKV_EDGE_OUTPUT_DIR=$D/$run UKV_EDGE_NSYS=0 \
    UKV_EDGE_EXTENSION_LIB=/tmp/trace128-12k-f542-analysis/prepare-results-20261002/build-lib \
    UKV_EDGE_MPS_PIPE=$D/private-mps/pipe UKV_EDGE_MPS_LOG=$D/private-mps/log \
    UNIFIED_KV_ADMISSION_PLAN_THREADS=4 UNIFIED_KV_ADMISSION_TRACE=1 \
    UNIFIED_KV_WRITEBACK_HIGH_PRIORITY=1 UNIFIED_KV_WRITEBACK_POLL_FLOOR_US=30 \
    UKV_EDGE_DECODE_EXTRA_ARGS='--compilation-config {"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128],"max_cudagraph_capture_size":128,"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
    BENCH_THINK=1 TRACE_BATCH_TAG=1 "${extra[@]}" \
    bash profile_analysis/trace128-12k-f542/scripts/run_edge_real_validation.sh > $D/$run-runner.log 2>&1
  echo $? > $D/$run.exit
  wait $sampler
  echo $? > $D/$run-sampler.exit
done
echo done > $D/perf.done
