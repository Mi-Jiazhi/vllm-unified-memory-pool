#!/usr/bin/env bash
# bs=1 control arm (whole-row append commits via control_hook) then a bs=1
# treatment repeat, both on the private MPS with the plan4 capture config.
set -uo pipefail
cd /dockerdata/vllm-unified-memory-pool
mps_bounce() {
  printf 'quit\n' | env CUDA_MPS_PIPE_DIRECTORY=/tmp/bt-append-cells-20261002/private-mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/bt-append-cells-20261002/private-mps/log nvidia-cuda-mps-control
  sleep 4
  env UKV_EDGE_PRIVATE_MPS_ROOT=/tmp/bt-append-cells-20261002/private-mps bash profile_analysis/trace128-12k-f542/scripts/start_private_mps.sh
  sleep 2
}
for arm in ctrl treat; do
  for _ in $(seq 60); do
    held=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${held:-0}" -le 5000 ] && break
    sleep 5
  done
  mps_bounce
  if [ $arm = ctrl ]; then
    path=(PYTHONPATH=/dockerdata/vllm-unified-memory-pool/profile_analysis/trace128-12k-f542/bt-append-cells-20261002/control_hook:/tmp/trace128-12k-f542-analysis/prepare-results-20261002/build-lib:/dockerdata/vllm-unified-memory-pool:/dockerdata/.vllm/lib/python3.12/site-packages:/usr/local/lib/python3.12/dist-packages:/usr/local/lib/python3.12/dist-packages/nvidia_cutlass_dsl/python_packages BT_APPEND_ROW_COPY=1)
  else
    path=(PYTHONPATH=/tmp/trace128-12k-f542-analysis/prepare-results-20261002/build-lib:/dockerdata/vllm-unified-memory-pool:/dockerdata/.vllm/lib/python3.12/site-packages:/usr/local/lib/python3.12/dist-packages:/usr/local/lib/python3.12/dist-packages/nvidia_cutlass_dsl/python_packages)
  fi
  env -u CUDA_MPS_PIPE_DIRECTORY -u CUDA_MPS_LOG_DIRECTORY .venv/bin/python profile_analysis/trace128-12k-f542/scripts/run_accuracy.py btcells3-$arm-b1 1 \
    "${path[@]}" \
    CUDA_MPS_PIPE_DIRECTORY=/tmp/bt-append-cells-20261002/private-mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/bt-append-cells-20261002/private-mps/log \
    UNIFIED_KV_PD_MPS_PIPE_DIRECTORY=/tmp/bt-append-cells-20261002/private-mps/pipe UNIFIED_KV_PD_MPS_LOG_DIRECTORY=/tmp/bt-append-cells-20261002/private-mps/log \
    CUDA_DEVICE_MAX_CONNECTIONS=32 UNIFIED_KV_ADMISSION_PLAN_THREADS=4 \
    UNIFIED_KV_WRITEBACK_HIGH_PRIORITY=1 UNIFIED_KV_WRITEBACK_POLL_FLOOR_US=30 \
    UNIFIED_KV_PD_DECODE_EXTRA_ARGS='--compilation-config {"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128],"max_cudagraph_capture_size":128,"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
    > /tmp/bt-append-cells-20261002/acc4-$arm-b1.console 2>&1
  echo $? > /tmp/bt-append-cells-20261002/acc4-$arm-b1.exit
done
echo done > /tmp/bt-append-cells-20261002/acc4.done
