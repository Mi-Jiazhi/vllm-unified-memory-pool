#!/usr/bin/env bash
# One bs=128 P/D TPOT round (prefill GPUs 0-3, decode GPUs 4-7) with the engine
# configuration shared by every experiment in this directory.
#
# usage: run_round.sh OUT_DIR [KEY=VALUE ...]
#   HOOK=<dir>      prepend a sitecustomize hook directory to PYTHONPATH
#   EXT_LIB=<dir>   unified_kv_lru build directory (default: site-packages build)
#   MPS_ROOT=<dir>  private MPS root (default /tmp/ukv-host-idle-mps), started
#                   beforehand with ../scripts/start_private_mps.sh
# Any other KEY=VALUE is added to the engine environment and overrides the
# defaults below. Exits non-zero unless the round finished with a bench.json.
set -uo pipefail
REPO=/dockerdata/vllm-unified-memory-pool
cd "$REPO"

out=$1
shift
hook=
ext=
mps=/tmp/ukv-host-idle-mps
extra=()
for kv in "$@"; do
  case $kv in
    HOOK=*) hook=${kv#HOOK=} ;;
    EXT_LIB=*) ext=${kv#EXT_LIB=} ;;
    MPS_ROOT=*) mps=${kv#MPS_ROOT=} ;;
    *) extra+=("$kv") ;;
  esac
done
lib=$hook${hook:+${ext:+:}}$ext
[ -S "$mps/pipe/control" ] || { echo "no MPS control socket under $mps/pipe"; exit 1; }
mkdir -p "$out"

for _ in $(seq 180); do
  held=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ "${held:-999999}" -le 5000 ] && break
  sleep 5
done
[ "${held:-999999}" -le 5000 ] || { echo "GPUs never became idle"; exit 1; }

env PYTHONPATH=/dockerdata/.vllm/lib/python3.12/site-packages:/usr/local/lib/python3.12/dist-packages \
  CUDA_MPS_PIPE_DIRECTORY="$mps/pipe" CUDA_MPS_LOG_DIRECTORY="$mps/log" \
  timeout 120 .venv/bin/python -c "
import torch
for i in range(torch.cuda.device_count()):
    torch.ones(8, device=f'cuda:{i}').sum().item()
print('probe ok', torch.cuda.device_count())" || { echo "device probe failed"; exit 1; }

env NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 \
  .venv/bin/python profile_analysis/trace128-12k-f542/scripts/poll30_inflight_tpot.py \
  --url http://127.0.0.1:8200/metrics \
  --output "$out/inflight_samples.tsv" --done-file "$out/bench.json" \
  --interval-ms 100 --max-seconds 1500 > "$out/sampler.log" 2>&1 &
sampler=$!

env CUDA_DEVICE_MAX_CONNECTIONS=32 UKV_EDGE_OUTPUT_DIR="$out" \
  UKV_EDGE_NSYS=0 UKV_EDGE_TORCH_PROFILE=0 \
  UKV_EDGE_BENCH_PLAN=0:4480:128 \
  ${lib:+UKV_EDGE_EXTENSION_LIB=$lib} \
  UKV_EDGE_MPS_PIPE="$mps/pipe" UKV_EDGE_MPS_LOG="$mps/log" \
  UNIFIED_KV_ADMISSION_PLAN_THREADS=4 UNIFIED_KV_ADMISSION_TRACE=1 \
  UNIFIED_KV_WRITEBACK_HIGH_PRIORITY=1 UNIFIED_KV_WRITEBACK_POLL_FLOOR_US=30 \
  UKV_EDGE_DECODE_EXTRA_ARGS='--compilation-config {"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128],"max_cudagraph_capture_size":128,"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  BENCH_THINK=1 \
  "${extra[@]}" \
  bash profile_analysis/trace128-12k-f542/scripts/run_edge_real_validation.sh \
  > "$out/runner.log" 2>&1
rc=$?
echo "$rc" > "$out/exit"
wait "$sampler"
[ "$rc" = 0 ] && [ -s "$out/bench.json" ]
