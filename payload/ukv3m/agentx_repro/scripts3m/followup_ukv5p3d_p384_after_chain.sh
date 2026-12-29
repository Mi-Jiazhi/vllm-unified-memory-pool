#!/usr/bin/env bash
set -uo pipefail
AGX=/dockerdata/ukv3m/agentx_repro
HOSTS="28.12.27.89 28.12.130.156 28.12.25.24 28.12.131.237 28.12.131.123 28.12.24.176 28.12.129.138 28.12.26.16"
CHAIN_STATUS=/dockerdata/ukv3m/agentx_repro/runs4p4d/chain_p384_ukv5p3d_and_base4p4d_20261116.status
UKV_RETRY_TAG=ukvhg15_nixlspec_r2_5p3d_p384

log() {
  echo "$(date -Is) $*" | tee -a "$CHAIN_STATUS"
}

log "[Follow-up] Waiting for PID 940540 (4P4D Baseline P384) to finish..."
while kill -0 940540 2>/dev/null; do
  sleep 20
done
sleep 5

log "[Follow-up] Cleaning cluster before 5P3D UKV P384 ($UKV_RETRY_TAG)..."
for h in $HOSTS; do
  ssh -p 36022 -o BatchMode=yes -o StrictHostKeyChecking=no root@"$h" "
    pkill -f \"mooncake_client|mooncake_master\" 2>/dev/null || true
    sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
  " &
done
wait

for attempt in $(seq 1 36); do
  busy=0
  for h in $HOSTS; do
    max_used=$(ssh -p 36022 -o BatchMode=yes -o StrictHostKeyChecking=no root@"$h" \
      "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -nr | head -n1")
    if [[ -z "$max_used" ]] || (( max_used >= 2048 )); then
      busy=1
      break
    fi
  done
  (( busy == 0 )) && break
  log "[Follow-up] Waiting for GPUs to clear ($attempt/36)..."
  sleep 10
done

log "[Follow-up] Starting 5P3D UKV P384: TAG=$UKV_RETRY_TAG"
PARALLEL=384 TAG="$UKV_RETRY_TAG" STORE_DROP_CACHES=1 \
  bash "$AGX/scripts3m/launch_5p3d_p320_p2imp_v3_nixlspec.sh"
rc=$?
log "[Follow-up] Finished 5P3D UKV P384: TAG=$UKV_RETRY_TAG exit=$rc"
exit $rc
