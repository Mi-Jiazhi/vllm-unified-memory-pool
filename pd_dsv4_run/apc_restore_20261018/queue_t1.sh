#!/usr/bin/env bash
# T1 accuracy matrix: each config launched twice, interleaved.
# name conserve apc permute restore [VAR=val...]
set -u
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261018
LOG="$HERE/queue_t1.log"
runs=(
  "C0a 0 1 0 0"
  "R1a 1 1 1 1 UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1"
  "R2a 1 1 0 1"
  "B0a 1 0 1 0"
  "C0b 0 1 0 0"
  "R1b 1 1 1 1"
  "R2b 1 1 0 1"
  "B0b 1 0 1 0"
)
for spec in "${runs[@]}"; do
  read -r -a args <<< "$spec"
  echo "$(date +%T) start ${args[*]}" >> "$LOG"
  bash "$HERE/run.sh" "${args[@]}" > /dev/null 2>&1
  echo "$(date +%T) ${args[0]} rc=$?" >> "$LOG"
  sleep 15
done
echo "$(date +%T) queue done" >> "$LOG"
