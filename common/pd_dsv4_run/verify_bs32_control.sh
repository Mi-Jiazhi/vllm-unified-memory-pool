#!/usr/bin/env bash
# Control for verify_bs32_fetch_landed.sh: identical run with the fetch-landed
# admission ordering disabled, so the admission copies order behind the
# consuming attention exactly as before the change.
#
# If this control shows the same divergence, the bs=32 mismatch is pre-existing
# engine nondeterminism, not a regression from the ordering change.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT="${OUT:-pd_dsv4_run/verify_bs32_control_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
echo "$OUT" > /tmp/ukv_bs32_control_out
echo "output dir: $OUT"

UNIFIED_KV_ADMISSION_FETCH_LANDED=0 \
UNIFIED_KV_PD_BATCH_SIZES="${UNIFIED_KV_PD_BATCH_SIZES:-32}" \
UNIFIED_KV_PD_DECODE_LOG="$REPO_ROOT/$OUT/decode.log" \
UNIFIED_KV_PD_PREFILL_LOG="$REPO_ROOT/$OUT/prefill.log" \
UNIFIED_KV_PD_PROXY_LOG="$REPO_ROOT/$OUT/proxy.log" \
  bash pd_dsv4_run/run_unified_kv_pd_longbench.sh --mode pd
