#!/usr/bin/env bash
# bs=32 exact-output verification for the fetch-landed admission ordering.
#
# Runs the LongBench-v2 P/D regression at batch size 32 (the fixture's samples
# repeated to fill one batch) and compares prompt tokens, output token ids,
# output text, and finish reason against the recorded baseline.
#
# Uses run_unified_kv_pd_longbench.sh rather than run_unified_kv_pd_profile_decode.sh:
# only the former passes --hf-overrides '{"expert_dtype":"fp8"}', without which
# this checkpoint misroutes its FP8 experts to the mxfp4 triton kernel and the
# engine refuses to start.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT="${OUT:-pd_dsv4_run/verify_bs32_fetchlanded_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
echo "$OUT" > /tmp/ukv_bs32_verify_out
echo "output dir: $OUT"

UNIFIED_KV_PD_BATCH_SIZES="${UNIFIED_KV_PD_BATCH_SIZES:-32}" \
UNIFIED_KV_PD_DECODE_LOG="$REPO_ROOT/$OUT/decode.log" \
UNIFIED_KV_PD_PREFILL_LOG="$REPO_ROOT/$OUT/prefill.log" \
UNIFIED_KV_PD_PROXY_LOG="$REPO_ROOT/$OUT/proxy.log" \
  bash pd_dsv4_run/run_unified_kv_pd_longbench.sh --mode pd
