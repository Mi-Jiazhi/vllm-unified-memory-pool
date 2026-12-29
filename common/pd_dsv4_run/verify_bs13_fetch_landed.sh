#!/usr/bin/env bash
# Exact-output verification at the batch sizes the fixture was recorded at.
#
# The baseline fixture is a bs=1 recording. At bs=32 the same prompt at
# different batch positions produces different FlashMLA split-K / MoE
# reduction orders, so 16 identical prompts in one batch legitimately
# disagree on argmax-tie tokens — the exact-match criterion does not hold
# there (confirmed by a control run with the change disabled diverging the
# same way). bs=1 and bs=3 are the sizes with a real pass criterion.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT="${OUT:-pd_dsv4_run/verify_bs13_fetchlanded_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
echo "$OUT" > /tmp/ukv_bs13_out
echo "output dir: $OUT"

UNIFIED_KV_PD_BATCH_SIZES="${UNIFIED_KV_PD_BATCH_SIZES:-1 3}" \
UNIFIED_KV_PD_DECODE_LOG="$REPO_ROOT/$OUT/decode.log" \
UNIFIED_KV_PD_PREFILL_LOG="$REPO_ROOT/$OUT/prefill.log" \
UNIFIED_KV_PD_PROXY_LOG="$REPO_ROOT/$OUT/proxy.log" \
  bash pd_dsv4_run/run_unified_kv_pd_longbench.sh --mode pd
