#!/usr/bin/env bash
# usage: run_topk_record.sh OUT_DIR [NREQ=20]
# Runs NREQ requests (same prompts/settings as the bs=128 round) and records each
# request's first 50 decode steps' CSA top-k indices and remote-page mask on every
# decode rank.
set -uo pipefail
cd /dockerdata/vllm-unified-memory-pool
E=profile_analysis/trace128-12k-f542/host-idle-gc-20261005
o=$1
n=${2:-20}
mkdir -p "$o"
rm -f "$o/ARM"
# Arm only once the measured bench starts, so the bs=16 warmup is skipped.
( until grep -qa "max_tokens=4480 bs=$n ===" "$o/runner.log" 2>/dev/null; do sleep 1; done; touch "$o/ARM" ) &
watcher=$!
bash $E/run_round.sh $o HOOK=$PWD/$E/gc_ab_hook UKV_GC_AB=1 UKV_GC_NO_FULL=1 \
  EXT_LIB=/tmp/ukv-wb/build-lib \
  UKV_EDGE_BENCH_PLAN=0:4480:$n \
  UNIFIED_KV_TOPK_RECORD_DIR=$o/topk UNIFIED_KV_TOPK_RECORD_ARM_FILE=$o/ARM \
  UNIFIED_KV_TOPK_RECORD_STEPS=50 UNIFIED_KV_TOPK_RECORD_NREQ=$n
echo "exit $?" > "$o/status"
kill $watcher 2>/dev/null
