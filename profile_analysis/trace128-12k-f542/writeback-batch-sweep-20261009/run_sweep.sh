#!/usr/bin/env bash
# usage: run_sweep.sh OUT_ROOT N [N...]   one bs=128 P/D round per writeback batch size N
set -uo pipefail
cd /dockerdata/vllm-unified-memory-pool
E=profile_analysis/trace128-12k-f542/host-idle-gc-20261005
root=$1; shift
for n in "$@"; do
  o=$root/wb$n
  bash $E/run_round.sh $o HOOK=$PWD/$E/gc_ab_hook UKV_GC_AB=1 UKV_GC_NO_FULL=1 \
    EXT_LIB=/tmp/ukv-wb/build-lib \
    UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC=$n \
    UNIFIED_KV_WRITEBACK_SCRATCH_PAGES=$((24 * n)) \
    UNIFIED_KV_MISS_RATE_DIR=$o/miss-rate UNIFIED_KV_MISS_RATE_STEPS=${STEPS:-200} UNIFIED_KV_MISS_RATE_DEBUG=${DEBUG:-} \
    > $root/wb$n.driver.log 2>&1
  echo "wb$n exit $?" >> $root/sweep.status
done
