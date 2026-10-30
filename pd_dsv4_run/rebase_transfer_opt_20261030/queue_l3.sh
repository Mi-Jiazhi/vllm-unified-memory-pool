#!/usr/bin/env bash
# Single-host end-to-end checks of PLAN_rebase_transfer_opt.md §3.C L3 on the
# working tree (ukv/rebased, rebuilt extensions), DeepSeek V4 Flash, P and D
# TP4+EP on one 8 x H20 host. Usage: queue_l3.sh CASE...
#   L3_1        default config (no STAGING_ADDRESSING / EVICTION_POLICY):
#               M2_pp1 of unified_kv_pp_20261027 on the new tree
#   L3_2tok     LongBench v2 bs1 + bs8, 64 tokens, fault check, auto (token)
#   L3_2page    the same, UNIFIED_KV_STAGING_ADDRESSING=page
#   L3_3        producer prefix-cache restore (R2 of apc_restore_20261017)
#   L3_5        partial last prompt page (TAILW of mooncake_store_20261019)
#   L3_8        PP2 x TP2 (M2_pp2 of unified_kv_pp_20261027)
set -uo pipefail
ROOT=/dockerdata/vllm-unified-memory-pool
HERE=$ROOT/pd_dsv4_run/rebase_transfer_opt_20261030
SP=$ROOT/pd_dsv4_run/unified_kv_pp_20261027
APC=$ROOT/pd_dsv4_run/apc_restore_20261018
MS=$ROOT/pd_dsv4_run/mooncake_store_20261019

wait_free() {
  for _ in $(seq 180); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
      | awk '{s+=$1} END{print s}')
    [[ "$used" -lt 4000 ]] && ! pgrep -f 'vllm.entrypoint[s]|vllm serv[e]' >/dev/null && break
    sleep 10
  done
  sleep 10
}

PP1=(UKV_P_PP=1 UKV_P_TP=4 UKV_D_PP=1 UKV_D_TP=4)
PP2=(UKV_P_PP=2 UKV_P_TP=2 UKV_D_PP=2 UKV_D_TP=2)
COMMON=(UKV_MAX_NUM_SEQS=128 UKV_D_CAPTURE=128)
PERF=(UKV_DRIVER=$MS/combo_driver.py
  "UKV_COMBO_DRIVERS=$APC/accuracy_driver.py $APC/perf_driver.py"
  "UKV_ACC_LENGTHS=12000 32000 44000" UKV_ACC_MAX_TOKENS=128
  "UKV_PERF_WORKLOADS=single:4:1:16000:1 distinct:32:1:16000:16"
  UKV_PERF_MAX_TOKENS=256)
LB=(UKV_DRIVER=$HERE/lb_driver.py "UKV_LB_BATCH_SIZES=1 8"
  DSV4_REGRESSION_MAX_TOKENS=64 UNIFIED_KV_DEBUG_CHECK_FAULT=1)
DEBUG_ID=(UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP=1 UNIFIED_KV_WARM_RELEASE_TRACE=1)

pp_case() {  # pp_case <name> <case.sh args...>: outputs in unified_kv_pp_20261027/runs
  local name=$1
  shift
  wait_free
  rm -rf "$SP/runs/$name"
  mkdir -p "$SP/runs/$name"
  echo "$(date -Is) start $name"
  (cd "$SP" && bash case.sh "$name" "$@" > "runs/$name.wrapper.log" 2>&1)
  echo "$(date -Is) end $name exit=$?"
}

for c in "$@"; do
  case "$c" in
    L3_1) pp_case "$c" 1 1 1 1 0 "${COMMON[@]}" "${PP1[@]}" "${PERF[@]}" \
      "UKV_PERF_OUT=$SP/runs/$c/perf.jsonl" ;;
    # Records the bs8 decode steps for bench_peer_fetch_rows.py --verify.
    L3_2tok) pp_case "$c" 1 1 1 1 0 "${COMMON[@]}" "${PP1[@]}" "${LB[@]}" \
      "UNIFIED_KV_MISS_RECORD_DIR=$SP/runs/$c/miss_record" \
      UNIFIED_KV_MISS_RECORD_MIN_BS=8 UNIFIED_KV_MISS_RECORD_STEPS=24 ;;
    L3_2page) pp_case "$c" 1 1 1 1 0 "${COMMON[@]}" "${PP1[@]}" "${LB[@]}" \
      UNIFIED_KV_STAGING_ADDRESSING=page ;;
    L3_3)
      wait_free
      echo "$(date -Is) start $c"
      bash "$ROOT/pd_dsv4_run/apc_restore_20261017/run_restore.sh" "$c" 0 1 \
        UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1 > /dev/null 2>&1
      echo "$(date -Is) end $c exit=$?" ;;
    L3_5)
      wait_free
      mkdir -p "$MS/$c"
      echo "$(date -Is) start $c"
      (cd "$MS" && UKV_DRIVER="$APC/accuracy_driver.py" bash run_pd.sh "$c" 1 1 1 1 0 \
        UNIFIED_KV_MISS_TRACE_STEADY=1 "UNIFIED_KV_MISS_TRACE_STEPS=*" \
        UNIFIED_KV_MISS_TRACE_LAYERS=2,16,42 UNIFIED_KV_MISS_TRACE_MIN_BS=1 \
        "UNIFIED_KV_MISS_TRACE_FILE=$MS/$c/miss_trace.jsonl" UKV_TAIL_TRACE=1 \
        > "$MS/$c/wrapper.log" 2>&1)
      echo "$(date -Is) end $c exit=$?" ;;
    L3_8) pp_case "$c" 1 1 1 1 0 "${COMMON[@]}" "${PP2[@]}" "${DEBUG_ID[@]}" \
      "${PERF[@]}" "UKV_PERF_OUT=$SP/runs/$c/perf.jsonl" ;;
    *) echo "unknown case $c" ;;
  esac
done
echo "$(date -Is) queue done"
