#!/usr/bin/env bash
# L3 #2 of PLAN_rebase_transfer_opt.md §3.C without the LongBench exact-match
# fixture (tests/models/deepseek_v4/fixtures/ is not in this repository):
# LongBench v2 prompts at bs1 (accuracy driver, 12K / 32K / 44K, top-5
# logprobs for TV) and bs8 (perf driver, 16 distinct 16K prompts, 8 clients),
# 64 tokens, every step's peer-fetch fault checked. Usage: queue_l3b.sh CASE...
#   L3_2tok2   staging addressing auto (token); records bs8 decode steps for
#              bench_peer_fetch_rows.py --verify
#   L3_2page2  UNIFIED_KV_STAGING_ADDRESSING=page
set -uo pipefail
ROOT=/dockerdata/vllm-unified-memory-pool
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
COMMON=(UKV_MAX_NUM_SEQS=128 UKV_D_CAPTURE=128)
LB=(UKV_DRIVER=$MS/combo_driver.py
  "UKV_COMBO_DRIVERS=$APC/accuracy_driver.py $APC/perf_driver.py"
  "UKV_ACC_LENGTHS=12000 32000 44000" UKV_ACC_MAX_TOKENS=64
  "UKV_PERF_WORKLOADS=distinct:16:1:16000:8" UKV_PERF_MAX_TOKENS=64
  UNIFIED_KV_DEBUG_CHECK_FAULT=1)

pp_case() {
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
    L3_2tok2) pp_case "$c" 1 1 1 1 0 "${COMMON[@]}" "${PP1[@]}" "${LB[@]}" \
      "UKV_PERF_OUT=$SP/runs/$c/perf.jsonl" \
      "UNIFIED_KV_MISS_RECORD_DIR=$SP/runs/$c/miss_record" \
      UNIFIED_KV_MISS_RECORD_MIN_BS=8 UNIFIED_KV_MISS_RECORD_STEPS=24 ;;
    L3_2page2) pp_case "$c" 1 1 1 1 0 "${COMMON[@]}" "${PP1[@]}" "${LB[@]}" \
      "UKV_PERF_OUT=$SP/runs/$c/perf.jsonl" UNIFIED_KV_STAGING_ADDRESSING=page ;;
    *) echo "unknown case $c" ;;
  esac
done
echo "$(date -Is) queue done"
