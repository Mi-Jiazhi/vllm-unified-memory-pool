#!/usr/bin/env bash
# §9.15 smoke for the handoff export (PLAN_store_export_at_handoff.md §7.1).
# S5a/S5b: gate with a 3 s injected put delay, and the negative control with
# the gate off; S3: producer pool pressure (concurrency load at 38000 blocks)
# with the switch off / on; S4: tail fork; S6: siblings; S2: multiturn; S7:
# abort, restore timeout, failed handoff puts. Usage: queue_ho.sh [NAME ...]
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019
APC="$HERE/../apc_restore_20261018"
cd "$HERE"

wait_free() {
  for _ in $(seq 90); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
      | awk '{s+=$1} END{print s}')
    [[ "$used" -lt 4000 ]] && break
    sleep 2
  done
  sleep 10
}

# run NAME DRIVER HANDOFF VAR=val...: conserve, APC, restore and store on.
run() {
  local name=$1 driver=$2 handoff=$3
  shift 3
  wait_free
  rm -rf "$name"
  mkdir -p "$name"
  echo "$(date -Is) start $name"
  UKV_DRIVER="$driver" bash run_pd.sh "$name" 1 1 0 1 1 UKV_STORE_FRESH=1 \
    "UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=$handoff" "$@" > "$name/wrapper.log" 2>&1
  echo "$(date -Is) end $name exit=$?"
}

SHA=(UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1)
GATE_LOAD=(UKV_EXPORT_LENGTHS=44000 "UKV_EXPORT_PHASES=miss reset store"
  UKV_EXPORT_MAX_TOKENS=512 UKV_INJECT_HANDOFF_PUT_DELAY_MS=3000)
PRESSURE=(UKV_P_BLOCKS=38000
  "UKV_CC_SCENARIOS=distinct:16:8000 multiturn:8:12000 abort:8:12000")

CASES=("$@")
[[ ${#CASES[@]} -eq 0 ]] && CASES=(HO_S5a HO_S5b HO_S3_0 HO_S3_1 HO_S4_0 HO_S4_1
  HO_S6_0 HO_S6_1 HO_S2 HO_S7a HO_S7b HO_S7c)

for case in "${CASES[@]}"; do
    case "$case" in
      HO_S5a) run "$case" "$HERE/export_driver.py" 1 "UKV_MC_SHA=$HERE/$case/sha" \
        "${SHA[@]}" "${GATE_LOAD[@]}" ;;
      HO_S5b) run "$case" "$HERE/export_driver.py" 1 "UKV_MC_SHA=$HERE/$case/sha" \
        "${SHA[@]}" "${GATE_LOAD[@]}" UKV_INJECT_HANDOFF_GATE_OFF=1 ;;
      HO_S3_0) run "$case" "$APC/concurrency_driver.py" 0 "${PRESSURE[@]}" ;;
      HO_S3_1) run "$case" "$APC/concurrency_driver.py" 1 "${PRESSURE[@]}" ;;
      HO_S4_0) run "$case" "$HERE/tailfork_driver.py" 0 ;;
      HO_S4_1) run "$case" "$HERE/tailfork_driver.py" 1 ;;
      HO_S6_0) run "$case" "$HERE/siblings_driver.py" 0 ;;
      HO_S6_1) run "$case" "$HERE/siblings_driver.py" 1 ;;
      HO_S2) run "$case" "$HERE/multiturn_driver.py" 1 UKV_MT_RESET=1 \
        "UKV_MC_SHA=$HERE/$case/sha" ;;
      HO_S7a) run "$case" "$APC/concurrency_driver.py" 1 UKV_GATE_TRACE=1 \
        "UKV_CC_SCENARIOS=abort:8:12000 distinct:4:12000" ;;
      HO_S7b) run "$case" "$HERE/export_driver.py" 1 \
        UNIFIED_KV_APC_RESTORE_TIMEOUT_S=0.5 "UKV_EXPORT_PHASES=miss reset store" ;;
      # Idle restores take ~0.07 s, so 0.5 s never fails one.
      HO_S7b2) run "$case" "$HERE/export_driver.py" 1 \
        UNIFIED_KV_APC_RESTORE_TIMEOUT_S=0.01 "UKV_EXPORT_PHASES=miss reset store" ;;
      HO_S7c) run "$case" "$HERE/export_driver.py" 1 UKV_INJECT_PUT_FAIL=handoff \
        "UKV_MC_SHA=$HERE/$case/sha" "${SHA[@]}" "UKV_EXPORT_PHASES=miss reset store" ;;
      *) echo "unknown case $case" ;;
    esac
done
echo "$(date -Is) queue done"
