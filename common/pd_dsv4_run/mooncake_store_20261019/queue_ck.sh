#!/usr/bin/env bash
# §9.16 smoke for checkpoint step writes (PLAN_store_checkpoint_step_write.md
# §7.1). Every case runs the E1 configuration (handoff export, 2 trailing
# tails). CK_S1 / CK_S4 / CK_S6: HO_S1 / HO_S4_1 / HO_S6_1 with step writes
# on. CK_S8_<0|1>: mid-prompt fork, step writes off / on. CK_S9_<0|1>: the
# same with the producer pool shrunk and loaded between A and B (CK_S9b_*:
# heavier load).
# Usage: queue_ck.sh [NAME ...]
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019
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

# run NAME DRIVER STEP_WRITE VAR=val...: conserve, APC, restore, store and
# the handoff export on.
run() {
  local name=$1 driver=$2 step=$3
  shift 3
  wait_free
  rm -rf "$name"
  mkdir -p "$name"
  echo "$(date -Is) start $name"
  UKV_DRIVER="$driver" bash run_pd.sh "$name" 1 1 0 1 1 UKV_STORE_FRESH=1 \
    UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 \
    "UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE=$step" "$@" > "$name/wrapper.log" 2>&1
  echo "$(date -Is) end $name exit=$?"
}

SHA=(UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1)
MIDFORK=(UKV_MF_LENGTH=44000 UKV_MF_FORK=21000 UKV_MF_DOCS=2)
PRESSURE=(UKV_P_BLOCKS=38000 UKV_MF_FILL=16:12000)
# Fillers that decode longer hold their pages in the producer pool meanwhile.
HEAVY=(UKV_P_BLOCKS=38000 UKV_MF_FILL=28:12000:128 RUN_TIMEOUT=1800)

CASES=("$@")
[[ ${#CASES[@]} -eq 0 ]] && CASES=(CK_S8_1 CK_S8_0 CK_S9_1 CK_S9_0 CK_S1 CK_S4 CK_S6)

for case in "${CASES[@]}"; do
    # CK2_* / CKR_*: the same cases again (after a code change / the rebase),
    # in their own dirs.
    kind=${case/#CK2_/CK_}
    kind=${kind/#CKR_/CK_}
    case "$kind" in
      CK_S1) run "$case" "$HERE/export_driver.py" 1 "UKV_MC_SHA=$HERE/$case/sha" \
        "${SHA[@]}" ;;
      CK_S4) run "$case" "$HERE/tailfork_driver.py" 1 ;;
      CK_S6) run "$case" "$HERE/siblings_driver.py" 1 ;;
      CK_S8_0 | CK_S8_1) run "$case" "$HERE/midfork_driver.py" "${case##*_}" \
        "UKV_MC_SHA=$HERE/$case/sha" "${MIDFORK[@]}" ;;
      CK_S9_0 | CK_S9_1) run "$case" "$HERE/midfork_driver.py" "${case##*_}" \
        "UKV_MC_SHA=$HERE/$case/sha" "${MIDFORK[@]}" "${PRESSURE[@]}" ;;
      CK_S9b_0 | CK_S9b_1) run "$case" "$HERE/midfork_driver.py" "${case##*_}" \
        "UKV_MC_SHA=$HERE/$case/sha" "${MIDFORK[@]}" "${HEAVY[@]}" ;;
      *) echo "unknown case $case" ;;
    esac
done
echo "$(date -Is) queue done"
