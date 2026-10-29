#!/usr/bin/env bash
# The M2_stress2 illegal write is rare (M2_stress3 / M2_stress5 ran clean).
# Suspect: under PP + async scheduling the last stage broadcasts sampled
# token ids and stage 0 receives into a buffer of its own num_reqs, each side
# deciding alone whether the step is all non-final prefill chunks; one
# divergent decision shifts every later NCCL pairing, and a larger send lands
# past the receive buffer.
# After M2_stress_pp1 (case.sh PID 1125700):
# M2_stress6     M2_stress2 again, 30 min, with UKV_PP_BCAST_TRACE (both
#                sides of every broadcast, pp_bcast_pairs.py) and the KV ranges
# then the rest of queue_followup.sh: the M5a store smokes, M3_S5b3,
# M2_fault2 and the AgentX p64 pair.
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_20261027
TREE=/dockerdata/agentx_repro/trees/headpp4
cd "$HERE"

while kill -0 1125700 2>/dev/null; do sleep 30; done
echo "$(date -Is) M2_stress_pp1 done"
dmesg -T 2>/dev/null | grep -E "Xid" | tail -5 > runs/M2_stress_pp1/xid_tail.txt

wait_free() {
  for _ in $(seq 300); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
      | awk '{s+=$1} END{print s}')
    [[ "$used" -lt 4000 ]] && break
    sleep 2
  done
  sleep 10
}

run() {
  local name=$1
  shift
  wait_free
  rm -rf "runs/$name"
  mkdir -p "runs/$name"
  echo "$(date -Is) start $name"
  bash case.sh "$name" "$@" > "runs/$name.wrapper.log" 2>&1
  echo "$(date -Is) end $name exit=$?"
  dmesg -T 2>/dev/null | grep -E "Xid" | tail -5 > "runs/$name/xid_tail.txt"
}

COMMON=("UKV_TREE=$TREE" UKV_MAX_NUM_SEQS=128 UKV_D_CAPTURE=128
  UKV_DRIVER=$HERE/stress_driver.py UKV_STRESS_CONCURRENCY=32 RUN_TIMEOUT=4200)
PP2=(UKV_P_PP=2 UKV_P_TP=2 UKV_D_PP=2 UKV_D_TP=2
  UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP=1 UNIFIED_KV_WARM_RELEASE_TRACE=1)

run M2_stress6 1 1 1 1 0 "${COMMON[@]}" "${PP2[@]}" UKV_STRESS_SECONDS=1800 \
  UKV_SYNC_TRACE=producer UKV_SYNC_TRACE_PHASES=none \
  "UKV_PP_BCAST_TRACE=$HERE/runs/M2_stress6/ppb"
/dockerdata/vllm-unified-memory-pool/.venv/bin/python pp_bcast_pairs.py \
  runs/M2_stress6/ppb > runs/M2_stress6/ppb_pairs.txt 2>&1

bash queue_m5a.sh M5a_3S1 M5a_3S5b M5a_3MF
bash sweep_agentx_pp.sh 64
echo "$(date -Is) followup6 done"
