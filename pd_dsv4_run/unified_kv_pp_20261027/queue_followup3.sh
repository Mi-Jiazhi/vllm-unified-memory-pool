#!/usr/bin/env bash
# M2_stress2 died after 8.5 min: an illegal write by the stage-0 producer
# worker (MPS: client Worker_PP0_TP0 raised the fatal fault; GPU 0 and its
# peer-fetch partner GPU 4 were reset). After M5a_2s (PID 1038111):
# M2_stress3     the same PP2xTP2 stress with UKV_SYNC_TRACE=producer and
#                UKV_SYNC_TRACE_LAYERS=1, so the fault surfaces at its phase
#                (step start, a layer's attention or MoE, archive prepare,
#                after the forward) with the last batches
# M2_stress_pp1  the same stress at PP1xTP4 (is it pipeline specific?)
# then the rest of queue_followup.sh: the M5a store smokes, M3_S5b3,
# M2_fault2 and the AgentX p64 pair.
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_20261027
TREE=/dockerdata/agentx_repro/trees/headpp4
cd "$HERE"

while kill -0 1038111 2>/dev/null; do sleep 30; done
echo "$(date -Is) M5a_2s done"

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
  UKV_DRIVER=$HERE/stress_driver.py UKV_STRESS_SECONDS=1800
  UKV_STRESS_CONCURRENCY=32 RUN_TIMEOUT=4200)

run M2_stress3 1 1 1 1 0 "${COMMON[@]}" \
  UKV_P_PP=2 UKV_P_TP=2 UKV_D_PP=2 UKV_D_TP=2 \
  UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP=1 UNIFIED_KV_WARM_RELEASE_TRACE=1 \
  UKV_SYNC_TRACE=producer UKV_SYNC_TRACE_LAYERS=1

run M2_stress_pp1 1 1 1 1 0 "${COMMON[@]}" \
  UKV_P_PP=1 UKV_P_TP=4 UKV_D_PP=1 UKV_D_TP=4

bash queue_m5a.sh M5a_3S1 M5a_3S5b M5a_3MF
bash sweep_agentx_pp.sh 64
echo "$(date -Is) followup3 done"
