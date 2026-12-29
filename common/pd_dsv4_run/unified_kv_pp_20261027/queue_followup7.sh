#!/usr/bin/env bash
# After the AgentX p64 pair (queue_followup6.sh, PID 1135926): the M2_stress2
# stress on PP2 x TP2 with plain NIXL (Unified KV off, P prefix caching on),
# 30 min. A crash here
# would put the rare stage-0 illegal write outside Unified KV.
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_20261027
TREE=/dockerdata/agentx_repro/trees/headpp4
cd "$HERE"

while kill -0 1135926 2>/dev/null; do sleep 30; done

wait_free() {
  for _ in $(seq 300); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
      | awk '{s+=$1} END{print s}')
    [[ "$used" -lt 4000 ]] && break
    sleep 2
  done
  sleep 10
}

name=M1_stress
wait_free
rm -rf "runs/$name"
mkdir -p "runs/$name"
echo "$(date -Is) start $name"
bash case.sh "$name" 0 0 1 0 0 "UKV_TREE=$TREE" UKV_MAX_NUM_SEQS=128 \
  UKV_P_PP=2 UKV_P_TP=2 UKV_D_PP=2 UKV_D_TP=2 \
  UKV_DRIVER=$HERE/stress_driver.py UKV_STRESS_SECONDS=1800 \
  UKV_STRESS_CONCURRENCY=32 RUN_TIMEOUT=4200 > "runs/$name.wrapper.log" 2>&1
echo "$(date -Is) end $name exit=$?"
dmesg -T 2>/dev/null | grep -E "Xid" | tail -5 > "runs/$name/xid_tail.txt"
