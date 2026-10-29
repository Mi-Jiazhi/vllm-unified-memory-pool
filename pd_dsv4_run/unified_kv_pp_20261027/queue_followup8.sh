#!/usr/bin/env bash
# M1_stress had P prefix caching on, so P barely prefilled. The same native
# PP2 x TP2 stress with P prefix caching off: every request is a full long
# prefill, the P load shape of the Unified KV runs. A crash here
# would put the rare stage-0 illegal write outside Unified KV.
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_20261027
TREE=/dockerdata/agentx_repro/trees/headpp4
cd "$HERE"


wait_free() {
  for _ in $(seq 300); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
      | awk '{s+=$1} END{print s}')
    [[ "$used" -lt 4000 ]] && break
    sleep 2
  done
  sleep 10
}

name=M1_stress_noapc
wait_free
rm -rf "runs/$name"
mkdir -p "runs/$name"
echo "$(date -Is) start $name"
bash case.sh "$name" 0 0 0 0 0 "UKV_TREE=$TREE" UKV_MAX_NUM_SEQS=128 \
  UKV_P_PP=2 UKV_P_TP=2 UKV_D_PP=2 UKV_D_TP=2 \
  UKV_DRIVER=$HERE/stress_driver.py UKV_STRESS_SECONDS=1800 \
  UKV_STRESS_CONCURRENCY=32 RUN_TIMEOUT=4200 > "runs/$name.wrapper.log" 2>&1
echo "$(date -Is) end $name exit=$?"
dmesg -T 2>/dev/null | grep -E "Xid" | tail -5 > "runs/$name/xid_tail.txt"
