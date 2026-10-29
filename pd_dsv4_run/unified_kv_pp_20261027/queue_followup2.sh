#!/usr/bin/env bash
# After queue_followup.sh: the PP2 gate-off counterexample again, with a
# decode long enough (2048 tokens, ignore_eos) to cover the export read 15 s
# after the handoff. In M3_S5b2 the decode stopped 12.6 s after the handoff,
# before the delayed read, so the restore had already put every page back.
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_20261027
MS=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019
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

name=M3_S5b3
wait_free
rm -rf "runs/$name"
mkdir -p "runs/$name"
echo "$(date -Is) start $name"
bash case.sh "$name" 1 1 1 1 1 "UKV_TREE=$TREE" UKV_MAX_NUM_SEQS=128 UKV_D_CAPTURE=128 \
  UKV_P_PP=2 UKV_P_TP=2 UKV_D_PP=2 UKV_D_TP=2 \
  UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP=1 UNIFIED_KV_WARM_RELEASE_TRACE=1 \
  UKV_STORE_FRESH=1 UNIFIED_KV_STORE_EXPORT_AT_HANDOFF=1 UKV_DRIVER=$MS/export_driver.py \
  "UKV_MC_SHA=$HERE/runs/$name/sha" UNIFIED_KV_PAGE_HASH=1 UNIFIED_KV_PAGE_HASH_ALL=1 \
  UKV_EXPORT_LENGTHS=44000 "UKV_EXPORT_PHASES=miss reset store" \
  UKV_EXPORT_MAX_TOKENS=2048 UKV_EXPORT_IGNORE_EOS=1 \
  UKV_INJECT_HANDOFF_PUT_DELAY_MS=15000 UKV_INJECT_HANDOFF_GATE_OFF=1 \
  > "runs/$name.wrapper.log" 2>&1
echo "$(date -Is) end $name exit=$?"

# M2 fault injection again with the kernel-timer backstop (headpp4): in
# M2_fault (headpp3) the faulted stage-0 workers hung in interpreter teardown
# (cudaDeviceSynchronize behind a broadcast whose peer stage was gone).
name=M2_fault2
wait_free
rm -rf "runs/$name"
mkdir -p "runs/$name"
echo "$(date -Is) start $name"
bash case.sh "$name" 1 1 1 1 0 "UKV_TREE=$TREE" UKV_MAX_NUM_SEQS=128 UKV_D_CAPTURE=128 \
  UKV_P_PP=2 UKV_P_TP=2 UKV_D_PP=2 UKV_D_TP=2 \
  UNIFIED_KV_DEBUG_HOST_IDENTITY_PER_PP=1 UNIFIED_KV_WARM_RELEASE_TRACE=1 \
  UKV_DRIVER=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261018/accuracy_driver.py \
  "UKV_ACC_LENGTHS=12000 32000 44000" UKV_ACC_MAX_TOKENS=128 \
  UKV_INJECT_STEP_FAULT=consumer:0:40 RUN_TIMEOUT=1500 > "runs/$name.wrapper.log" 2>&1
echo "$(date -Is) end $name exit=$?"
sleep 120
echo "$(date -Is) workers left after $name: $(pgrep -fc 'VLLM::Worker' || true)"
pgrep -fa 'VLLM::Worker' || true
pkill -9 -f 'VLLM::Worker' || true
