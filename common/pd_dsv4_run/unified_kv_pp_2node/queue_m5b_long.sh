#!/usr/bin/env bash
# M5b accuracy with room to answer: M5b_1 / M5b_2 used UKV_ACC_MAX_TOKENS=384
# and 50 of 64 answers hit the cap mid-reasoning (11/32 and 8/32 parsed), so
# the absolute accuracy and the answer-format check say nothing. The same 32
# LongBench-v2 samples twice each, accuracy driver only, natural stop, up to
# 2048 tokens: native (M5b_1L) and Unified KV (M5b_2L).
# M5b_1La: native with P prefix caching on, so the second request also hits a
# cached prefix and recomputes only the tail, without Unified KV: in M5b_2 the
# second request's TV was 0.245 against a native A/A of 0.066.
# Usage: queue_m5b_long.sh [CASE...]   (default: M5b_1L M5b_2L M5b_1La)
set -uo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_2node
APC=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261018
IDLE_SECONDS=${IDLE_SECONDS:-30}
source "$HERE/env_2node.sh"
cd "$HERE"

host_idle() {
  "$@" "used=\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=\$1} END{print s}');
    [[ \$used -lt 4000 ]] && ! pgrep -f 'vllm.entrypoint[s]|vllm serv[e]' >/dev/null"
}
wait_idle() {
  local idle=0
  while [[ "$idle" -lt "$IDLE_SECONDS" ]]; do
    if host_idle bash -c && host_idle $SSH_B; then idle=$((idle + 10)); else idle=0; fi
    sleep 10
  done
}

PRO=(UKV_TREE=/dockerdata/agentx_repro/trees/headpp4
  UKV_P_PP=2 UKV_P_TP=4 UKV_D_PP=2 UKV_D_TP=4 UKV_MODEL_KIND=pro
  UNIFIED_KV_PD_MODEL=/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1
  UKV_MAX_NUM_SEQS=64 UKV_D_CAPTURE=64
  UKV_P_GPU_MEM_UTIL=0.92 UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL=0.9)
LENGTHS="$(for l in 12000 24000 32000 44000; do printf '%s ' $l $l $l $l $l $l $l $l; done)"
ACC=(UKV_DRIVER=$APC/accuracy_driver.py "UKV_ACC_LENGTHS=${LENGTHS% }" UKV_ACC_MAX_TOKENS=2048
  RUN_TIMEOUT=10800)

run() {
  local name=$1
  shift
  if [[ -f runs/PAUSE ]]; then
    echo "$(date -Is) runs/PAUSE present, holding before $name"
    while [[ -f runs/PAUSE ]]; do sleep 30; done
  fi
  wait_idle
  rm -rf "runs/$name"
  mkdir -p "runs/$name"
  echo "$(date -Is) start $name"
  bash case_2node.sh "$name" "$@" > "runs/$name.wrapper.log" 2>&1
  echo "$(date -Is) end $name exit=$? orphans: $(tr '\n' ' ' < "runs/$name/orphans.txt" | cut -c1-80)"
}

bash "$HERE/push_b.sh"
cases=("$@")
[[ ${#cases[@]} -eq 0 ]] && cases=(M5b_1L M5b_2L M5b_1La)
for c in "${cases[@]}"; do
  case "$c" in
    M5b_1La*) run "$c" 0 0 1 0 0 "${PRO[@]}" "${ACC[@]}" ;;
    M5b_1L*) run "$c" 0 0 0 0 0 "${PRO[@]}" "${ACC[@]}" ;;
    M5b_2L*) run "$c" 1 1 1 1 0 "${PRO[@]}" UNIFIED_KV_WARM_RELEASE_TRACE=1 "${ACC[@]}" ;;
    *) echo "unknown case $c" ;;
  esac
done
echo "$(date -Is) queue done"
