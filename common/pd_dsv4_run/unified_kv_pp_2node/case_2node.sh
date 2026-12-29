#!/usr/bin/env bash
# One two-node P/D case (PLAN_unified_kv_pp_2node.md §5.4), run on A. Usage:
#   case_2node.sh <name> <ukv 0|1> <conserve 0|1> <apc 0|1> <restore 0|1> <store 0|1> \
#                 [VAR=val...]
# Mirrors unified_kv_pp_20261027/case.sh, launching run_pd_2node.sh; outputs
# go to runs/<name>/ on both hosts, and B's part is copied back afterwards.
# Adds: the MPS daemon bounced on both hosts, the two-node store, and after
# the case the orphan worker count, Xid and MPS log tails of both hosts.
set -uo pipefail
NAME="$1"; UKV="$2"; CONSERVE="$3"; APC="$4"; RESTORE="$5"; STORE="$6"
shift 6
for var in $(compgen -e | grep -E '^(UNIFIED_KV|DSV4_REGRESSION|UKV_)'); do unset "$var"; done
ROOT=/dockerdata/vllm-unified-memory-pool
HERE="$ROOT/pd_dsv4_run/unified_kv_pp_2node"
STORE_DIR="$ROOT/pd_dsv4_run/mooncake_store_20261019"
source "$HERE/env_2node.sh"
OUT="$HERE/runs/$NAME"
mkdir -p "$OUT"
$SSH_B "rm -rf $OUT && mkdir -p $OUT" || { echo "cannot reach B" >&2; exit 1; }
export UKV_OUT="$OUT"
export UKV_HOOKS="$STORE_DIR/hooks"
export PYTHONHASHSEED=0
export NIXL_BACKEND=UCX
export UCX_NET_DEVICES="${UCX_NET_DEVICES_OVERRIDE:-bond1}"
export HF_HOME=/dockerdata/.cache/huggingface
export UNIFIED_KV_PD_MAX_MODEL_LEN=49152
export UNIFIED_KV_PD_DECODE_GPU_MEM_UTIL=0.78
export UNIFIED_KV_PD_DRIVER="$ROOT/pd_dsv4_run/apc_restore_20261018/accuracy_driver.py"
export UKV_ENABLE="$UKV"
if [[ "$UKV" == "1" ]]; then
  export UNIFIED_KV_CONSERVE_POOL="$CONSERVE"
  export UNIFIED_KV_APC_RESTORE="$RESTORE"
  export UNIFIED_KV_PRODUCER_C4A_PERMUTE=0
fi
if [[ "$APC" == "1" ]]; then
  export UNIFIED_KV_PD_PREFILL_PREFIX_CACHING=1
  [[ "$UKV" == "1" ]] && export UNIFIED_KV_PRODUCER_APC=1
fi
for var in UKV_EXPORT_OUT UKV_ACC_OUT UKV_CC_OUT UKV_PERF_OUT UKV_PR_OUT UKV_MT_OUT \
  UKV_TF_OUT UKV_SIB_OUT UKV_MF_OUT UKV_FH_OUT; do
  export "$var=$OUT/outputs.jsonl"
done
export UNIFIED_KV_PD_PREFILL_LOG="$OUT/prefill.log"
export UNIFIED_KV_PD_DECODE_LOG="$OUT/decode.log"
export UNIFIED_KV_PD_PROXY_LOG="$OUT/proxy.log"
# UKV_DRIVER is read after the VAR=val arguments so they can set it.
for assignment in "$@"; do export "$assignment"; done
if [[ -n "${UKV_DRIVER:-}" ]]; then
  export UNIFIED_KV_PD_DRIVER="$UKV_DRIVER"
fi
if [[ "$STORE" == "1" ]]; then
  export UNIFIED_KV_STORE_EXPORT="${UNIFIED_KV_STORE_EXPORT:-1}"
  export MOONCAKE_CONFIG_PATH=/tmp/mooncake_2node.json
  export UNIFIED_KV_PD_PREFILL_KV_TRANSFER_CONFIG='{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_producer"},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"save_on_finalize":true,"lookup_rpc_port":11}}]}}'
  # The store outlives launches; UKV_STORE_FRESH=1 starts this run empty.
  if [[ "${UKV_STORE_FRESH:-0}" == "1" ]] || ! (exec 3<>"/dev/tcp/$A_IP/50052") 2>/dev/null; then
    bash "$HERE/mooncake_2node.sh" start "$OUT/store" "${UKV_STORE_POOL:-64 GB}" || exit 1
  fi
fi
if [[ -n "${UKV_P_BLOCKS:-}" ]]; then
  export UNIFIED_KV_PD_PREFILL_EXTRA_ARGS="${UNIFIED_KV_PD_PREFILL_EXTRA_ARGS:-} --num-gpu-blocks-override $UKV_P_BLOCKS"
fi

# A previous engine can leave MPS client contexts behind; bounce the daemon on
# both hosts. The daemon must see every GPU: the launch script pins devices.
unset CUDA_VISIBLE_DEVICES
MPS_BOUNCE=$(cat <<EOF
unset CUDA_VISIBLE_DEVICES
MPS_PIPE=/tmp/ukv-mps/pipe MPS_LOG=/tmp/ukv-mps/log
(echo quit | timeout 10 env CUDA_MPS_PIPE_DIRECTORY=\$MPS_PIPE \
  CUDA_MPS_LOG_DIRECTORY=\$MPS_LOG nvidia-cuda-mps-control >/dev/null 2>&1) || true
sleep 3
pkill -f nvidia-cuda-mps 2>/dev/null || true
sleep 2
rm -f \$MPS_PIPE/control \$MPS_PIPE/control_lock \$MPS_PIPE/control_privileged
if [[ "$UKV" == "1" ]]; then
  mkdir -p \$MPS_PIPE \$MPS_LOG
  env CUDA_MPS_PIPE_DIRECTORY=\$MPS_PIPE CUDA_MPS_LOG_DIRECTORY=\$MPS_LOG \
    nvidia-cuda-mps-control -d < /dev/null > /dev/null 2>&1
  sleep 2
fi
EOF
)
bash -s <<< "$MPS_BOUNCE"
$SSH_B bash -s <<< "$MPS_BOUNCE"
env | grep -E '^(UNIFIED_KV|UKV|UCX|NIXL|MOONCAKE|PYTHONHASHSEED|VLLM|NCCL|MC_)' | sort > "$OUT/env.txt"
start=$SECONDS
timeout "${RUN_TIMEOUT:-5400}" bash "$HERE/run_pd_2node.sh" > "$OUT/run.log" 2>&1
rc=$?
echo "exit=$rc elapsed=$((SECONDS - start))s" | tee -a "$OUT/run.log"

# Orphans: any worker still alive 120 s after the case holds its GPU. The
# bracket keeps the remote shell's own command line out of the match.
sleep 120
{
  echo "A: $(pgrep -fc 'VLLM::Worke[r]' || true)"
  echo "B: $($SSH_B "pgrep -fc 'VLLM::Worke[r]' || true")"
} > "$OUT/orphans.txt"
if grep -qv ': 0$' "$OUT/orphans.txt"; then
  {
    echo "--- A"; ps -eo pid,ppid,sid,etimes,args | grep 'VLLM::Worke[r]'
    echo "--- B"; $SSH_B "ps -eo pid,ppid,sid,etimes,args | grep 'VLLM::Worke[r]'"
  } >> "$OUT/orphans.txt"
  pkill -9 -f 'VLLM::Worke[r]' || true
  $SSH_B "pkill -9 -f 'VLLM::Worke[r]' || true"
fi
dmesg -T 2>/dev/null | grep Xid | tail -5 > "$OUT/xid_tail.txt"
tail -200 /tmp/ukv-mps/log/server.log > "$OUT/mps_server_tail.txt" 2>/dev/null
$SSH_B "dmesg -T 2>/dev/null | grep Xid | tail -5; true" > "$OUT/xid_tail_b.txt"
$SSH_B "tail -200 /tmp/ukv-mps/log/server.log 2>/dev/null; true" > "$OUT/mps_server_tail_b.txt"
# B writes only *_b logs and pid / stage named files: never A's names.
$SSH_B "tar -C $OUT --exclude=./env_export.sh -cf - ." | tar -C "$OUT" --keep-old-files -xpf - \
  || echo "copying B's part back reported a problem (name clash?)" | tee -a "$OUT/run.log"
exit $rc
