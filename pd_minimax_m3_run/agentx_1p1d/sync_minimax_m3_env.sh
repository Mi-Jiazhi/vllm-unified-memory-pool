#!/usr/bin/env bash
# Sync & preflight-check MiniMax-M3 1P1D benchmark environments (SGLang + vLLM)
# onto two target hosts (Prefill host and Decode host).
#
# Usage:
#   bash pd_minimax_m3_run/agentx_1p1d/sync_minimax_m3_env.sh <P_HOST> <D_HOST> [--sync-model]
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <P_HOST> <D_HOST> [--sync-model]" >&2
  exit 2
fi

P_HOST="$1"
D_HOST="$2"
SYNC_MODEL=0
if [[ "${3:-}" == "--sync-model" ]]; then
  SYNC_MODEL=1
fi

SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022)
LOCAL_IPS=$(hostname -I 2>/dev/null || true)

is_local() {
  local ip="$1"
  [[ " $LOCAL_IPS " == *" $ip "* ]]
}

remote() {
  local host="$1"; shift
  if is_local "$host"; then
    bash -lc "$*"
  else
    ssh "${SSH_OPTS[@]}" "root@${host}" "$*"
  fi
}

sync_dir() {
  local src="$1"
  local dst_host="$2"
  local marker="$3"
  if is_local "$dst_host"; then
    echo "[$dst_host] local host — skipping sync of $src"
    return 0
  fi
  local src_hash
  src_hash=$(stat -c '%Y:%s' "$src/$marker" 2>/dev/null || echo "none")
  local dst_hash
  dst_hash=$(remote "$dst_host" "stat -c '%Y:%s' '$src/$marker' 2>/dev/null || echo missing")
  if [[ "$src_hash" != "none" && "$src_hash" == "$dst_hash" ]]; then
    echo "[$dst_host] $src already up-to-date ($marker=$src_hash)"
    return 0
  fi
  echo "[$dst_host] syncing $src ..."
  local parent
  parent=$(dirname "$src")
  local base
  base=$(basename "$src")
  remote "$dst_host" "mkdir -p '$parent'"
  tar -C "$parent" -cf - "$base" | ssh "${SSH_OPTS[@]}" "root@${dst_host}" "tar -C '$parent' -xf -"
  echo "[$dst_host] synced $src OK"
}

echo "=== Preflight: checking hosts P=$P_HOST, D=$D_HOST ==="
for h in "$P_HOST" "$D_HOST"; do
  echo "--- Host $h ---"
  remote "$h" '
    echo "hostname: $(hostname)"
    echo "GPUs: $(nvidia-smi -L | wc -l) ($(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | head -n 1))"
    echo "disk /dockerdata: $(df -h /dockerdata | tail -n 1)"
    echo "RDMA bond1 IP: $(ifconfig bond1 2>/dev/null | awk "/inet /{print \$2}" || ip -4 addr show bond1 | awk "/inet /{print \$2}")"
    echo "M3 snapshots: $(ls -d /dockerdata/.cache/huggingface/hub/models--MiniMaxAI--MiniMax-M3/snapshots/* 2>/dev/null | tr "\n" " " || echo NONE)"
    echo "vLLM venv_hk0118: $(test -x /dockerdata/ukv3m/venv_hk0118/bin/python && echo YES || echo NO)"
    echo "vLLM wt-ukv-glm51-dp4: $(test -f /dockerdata/wt-ukv-glm51-dp4/vllm/__init__.py && echo YES || echo NO)"
    echo "SGLang venv: $(test -x /dockerdata/sglang/.venv/bin/python && echo YES || echo NO)"
  '
done

echo ""
echo "=== Syncing SGLang repo + venv and vLLM tree ==="
for h in "$P_HOST" "$D_HOST"; do
  sync_dir /dockerdata/sglang "$h" ".venv/bin/sgl-router"
  sync_dir /dockerdata/wt-ukv-glm51-dp4 "$h" "vllm/_C_stable_libtorch.abi3.so"
  if ! is_local "$h"; then
    if [[ "$(remote "$h" 'test -x /dockerdata/ukv3m/venv_hk0118/bin/python && echo OK || echo NO')" != "OK" ]]; then
      sync_dir /dockerdata/ukv3m/venv_hk0118 "$h" "bin/python"
    fi
  fi
done

if [[ "$SYNC_MODEL" == "1" ]]; then
  SRC_M3="/dockerdata/.cache/huggingface/hub/models--MiniMaxAI--MiniMax-M3"
  for h in "$P_HOST" "$D_HOST"; do
    if is_local "$h"; then
      continue
    fi
    has_big=$(remote "$h" 'du -sbL /dockerdata/.cache/huggingface/hub/models--MiniMaxAI--MiniMax-M3/snapshots/* 2>/dev/null | awk "\$1 > 700000000000 {print \$2}" | head -n 1')
    if [[ -n "$has_big" ]]; then
      echo "[$h] MiniMax-M3 weights already present: $has_big"
    else
      echo "[$h] Mirroring MiniMax-M3 (~796 GB) from local host ..."
      remote "$h" "mkdir -p /dockerdata/.cache/huggingface/hub"
      tar -C /dockerdata/.cache/huggingface/hub -cf - models--MiniMaxAI--MiniMax-M3 \
        | ssh "${SSH_OPTS[@]}" "root@${h}" "tar -C /dockerdata/.cache/huggingface/hub -xf -"
      echo "[$h] MiniMax-M3 weights synced OK"
    fi
  done
fi

echo ""
echo "=== Verifying CPU-side Python imports on both hosts ==="
for h in "$P_HOST" "$D_HOST"; do
  echo "--- Import verify on $h ---"
  remote "$h" '
    CUDA_VISIBLE_DEVICES="" /dockerdata/sglang/.venv/bin/python -c "
import torch, sglang, sgl_kernel, mooncake, nixl
from sglang.srt.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration
print(\"  [SGLang OK]\", torch.__version__, sglang.__file__)
"
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=/dockerdata/wt-ukv-glm51-dp4 /dockerdata/ukv3m/venv_hk0118/bin/python -c "
import torch, vllm._custom_ops
from vllm.models.minimax_m3.nvidia.model import MiniMaxM3SparseForConditionalGeneration
assert hasattr(torch.ops._C, \"fused_minimax_m3_qknorm_rope_kv_insert\")
print(\"  [vLLM OK]\", torch.__version__, \"fused_m3=True\")
"
    test -x /dockerdata/sglang/.venv/bin/sgl-router && echo "  [sgl-router OK]"
  '
done

echo ""
echo "=== Sync & preflight complete! ==="
