#!/usr/bin/env bash
# Usage: run_suite.sh <tree-dir> <tag>
# Runs the Unified KV regression suite in <tree-dir> and writes
# $LOGDIR/<tag>.log and the sorted failure set $LOGDIR/<tag>.fail.
# Honors CUDA_VISIBLE_DEVICES and PYTHONPATH from the caller.
set -uo pipefail
TREE=$1
TAG=$2
LOGDIR=${LOGDIR:-/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/rebase_transfer_opt_20261030/logs}
PY=/dockerdata/vllm-unified-memory-pool/.venv/bin/python
mkdir -p "$LOGDIR"
cd "$TREE"
CANDIDATES=(
  tests/v1/unified_kv
  tests/v1/kv_connector/unit/test_mooncake_store_connector.py
  tests/v1/kv_connector/unit/test_mooncake_store_coordinator.py
  tests/v1/kv_connector/unit/test_mooncake_store_export.py
  tests/v1/kv_connector/unit/test_mooncake_store_hma_e2e.py
  tests/v1/kv_connector/unit/test_mooncake_store_scheduler.py
  tests/v1/kv_connector/unit/test_mooncake_store_worker.py
  tests/v1/kv_connector/unit/test_nixl_unified_kv_batching.py
  tests/v1/kv_connector/unit/test_unified_kv_lease_exempt.py
  tests/v1/kv_connector/unit/test_multi_connector.py
  tests/v1/core
  tests/v1/simple_kv_offload
  tests/v1/worker/test_attn_utils.py
  tests/v1/cudagraph/test_breakable_cudagraph.py
  tests/kernels/test_unified_kv_peer_fetch.py
  tests/kernels/test_unified_kv_fused_publish.py
  tests/kernels/attention/test_flashmla_sparse.py
)
SUITE=()
for p in "${CANDIDATES[@]}"; do [ -e "$p" ] && SUITE+=("$p"); done
{
  echo "tree=$TREE head=$(git rev-parse --short HEAD) tag=$TAG"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} PYTHONPATH=${PYTHONPATH:-}"
  "$PY" -c "import vllm; print('vllm from', vllm.__file__)"
  "$PY" -c "
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import unified_kv_mps_worker as w
try:
    ext = w.load_extension(); print('peer_fetch ext', getattr(ext, '__file__', ext))
except Exception as e:
    print('peer_fetch ext unavailable:', e)
"
  date
} > "$LOGDIR/$TAG.log" 2>&1
"$PY" -m pytest "${SUITE[@]}" -q -p no:cacheprovider -rfE >> "$LOGDIR/$TAG.log" 2>&1
echo "pytest exit=$? $(date)" >> "$LOGDIR/$TAG.log"
grep -E '^(FAILED|ERROR) ' "$LOGDIR/$TAG.log" | awk '{print $2}' | sort -u > "$LOGDIR/$TAG.fail"
echo "failures: $(wc -l < "$LOGDIR/$TAG.fail")" >> "$LOGDIR/$TAG.log"
