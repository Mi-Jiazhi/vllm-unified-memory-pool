#!/usr/bin/env bash
# Phase 4 of docs/design/unified_kv_dsv4_mode9_atrex_plan.md: put a winning
# candidate into production behind UNIFIED_KV_PEER_FETCH_ROW_ENGINE=candidate,
# rebuild, and run the correctness regression and the microbenchmark A/B.
#   integrate_winner.sh WINNER_KERNEL_PY RECORDING_RUN_DIR [RECORDING_RUN_DIR...]
# Stop every P/D process first: the extension copies are mapped by running
# processes. The candidate is generated for UNIFIED_KV_PERSISTENT_CTAS fetch
# CTAs (default 3, as in production), which the P side must then run with.
set -euo pipefail
WINNER="$1"
shift
REPO=/dockerdata/vllm-unified-memory-pool
cd "$REPO"
source /tmp/ukv_env.sh
export PATH=/dockerdata/.vllm/bin:$PATH CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=9.0
SP=/dockerdata/.vllm/lib/python3.12/site-packages
CTAS="${UNIFIED_KV_PERSISTENT_CTAS:-3}"

.venv/bin/python pd_dsv4_run/aka_mode9/contract.py header --kernel "$WINNER" \
  --ctas "$CTAS" --out csrc/unified_kv_peer_fetch/ukv_copy_candidate_rows.cuh
for e in unified_kv_lru unified_kv_peer_fetch; do
  (cd csrc/$e && ../../.venv/bin/python setup.py build_ext --inplace)
  cp csrc/$e/$e.cpython-312-x86_64-linux-gnu.so $SP/
  md5sum csrc/$e/$e.cpython-312-x86_64-linux-gnu.so $SP/$e.cpython-312-x86_64-linux-gnu.so
done

# Kernel tests (not under MPS).
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
.venv/bin/python -m pytest tests/kernels/test_unified_kv_peer_fetch.py -q

# Byte-exact replay of recorded selections through both row engines, then
# the timing table (GPU 0 -> GPU 4, the production pairing), with the
# conservation writeback CTA in the grid as production runs it.
for run in "$@"; do
  for window in "$run"/miss_record/w*/rank0; do
    for engine in production candidate; do
      echo "=== $window $engine"
      .venv/bin/python pd_dsv4_run/bench_peer_fetch_rows.py --record "$window" \
        --row-engine "$engine" --configs mode9-page,mode9-token --ctas "$CTAS" \
        --conserve --verify
    done
  done
done
