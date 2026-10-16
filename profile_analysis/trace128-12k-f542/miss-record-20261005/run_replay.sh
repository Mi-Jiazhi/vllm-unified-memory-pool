#!/usr/bin/env bash
# Replay all four ranks of a miss record at once (prefill GPU r -> decode GPU
# r+4), started on a shared wall-clock instant so the paced schedules overlap
# the way the TP ranks did.
#
# usage: run_replay.sh RECORD_DIR OUT_DIR [replay_fetch_writeback.py options]
#   EXT_LIB=<dir>   unified_kv_lru build with the replay bindings, put first
#                   on PYTHONPATH (default /tmp/ukv-ext-replay/build-lib)
#   PF_LIB=<dir>    optional unified_kv_peer_fetch build to test instead of
#                   the site-packages one
set -euo pipefail
REPO=/dockerdata/vllm-unified-memory-pool
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
record=$1
out=$2
shift 2
ext=${EXT_LIB:-/tmp/ukv-ext-replay/build-lib}
mkdir -p "$out"
start=$(($(date +%s) + 45))
pids=()
for rank in 0 1 2 3; do
  env -u CUDA_MPS_PIPE_DIRECTORY -u CUDA_MPS_LOG_DIRECTORY \
    PYTHONPATH="${PF_LIB:+$PF_LIB:}$ext:/dockerdata/.vllm/lib/python3.12/site-packages" \
    "$REPO/.venv/bin/python" "$HERE/replay_fetch_writeback.py" \
    "$record/rank$rank" "$out/rank$rank.tsv" --start-at "$start" "$@" \
    > "$out/rank$rank.log" 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=$?
done
for rank in 0 1 2 3; do
  echo "== rank $rank"
  tail -n 8 "$out/rank$rank.log"
done
exit "$status"
