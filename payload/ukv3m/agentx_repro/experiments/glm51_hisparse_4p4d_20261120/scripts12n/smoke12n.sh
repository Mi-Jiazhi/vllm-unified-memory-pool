#!/usr/bin/env bash
# Smoke of one group in one start: correctness and store-hit checks through the
# proxy (pinned to P0 / D0), serial cold / warm prefill on P0, then a 3-minute
# AgentX at 16 lanes.
# Usage: smoke12n.sh GROUP RUN_DIR
set -u
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
SMOKE="\"\$VLLM_PYTHON\" \"$SCRIPTS/smoke_3m.py\""
BENCH="\"\$VLLM_PYTHON\" \"$SCRIPTS/bench_prefill_chunk.py\""
exec bash "$SCRIPTS/run_group.sh" "${1:?group}" "${2:?run dir}" 16:180 -- "$SMOKE" "$BENCH"
