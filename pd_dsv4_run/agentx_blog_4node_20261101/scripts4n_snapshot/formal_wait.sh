#!/usr/bin/env bash
# Wait for the previous task (pid $1) to exit, then run this pair's formal sweep.
# Usage: formal_wait.sh PREV_PID PAIR_FILE DEPLOYMENT RUN_DIR
while kill -0 "$1" 2>/dev/null; do sleep 15; done
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
UKV_MAX_BATCHED_TOKENS=8192 exec bash "$SCRIPTS/run_3m.sh" "$2" "$4" "$3" 64:1800 128:1800
