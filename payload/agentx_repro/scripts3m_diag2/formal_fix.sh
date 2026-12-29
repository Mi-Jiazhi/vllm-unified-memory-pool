#!/usr/bin/env bash
# Formal rerun on the fixed tree (headrb1_fix): p64 then p128, with the freeze watchdog.
# Usage: formal_fix.sh PAIR_FILE DEPLOYMENT RUN_DIR
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=/dev/null
source "$SCRIPTS/$1"
mkdir -p "$3"
VLLM_PYTHON=$VLLM_PYTHON setsid bash "$SCRIPTS/freeze_watch.sh" "$3" > /dev/null 2>&1 < /dev/null &
UKV_TREE_NAME=headrb1_fix UKV_MAX_BATCHED_TOKENS=8192 exec bash "$SCRIPTS/run_3m.sh" "$1" "$3" "$2" 64:1800 128:1800
