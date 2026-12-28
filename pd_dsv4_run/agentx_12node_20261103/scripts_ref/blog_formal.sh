#!/usr/bin/env bash
# Formal S1 cases (PLAN_agentx_pro_blog_layouts_4node.md §3): p256 with the
# 600 GB store on A, then p512 with a second 600 GB pool owner on B; 1200 s send
# window each, with the freeze watchdog.
# Usage: blog_formal.sh RUN_DIR [DEPLOYMENT (blog-s1)]
set -u
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
RUN=${1:?run dir}; DEPLOYMENT=${2:-blog-s1}
# shellcheck source=/dev/null
source "$SCRIPTS/quad_yibing.env"
# shellcheck source=/dev/null
source "$SCRIPTS/blog_env.sh"
mkdir -p "$RUN"

run_one() {  # run_one CASE; freeze_watch.sh stops at the "all done" of each run_3m.sh
  bash "$SCRIPTS/run_3m.sh" quad_yibing.env "$RUN" "$DEPLOYMENT" "$1" &
  local orchestrator=$!
  until tail -1 "$RUN/orchestrator.log" 2>/dev/null | grep -q " start $DEPLOYMENT p${1%%:*} "; do
    kill -0 "$orchestrator" 2>/dev/null || break
    sleep 2
  done
  VLLM_PYTHON=$VLLM_PYTHON setsid bash "$SCRIPTS/freeze_watch.sh" "$RUN" > /dev/null 2>&1 < /dev/null &
  wait "$orchestrator"
}

run_one 256:1200
UKV_STORE_POOL_B="600 GB" run_one 512:1200
