#!/usr/bin/env bash
# S1a + S1b (PLAN_agentx_pro_blog_layouts_4node.md §4) in one start: correctness
# and store-hit smoke through the proxy, serial cold / warm prefill on P, then a
# 3-minute AgentX at 16 lanes.
# Usage: blog_smoke.sh RUN_DIR [DEPLOYMENT (blog-s1)]
set -u
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=/dev/null
source "$SCRIPTS/blog_env.sh"
SMOKE="\"\$VLLM_PYTHON\" \"$SCRIPTS/smoke_3m.py\""
BENCH="\"\$VLLM_PYTHON\" \"$SCRIPTS/bench_prefill_chunk.py\""
exec bash "$SCRIPTS/run_3m.sh" quad_yibing.env "${1:?run dir}" "${2:-blog-s1}" 16:180 -- "$SMOKE" "$BENCH"
