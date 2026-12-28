#!/usr/bin/env bash
# Smoke of layout H (3P1D: PP2 x TP4 P0 + D0 on hosts 0-1, TP8 P1 / P2 on hosts
# 2 / 3) on group GROUP, Model Runner V2 on vllm_main_ab (+ fix 6, PR 56033), store
# keys per layout. Runs on the group head once the run in WAIT_RUN is done.
# Correctness / store-hit checks on every P (P1 and P2 reach D0 through the
# heterogeneous TP8 -> PP2 x TP4 handoff), cold / warm prefill on P0, then
# AgentX 16 lanes for 180 s.
# Usage (on the head): [GROUP=M|N] hyb_smoke.sh RUN_DIR [WAIT_RUN_DIR]
set -u
cd /dockerdata/ukv3m/agentx_repro
RUN=${1:?run dir}
WAIT=${2:-}
GROUP=${GROUP:-M}
if [[ -n "$WAIT" ]]; then
  until grep -q 'all done' "$WAIT/orchestrator.log" 2>/dev/null; do sleep 60; done
fi
SC=/dockerdata/ukv3m/agentx_repro/scripts12n
source "$SC/common12n.env"
hosts_var=GROUP_${GROUP}_HOSTS
read -r _ _ P1 P2 <<<"${!hosts_var}"
SMOKE="\"\$VLLM_PYTHON\" $SC/smoke_3m.py"
smoke_p() {  # index host
  echo "mkdir -p \"\$CASE_DIR/p$1\" && CASE_DIR=\"\$CASE_DIR/p$1\" SMOKE_ROUTE=$1,0 P_URL=http://$2:810$1 \"\$VLLM_PYTHON\" $SC/smoke_3m.py"
}
BENCH="\"\$VLLM_PYTHON\" $SC/bench_prefill_chunk.py"
export UKV_OVERRIDE_ENV='UKV_STACK=main MAIN_TREE=/dockerdata/vllm_main_ab MAIN_RUNNER_V2=1 MAIN_STORE_NS_BY_LAYOUT=1 AGX_GRACE=120'
export RUN_LAYOUT=H RUN_LABEL=H_smoke
exec bash "$SC/run_group.sh" "$GROUP" "$RUN" 16:180 -- "$SMOKE" "$(smoke_p 1 "$P1")" "$(smoke_p 2 "$P2")" "$BENCH"
