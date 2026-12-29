#!/usr/bin/env bash
# Smoke of an eight-host layout (A8 / B8 / E8 / H8) on group GROUP, run on the
# group head: correctness / store-hit checks (smoke_3m.py) through every P,
# P_i pinned to D_(i mod #D), so every instance and P -> D path runs once,
# then AgentX 16 lanes for 180 s. Extra ENV=VALUE args go to UKV_OVERRIDE_ENV.
# Usage (on the head): smoke8.sh GROUP LAYOUT RUN_DIR [ENV=VALUE ...]
set -u
cd /dockerdata/ukv3m/agentx_repro
GROUP=${1:?group}; LAYOUT=${2:?layout}; RUN=${3:?run dir}; shift 3
SC=/dockerdata/ukv3m/agentx_repro/scripts12n
source "$SC/common12n.env"
hosts_var=GROUP_${GROUP}_HOSTS
mapfile -t HOOKS < <(GROUP_HOSTS="${!hosts_var}" "$MAIN_VLLM_PYTHON" - "$LAYOUT" "$SC" <<'EOF'
import sys
sys.path.insert(0, sys.argv[2])
import run_case_12n as r
insts = r.topology(sys.argv[1], r.HOSTS)
prefill = [i for i in insts if i.role == 'prefill']
num_d = sum(i.role == 'decode' for i in insts)
for k, p in enumerate(prefill):
    print(f'mkdir -p "$CASE_DIR/p{k}" && CASE_DIR="$CASE_DIR/p{k}" SMOKE_ROUTE={k},{k % num_d} '
          f'P_URL={p.url} "$VLLM_PYTHON" {sys.argv[2]}/smoke_3m.py')
EOF
)
((${#HOOKS[@]})) || { echo "no prefill instances for layout $LAYOUT" >&2; exit 2; }
export UKV_OVERRIDE_ENV="UKV_STACK=main AGX_GRACE=120 $*"
export RUN_LAYOUT=$LAYOUT RUN_LABEL=${LAYOUT}_smoke
# SMOKE_CASE=16:0 runs the per-P checks only (no AgentX phase).
exec bash "$SC/run_group.sh" "$GROUP" "$RUN" "${SMOKE_CASE:-16:180}" -- "${HOOKS[@]}"
