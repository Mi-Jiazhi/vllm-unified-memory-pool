#!/usr/bin/env bash
# Start the formal matrix of PLAN_agentx_12node_main_baseline.md §4.4 on the
# three group heads, each group chaining its round-1 then round-2 cases under
# runs12n/main_formal/r{1,2}_<group> (case dirs <label>_p<parallel>). The ssh
# returns at once; progress: status12n.sh main_formal r1_A ... (or the
# orchestrator logs). `touch <run dir>/PAUSE` holds a group between cases.
# Usage: launch_main_formal.sh [GROUP ...]   (default: A B C; the 4-node group: M)
# One-off run of a single group: RUN_NAME (run dir, default r1_<group>) and
# R1_SPEC (replaces the group's round-1 spec, no round 2), e.g. the TP8 2P2D
# p256 rerun with fix 4:
#   RUN_NAME=tp8_fix4_M R1_SPEC="A A_base_fix4 - 256:1800" launch_main_formal.sh M
# (several extra env vars: comma-separated, e.g. MAIN_TREE=...,MAIN_RUNNER_V2=1).
# Several specs separated by ';' run one after another in the same run dir.
set -euo pipefail
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022"
R=/dockerdata/ukv3m/agentx_repro/runs12n/main_formal
declare -A HEADS=([A]=28.12.130.71 [B]=28.12.131.123 [C]=28.12.26.15 [M]=28.12.25.175 [N]=28.12.27.241
                  [X]=28.12.27.241 [Y]=28.12.25.24
                  [U]=28.12.27.241 [V]=28.12.25.175 [G]=28.12.25.175 [W]=28.12.25.81
                  [Q]=28.12.27.241 [R]=28.12.128.59 [S]=28.12.26.15 [T]=28.12.26.15 [K]=28.12.25.88)
# group -> "layout label extra_env cases" per round (no R2 entry: one round).
# M: the 4-node group after the 12-node task ended (§6.6); now layout E
# (PP2 x TP4 2P2D, §6.8). Earlier M runs: tp8_stall_M, tp8_fix3_M.
declare -A R1=(
  [A]="A A_base - 128:1800 256:1800"
  [B]="A B_dpc0 MAIN_D_PREFIX_CACHE=0 128:1800 256:1800"
  [C]="A C_ep0 MAIN_EP=0 128:1800 256:1800"
  [M]="E E_pp2tp4 - 128:1800 256:1800"
)
declare -A R2=(
  [A]="A A_fap MAIN_D_CG_MODE=FULL_AND_PIECEWISE 128:1800 256:1800"
  [B]="B B_3p1d - 128:1800 256:1800"
  [C]="A C_base - 32:1800 64:1800"
)
round_cmd() {  # group run_dir spec
  read -r layout label extra cases <<<"$3"
  [[ $extra == - ]] && extra=
  extra=${extra//,/ }
  echo "UKV_OVERRIDE_ENV='UKV_STACK=main $extra' RUN_LAYOUT=$layout RUN_LABEL=$label" \
    "bash scripts12n/run_group.sh $1 $R/$2 $cases"
}
for g in "${@:-A B C}"; do
  for g1 in $g; do
    run=${RUN_NAME:-r1_$g1}
    if [[ -n "${R1_SPEC:-}" ]]; then
      chain=
      IFS=';' read -ra specs <<<"$R1_SPEC"
      for spec in "${specs[@]}"; do
        chain="${chain:+$chain; }$(round_cmd "$g1" "$run" "$spec")"
      done
    else
      chain="$(round_cmd "$g1" "$run" "${R1[$g1]}")"
      [[ -n "${R2[$g1]:-}" ]] && chain="$chain; $(round_cmd "$g1" "r2_$g1" "${R2[$g1]}")"
    fi
    log=chain_$g1.log
    [[ -n "${RUN_NAME:-}" ]] && log=chain_$RUN_NAME.log
    $SSH root@"${HEADS[$g1]}" "test -e $R/$run && { echo '$run exists'; exit 1; }; mkdir -p $R/$run && cd /dockerdata/ukv3m/agentx_repro && (setsid nohup bash -c \"$chain\" > $R/$log 2>&1 < /dev/null &)"
    echo "launched $g1: $chain"
  done
done
