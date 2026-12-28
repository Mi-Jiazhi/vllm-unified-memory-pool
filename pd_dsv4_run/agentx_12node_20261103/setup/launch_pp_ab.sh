#!/usr/bin/env bash
# PP sampled-token broadcast A/B on group M (no AIPerf; hooks-only cases):
# layout E (PP2 x TP4) with V1 / V1 + finishing-request skip / Model Runner
# V2, and layout A (TP8) with V1 / V2 as the no-PP control. Each case runs
# bench_pp_ab.py prefill on both P, then decode on both D, directly against
# the instances. Results: runs12n/pp_ab/<label>_p1/bench_{prefill,decode}.json.
# Usage: launch_pp_ab.sh [LABEL ...]   (default: all five, in order)
set -euo pipefail
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p 36022"
ROOT=/dockerdata/ukv3m/agentx_repro
R=$ROOT/runs12n/pp_ab
TREE=MAIN_TREE=/dockerdata/vllm_main_ab
declare -A SPEC=(
  [E_v1]="E $TREE"
  [E_v1b]="E $TREE"
  [E_v1skip]="E $TREE MAIN_PP_SKIP_FINISHING=1"
  [E_v2]="E $TREE MAIN_RUNNER_V2=1"
  [A_v1]="A $TREE"
  [A_v2]="A $TREE MAIN_RUNNER_V2=1"
)
declare -A URLS=(
  [E]="--url http://28.12.25.175:8100 --url http://28.12.25.88:8101|--url http://28.12.25.175:8200 --url http://28.12.25.88:8201"
  [A]="--url http://28.12.25.175:8100 --url http://28.12.26.15:8101|--url http://28.12.25.88:8200 --url http://28.12.128.37:8201"
)
# Queue behind a chain that is still running (its shell or a run_group.sh).
chain="while pgrep -f '^bash scripts12n/run_group.sh M' >/dev/null || pgrep -f '^bash -c UKV_OVERRIDE_ENV' >/dev/null; do sleep 30; done; "
for label in "${@:-E_v1 E_v1skip E_v2 A_v1 A_v2}"; do
  for l in $label; do
    read -r layout extra <<<"${SPEC[$l]}"
    p_urls=${URLS[$layout]%%|*}; d_urls=${URLS[$layout]##*|}
    bench="/dockerdata/.vllm_main/bin/python $ROOT/scripts12n/bench_pp_ab.py"
    hook="$bench prefill $p_urls --label $l --out bench_prefill.json && $bench decode $d_urls --label $l --out bench_decode.json"
    chain+="UKV_OVERRIDE_ENV='UKV_STACK=main $extra' RUN_LAYOUT=$layout RUN_LABEL=$l bash scripts12n/run_group.sh M $R 1:0 -- '$hook'; "
  done
done
$SSH root@28.12.25.175 "mkdir -p $R && cd $ROOT && (setsid nohup bash -c \"$chain\" >> $R/chain.log 2>&1 < /dev/null &)"
echo "launched: $chain"
