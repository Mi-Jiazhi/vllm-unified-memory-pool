#!/usr/bin/env bash
# Pull the three formal runs (summary + store report per completed case) and the
# T0 chunk benches into data/; re-runs analyze.py / store_report.py on each A host.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HERE/data
mkdir -p "$DATA"/{m1,m2,m3,t0}
NSSH=/root/.agent_pw/nssh.sh
QUICK=/tmp/quick.sh

pull() {  # pull KEY SSH... -- AGX_ROOT RUN
  local key=$1; shift
  local ssh=(); while [[ $1 != -- ]]; do ssh+=("$1"); shift; done; shift
  local root=$1 run=$2 py=$1/aiperf-venv/bin/python
  "${ssh[@]}" "bash -s $run $py" < "$QUICK" > "$DATA/$key/quick.txt"
  "${ssh[@]}" "cd $root/scripts3m && cases=\$(for c in \$(ls -d $run/p*/*/ | grep -E '/p[0-9]+/[^/]+/$'); do grep -q '\"status\": \"completed\"' \$c/status.json && echo \$c; done) && \
    $py store_report.py --json $run/store_report.json \$cases > /dev/null 2>&1; cat $run/summary.json" > "$DATA/$key/summary.json"
  "${ssh[@]}" "cat $run/store_report.json" > "$DATA/$key/store_report.json"
  "${ssh[@]}" "cat $run/orchestrator.log" > "$DATA/$key/orchestrator.log"
}
J=/dockerdata/agentx_repro/runs3m
U=/dockerdata/ukv3m/agentx_repro/runs3m
# M3: the original tree (headrb1). M1 / M2: the scheduler fix (headrb1_fix).
pull m3 ssh 28.12.25.181 -- /dockerdata/agentx_repro $J/formal_jia_ukv_1031_0627
pull m1 $NSSH 28.12.129.209 -- /dockerdata/ukv3m/agentx_repro $U/fix_yi_tp8_1031_1900
pull m2 $NSSH 28.12.25.81 -- /dockerdata/ukv3m/agentx_repro $U/fix_bing_pp2_1031_1900

ssh 28.12.25.181 "cat $J/t0_pp2_1031_0552_8k/p4/*/chunk_bench.json" > "$DATA/t0/pp2_8k.json"
ssh 28.12.25.181 "cat $J/t0_pp2_1031_0552_4k/p4/*/chunk_bench.json" > "$DATA/t0/pp2_4k.json"
$NSSH 28.12.129.209 "cat $U/t0_tp8_1031_0556_8k/p4/*/chunk_bench.json" > "$DATA/t0/tp8_8k.json"
$NSSH 28.12.129.209 "cat $U/t0_tp8_1031_0556_4k/p4/*/chunk_bench.json" > "$DATA/t0/tp8_4k.json"
$NSSH 28.12.25.81 "cat $U/smoke_bing_1031_0557/p4/*/chunk_bench.json" > "$DATA/t0/pp2_8k_bing.json"
python3 - "$DATA" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
rows = []
for layout, name in (('pp2', 'PP2×TP4'), ('tp8', 'TP8')):
    a = json.loads((d / 't0' / f'{layout}_8k.json').read_text())
    b = json.loads((d / 't0' / f'{layout}_4k.json').read_text())
    for length in ('16384', '65536', '131072'):
        rows.append({'layout': name, 'item': f'冷 prefill {int(length) // 1024}K',
                     's8k': a['cold'][length]['median_s'], 's4k': b['cold'][length]['median_s']})
    rows.append({'layout': name, 'item': '热前缀 64K + 6K', 's8k': a['warm_prefix']['median_s'], 's4k': b['warm_prefix']['median_s']})
    for side in ('prefill', 'decode'):
        rows.append({'layout': name, 'item': f"{'P' if side == 'prefill' else 'D'} 每卡 KV GiB（最小阶段）",
                     's8k': min(a['startup'][side]['kv_gib']), 's4k': min(b['startup'][side]['kv_gib'])})
(d / 't0.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
PY
echo collected into "$DATA"; cat "$DATA"/m*/quick.txt
