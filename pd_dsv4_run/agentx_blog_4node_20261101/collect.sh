#!/usr/bin/env bash
# Pull the S1 formal run (summary + store report of each completed case) and the
# S1 smoke (chunk bench, smoke checks) from 129.209 into data/.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HERE/data
mkdir -p "$DATA"/{s1,smoke}
SSH=(ssh -o BatchMode=yes -p 36022 root@28.12.129.209)
ROOT=/dockerdata/ukv3m/agentx_repro
RUN=$ROOT/runs4n/blog_1101/formal
SMOKE=$ROOT/runs4n/blog_1101/smoke3/p16/blog_s1_p16
PY=$ROOT/aiperf-venv/bin/python

"${SSH[@]}" "bash $ROOT/scripts4n/quick4n.sh $RUN $PY" > "$DATA/s1/quick.txt"
"${SSH[@]}" "cd $ROOT/scripts4n && cases=\$(for c in \$(ls -d $RUN/p*/*/ | grep -E '/p[0-9]+/[^/]+/$'); do grep -q '\"status\": \"completed\"' \$c/status.json && echo \$c; done) && \
  $PY store_report.py --json $RUN/store_report.json \$cases > /dev/null 2>&1; cat $RUN/summary.json" > "$DATA/s1/summary.json"
"${SSH[@]}" "cat $RUN/store_report.json" > "$DATA/s1/store_report.json"
"${SSH[@]}" "cat $RUN/orchestrator.log; cat $RUN/freeze_watch.log 2>/dev/null" > "$DATA/s1/orchestrator.log"
"${SSH[@]}" "cat $SMOKE/chunk_bench.json" > "$DATA/smoke/chunk_bench.json"
"${SSH[@]}" "cat $SMOKE/smoke.json" > "$DATA/smoke/smoke.json"
cp "$HERE/../agentx_3modes_20261031/data/m1/summary.json" "$DATA/ref_m1.json"
cp "$HERE/../agentx_3modes_20261031/data/m2/summary.json" "$DATA/ref_m2.json"
cp "$HERE/../agentx_3modes_20261031/data/m1/store_report.json" "$DATA/ref_m1_store.json"
cp "$HERE/../agentx_3modes_20261031/data/m2/store_report.json" "$DATA/ref_m2_store.json"
cp "$HERE/../agentx_3modes_20261031/data/t0/tp8_8k.json" "$DATA/ref_t0_tp8_8k.json"
cp "$HERE/../agentx_3modes_20261031/data/t0/pp2_8k.json" "$DATA/ref_t0_pp2_8k.json"
echo "collected into $DATA"; cat "$DATA/s1/quick.txt"
