#!/usr/bin/env bash
# Sample Python stacks of the decode workers on both hosts while a run hangs.
set -u
HA="${1:?host_a}"; HB="${2:?host_b}"; OUT="${3:-/dockerdata/m4_stacks}"
mkdir -p "$OUT"
for i in 1 2 3; do
  for h in "$HA" "$HB"; do
    ssh -p 36022 -o StrictHostKeyChecking=no "root@$h" '
      PS=/dockerdata/ukv3m/venv_hk0118/bin/py-spy
      for p in $(pgrep -f "VLLM::Worker_PP[01]_TP"); do
        echo "### pid $p $(tr -d "\0" < /proc/$p/comm 2>/dev/null)"
        timeout 40 $PS dump --pid $p 2>&1 | sed -n "3,24p"
      done' > "$OUT/stacks_${h}_$i.txt" 2>&1 &
  done
  wait
  echo "sample $i done"
  sleep 25
done
