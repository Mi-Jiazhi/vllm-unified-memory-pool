#!/usr/bin/env bash
# spy_window.sh RUN_DIR OUT_DIR: once RUN_DIR's case enters the profiling
# window, sample P's EngineCore and worker TP0 with py-spy for 360 s
# (non-blocking, idle frames included, per thread).
set -u
RUN=$1; OUT=$2; mkdir -p "$OUT"
SPY=/dockerdata/vllm-unified-memory-pool/.venv/bin/py-spy
C=$RUN/ukv_store_p128/ukv_store_p128
until grep -q "Profiling:" "$C/client.log" 2>/dev/null; do sleep 10; done
EC=$(grep -m1 -oE "EngineCore pid=[0-9]+" "$C/prefill.log" | cut -d= -f2)
W0=$(grep -m1 -oE "Worker_TP0_EP0 pid=[0-9]+" "$C/prefill.log" | cut -d= -f2)
echo "$(date -Is) engine=$EC worker0=$W0" > "$OUT/pids"
"$SPY" record --nonblocking --idle --threads --rate 20 --duration 360 --format raw -o "$OUT/engine.txt" --pid "$EC" > "$OUT/engine.log" 2>&1 &
"$SPY" record --nonblocking --idle --threads --rate 20 --duration 360 --format raw -o "$OUT/worker0.txt" --pid "$W0" > "$OUT/worker0.log" 2>&1 &
wait
echo "$(date -Is) done" >> "$OUT/pids"
