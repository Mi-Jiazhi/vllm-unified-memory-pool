#!/usr/bin/env bash
# Alternating A/B for per-partition admission lanes, at bs=32.
#
#   base  : today's behaviour — one worker thread, one stream
#   lanes : one worker thread/stream per staging arena partition
#
# PRIMARY METRIC IS THE kind=layer DRAIN WAIT, NOT tok/s.
#
# `steady tok/s` carries a confound that swamps the effect: the bench samples 32
# concurrent requests from a 12-prompt pool, so the generated token count varies
# 15% run to run (37557..43130) while wall time barely moves (156.8..161.7s).
# Two rounds of base alone spanned 668.5..744.7 tok/s — an 11% spread around a
# 6% effect.
#
# The drain wait must be read per kind, and as a TRIMMED MEAN, not a percentile
# and not a plain mean. `kind=layer` (full=False) is the main thread's blocking
# behind the worker, which is what lanes change; `kind=step` (full=True) waits out
# cudaEventSynchronize.
#
# Why the trimmed mean specifically. The distribution is heavy-tailed
# (p99/p50 = 3.4) and lanes act on the tail: an 8-step trace of the same change
# showed wait_copies_on_stream falling 40% in AGGREGATE while its p50 fell only
# 25%, and a first pass that compared p50 alone (587 vs 578us) wrongly called the
# change a no-op. A plain mean is no good either: a run's first drain blocks
# through peer-fetch negotiation for ~76.8 SECONDS, which over 39k samples put
# ~1970us into a 2700us "average". Dropping the top 1% removes that one outlier
# and keeps the rest of the tail, which is where the stalls are.
#
# The two workloads disagreed and are NOT interchangeable: this A/B runs
# run_unified_kv_pd_longbench.sh (throughput mode, thousands of drains) while the
# trace ran bench_pd_ttft_tpot.sh (32 requests x 128 tokens, ~150 drains, plus
# profiler overhead). Reconcile on the aggregate metric before concluding.
#
# The early inputs-ready edge is deliberately NOT a variable here. Its mechanism
# is confirmed by test_early_inputs_ready_mark_is_layer_scoped, but the edge can
# only skip the mark/count/publish/map kernels (~34us of GPU time) out of a
# `sync` phase that measures 270-390us of GPU lag, and an A/B moved neither
# `sync` nor tok/s beyond the rank-to-rank spread.
#
# Arms are interleaved within one invocation because cross-session comparison is
# not trustworthy here: identical binaries have shown 268ms vs 305ms
# execute_model across sessions. Rounds are separated by a sleep so the previous
# session's ports are released; without it the next launch dies with
# "port 8100 never became ready".
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ROOT="pd_dsv4_run/ab_lanes_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$ROOT"
echo "output dir: $ROOT"

run_arm() {
  local name="$1" early="$2" workers="$3" partitions="$4"
  echo "=== $name (early=$early workers=$workers partitions=$partitions) ==="
  local t0 t_wall rc=0
  t0=$(date +%s)
  # Hard timeout per arm. A healthy arm is ~160s of bench plus ~120s of startup.
  # One arm has been seen wedge the whole campaign for 30min: its regression died
  # early and the decode API server then hung in "Waiting for connections to
  # close" during teardown, so the remaining arms never ran. --kill-after
  # escalates if the launch script's own EXIT trap is what is stuck.
  OUT="$ROOT/$name" \
    UNIFIED_KV_ADMISSION_EARLY_INPUTS_READY="$early" \
    UNIFIED_KV_ADMISSION_WORKERS="$workers" \
    UNIFIED_KV_STAGING_PARTITIONS="$partitions" \
    timeout --kill-after=60 900 \
    bash pd_dsv4_run/ab_admission_bs32.sh > "$ROOT/$name.out" 2>&1 || rc=$?
  t_wall=$(( $(date +%s) - t0 ))

  local tps
  tps=$(grep -oE "steady=[0-9.]+" "$ROOT/$name/bench.log" 2>/dev/null |
        tail -1 | cut -d= -f2)
  if [[ -z "$tps" ]]; then
    # No result line: the arm died. Say so explicitly rather than leaving a blank
    # that reads like a zero, and keep the tail where it can be found. One arm in
    # 15 died this way with no traceback and no matching OOM record.
    printf '%-12s DIED rc=%s wall=%ss (tail in %s.died)\n' \
      "$name" "$rc" "$t_wall" "$name" | tee -a "$ROOT/summary.txt"
    tail -30 "$ROOT/$name.out" > "$ROOT/$name.died"
    sleep 60
    return
  fi

  {
    # wall is reported so a run that completed but crawled is screenable: one
    # arm returned a valid tps of 324 with wall 235s against a normal 158s, and
    # its admission metrics were clean, i.e. the stall was outside admission.
    printf '%-12s ' "$name"
    printf 'tps=%-8s wall=%-5ss ' "$tps" "$t_wall"
    # Average EVERY window, not the last one per rank. `tail -4` looks like
    # "one line per rank" but is really a 500-sample snapshot at one instant of
    # the run, and it disagreed badly with the run average: snapshots put
    # layer_tm at 626 vs 571 (-8.8%) where the full average gives 751 vs 659
    # (-12.2%), and they inverted the sign of the step_tm delta entirely.
    # Averaging all ~296 windows also tightens round-to-round reproducibility
    # from ~10% to 0.3%.
    for kind in layer step; do
      printf '%s_tm=%s ' "$kind" \
        "$(grep -E "drain timing: kind=$kind" "$ROOT/$name/decode.log" \
             2>/dev/null | grep -oE "trimmed_mean=[0-9.]+" | cut -d= -f2 |
           awk '{s+=$1; n++} END {if (n) printf "%.1fus(n=%d)", s/n, n*500}')"
    done
    echo
  } | tee -a "$ROOT/summary.txt"
  grep -E "ukv-admission (process|drain)" "$ROOT/$name/decode.log" 2>/dev/null \
    | tail -8 | sed "s|^|$name |" >> "$ROOT/phases.txt"
  sleep 60
}

# Two rounds suffice on the drain trimmed_mean: its window-to-window spread
# within a rank is ~2%, so a real effect is visible at n=2 — but only for arms
# that did not DIE or crawl, so screen the wall column before comparing.
# tok/s is reported alongside but cannot decide anything at this effect size.
#
# PARTITIONS is pinned to 3 in BOTH arms, so lanes is the only variable. It has
# to be set explicitly: the default is 2 (staging_registry.py:430) and no bench
# script overrides it, which silently capped an earlier "3 lane" run at two
# active lanes — partition % 3 only ever yields {0,1}, so lane 2 idled and the
# effective concurrency was 2. The `lanes=N` and per-lane `n=` fields on the
# ukv-admission process lines are how to confirm all three lanes got work.
PARTITIONS="${UNIFIED_KV_STAGING_PARTITIONS:-3}"
for round in 1 2; do
  run_arm "r${round}_base"  0 1 "$PARTITIONS"
  run_arm "r${round}_lanes" 0 3 "$PARTITIONS"
done

echo "=== summary ==="
cat "$ROOT/summary.txt"
