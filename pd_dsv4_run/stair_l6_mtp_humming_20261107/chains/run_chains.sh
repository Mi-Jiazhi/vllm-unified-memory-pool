#!/usr/bin/env bash
# Fix ⑫ (swap-AB FP8 GEMM) validation, 2026-11-08: per pair, sequential runs.
cd "$(dirname "$0")/.."
unset RUNNER_ARGS P_PORT
ROOT=/dockerdata/ukv3m/agentx_repro/spec1p1d
TABLE=$ROOT/gemm_tune/swapab_table_h20_tp8.json
PROF="--max-running 136 --profile-at 16,64,68,96,132"
CG12=$(python3 -c 'print("[" + ",".join(str(3*b) for b in range(4, 257, 4)) + "]")')
MTP=(SPEC_METHOD=mtp SPEC_K=2 'SPEC_EXTRA=,"rejection_sample_method":"synthetic","synthetic_acceptance_rates":[0.8,0.41]' D_MOE_BACKEND=humming "D_CG_SIZES=$CG12")
export MAX_TOKENS=65536
case $1 in
  marlin)
    export P_PORT=8101 P=28.12.131.87 D=28.12.25.175
    RUNNER_ARGS="$PROF" bash stair_after.sh l6_marlin_prof_base $P $D l6 D_MOE_BACKEND=marlin D_PROFILER_DIR=$ROOT/traces/l6_marlin_prof_base
    sleep 60
    RUNNER_ARGS="$PROF" bash stair_after.sh l6_marlin_prof_swab $P $D l6 D_MOE_BACKEND=marlin D_PROFILER_DIR=$ROOT/traces/l6_marlin_prof_swab D_SWAPAB_TABLE=$TABLE
    sleep 60
    bash stair_after.sh l6_marlin_swab $P $D l6 D_MOE_BACKEND=marlin D_SWAPAB_TABLE=$TABLE ;;
  hum)
    P=28.12.26.15 D=28.12.25.88
    RUNNER_ARGS="$PROF" bash stair_after.sh l6_hum_prof_base $P $D l6 D_MOE_BACKEND=humming D_PROFILER_DIR=$ROOT/traces/l6_hum_prof_base
    sleep 60
    RUNNER_ARGS="$PROF" bash stair_after.sh l6_hum_prof_swab $P $D l6 D_MOE_BACKEND=humming D_PROFILER_DIR=$ROOT/traces/l6_hum_prof_swab D_SWAPAB_TABLE=$TABLE
    sleep 60
    bash stair_after.sh l6_hum_swab $P $D l6 D_MOE_BACKEND=humming D_SWAPAB_TABLE=$TABLE ;;
  pairA)
    # 131.87, 26.15, 25.88 taken by another workload at 07:43: everything on 25.81 -> 128.37.
    P=28.12.25.81 D=28.12.128.37
    RUNNER_ARGS="$PROF" bash stair_after.sh l6_hum_prof_base $P $D l6 D_MOE_BACKEND=humming D_PROFILER_DIR=$ROOT/traces/l6_hum_prof_base
    sleep 60
    RUNNER_ARGS="$PROF" bash stair_after.sh l6_hum_prof_swab $P $D l6 D_MOE_BACKEND=humming D_PROFILER_DIR=$ROOT/traces/l6_hum_prof_swab D_SWAPAB_TABLE=$TABLE
    sleep 60
    bash stair_after.sh l6_hum_swab $P $D l6 D_MOE_BACKEND=humming D_SWAPAB_TABLE=$TABLE
    sleep 60
    bash stair_after.sh l6_mtp2_hum_swab_r1 $P $D l6mtp "${MTP[@]}" D_SWAPAB_TABLE=$TABLE ;;
  pairA_stairs)
    # l6_hum_swab inherited a stale RUNNER_ARGS (profile at 56, max running 76) and stopped at 56.
    P=28.12.25.81 D=28.12.128.37
    bash stair_after.sh l6_hum_swab_v2 $P $D l6 D_MOE_BACKEND=humming D_SWAPAB_TABLE=$TABLE
    sleep 60
    bash stair_after.sh l6_mtp2_hum_swab_r1 $P $D l6mtp "${MTP[@]}" D_SWAPAB_TABLE=$TABLE ;;
  pairA_gt64)
    # Table limited to M > 64, then a same-session baseline.
    P=28.12.25.81 D=28.12.128.37
    bash stair_after.sh l6_hum_swab_gt64 $P $D l6 D_MOE_BACKEND=humming D_SWAPAB_TABLE=$ROOT/gemm_tune/swapab_table_h20_tp8_gt64.json
    sleep 60
    bash stair_after.sh l6_hum_base_v3 $P $D l6 D_MOE_BACKEND=humming ;;
  pairA_fix13)
    # Fix ⑬ (shared experts joined before the routed kernels) with and without swap-AB.
    P=28.12.25.81 D=28.12.128.37 GT64=$ROOT/gemm_tune/swapab_table_h20_tp8_gt64.json
    RUNNER_ARGS="--max-running 100 --profile-at 64,68,96" bash stair_after.sh l6_hum_swab13_prof $P $D l6 D_MOE_BACKEND=humming \
      D_SWAPAB_TABLE=$GT64 D_SHARED_BEFORE_ROUTED=1 D_PROFILER_DIR=$ROOT/traces/l6_hum_swab13_prof
    sleep 60
    bash stair_after.sh l6_hum_swab13 $P $D l6 D_MOE_BACKEND=humming D_SWAPAB_TABLE=$GT64 D_SHARED_BEFORE_ROUTED=1
    sleep 60
    bash stair_after.sh l6_hum_fix13 $P $D l6 D_MOE_BACKEND=humming D_SHARED_BEFORE_ROUTED=1 ;;
  mtp)
    P=28.12.25.81 D=28.12.128.37
    bash stair_after.sh l6_mtp2_hum_swab $P $D l6mtp "${MTP[@]}" D_SWAPAB_TABLE=$TABLE
    sleep 60
    bash stair_after.sh l6_hum_swab_r2 $P $D l6 D_MOE_BACKEND=humming D_SWAPAB_TABLE=$TABLE ;;
esac
