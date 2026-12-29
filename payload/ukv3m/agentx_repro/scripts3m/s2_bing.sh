#!/usr/bin/env bash
# S2 on pair bing: native PP2 smoke + T0 sequence at 8192 (machine check vs pair jia) + 3-minute AgentX.
SCRIPTS=/dockerdata/ukv3m/agentx_repro/scripts3m
SMOKE='"$VLLM_PYTHON" "$AGX_ROOT/scripts3m/smoke_3m.py"'
BENCH='"$VLLM_PYTHON" "$AGX_ROOT/scripts3m/bench_prefill_chunk.py"'
UKV_MAX_BATCHED_TOKENS=8192 bash "$SCRIPTS/run_3m.sh" pair_bing.env "$1" native-pp2-store 4:180 -- "$SMOKE" "$BENCH"
