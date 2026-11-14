#!/usr/bin/env bash
# One host pair of the 64-card Unified KV + MTP 4P4D run (run on the pair's A host):
# store, MPS, P and D (PP2 x TP4, stage k on host k), the pair proxy, then the hooks:
# smoke_3m.py, and pair_hold.sh, which samples P / D and holds the pair until STOP.
# Usage: UKV_TREE_NAME=ppbmtp1 [UKV_MODE_ENV=common_nomtp.env] pair_up.sh PAIR_FILE RUN_DIR STOP_FILE
set -u
S=/dockerdata/ukv3m/agentx_repro/scripts3m
PAIR=${1:?pair file}; RUN=${2:?run dir}; STOP=${3:?stop file}
export UKV_TREE_NAME=${UKV_TREE_NAME:?set UKV_TREE_NAME}
exec bash "$S/run_3m_mtp.sh" "$PAIR" "$RUN" ukv-store 128:0 -- \
  '"$VLLM_PYTHON" "$AGX_ROOT/scripts3m/smoke_3m.py"' "bash $S/pair_hold.sh $STOP"
