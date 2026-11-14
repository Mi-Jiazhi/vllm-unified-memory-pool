#!/usr/bin/env bash
# Two pure Store-Prefill engines (P_a on GPUs 0-3 :8100, P_b on GPUs 4-7 :8101,
# each PP2 x TP4 across PAIR_A + PAIR_B, 78/78 SMs, no MPS) for 5P3D deployments.
# Usage: UKV_TREE_NAME=hg12 [UKV_MODE_ENV=...] pair_up_2p.sh PAIR_FILE RUN_DIR STOP_FILE
set -u
S=/dockerdata/ukv3m/agentx_repro/scripts3m
PAIR=${1:?pair file}; RUN=${2:?run dir}; STOP=${3:?stop file}
export UKV_TREE_NAME=${UKV_TREE_NAME:?set UKV_TREE_NAME}
exec bash "$S/run_3m_mtp.sh" "$PAIR" "$RUN" ukv-2p-store 128:0 -- \
  "bash $S/pair_hold_2p.sh $STOP"
