#!/usr/bin/env bash
# Repeated store-hit recall trials on one pair: store, engines, proxy, smoke_rep.py, teardown.
# Usage: UKV_TREE_NAME=TREE UKV_MODE_ENV=ENV [SMOKE_TRIALS=N] smoke_rep_only.sh PAIR_FILE RUN_DIR
S=/dockerdata/ukv3m/agentx_repro/scripts3m
export UKV_TREE_NAME=${UKV_TREE_NAME:?set UKV_TREE_NAME}
export SMOKE_TRIALS=${SMOKE_TRIALS:-10}
# shellcheck disable=SC2016
exec bash "$S/run_3m_mtp.sh" "${1:?pair file}" "${2:?run dir}" ukv-store 128:0 -- \
  '"$VLLM_PYTHON" "$AGX_ROOT/scripts3m/smoke_rep.py"'
