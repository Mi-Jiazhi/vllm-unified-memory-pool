#!/usr/bin/env bash
# One smoke check of a pair: store, engines, proxy, smoke_3m.py, then teardown.
# Usage: UKV_TREE_NAME=TREE UKV_MODE_ENV=ENV smoke_only.sh PAIR_FILE RUN_DIR
S=/dockerdata/ukv3m/agentx_repro/scripts3m
export UKV_TREE_NAME=${UKV_TREE_NAME:?set UKV_TREE_NAME}
# shellcheck disable=SC2016
exec bash "$S/run_3m_mtp.sh" "${1:?pair file}" "${2:?run dir}" ukv-store 128:0 -- \
  '"$VLLM_PYTHON" "$AGX_ROOT/scripts3m/smoke_3m.py"'
