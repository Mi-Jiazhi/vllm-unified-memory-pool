#!/usr/bin/env bash
# Torch-profile P on pair jia: ukv-store, then native-pp2-store (same machines,
# same tree headrb1_fix, same serving flags). One cold 64K prefill profiled each.
# Usage: prof_pair.sh RUN_DIR
set -u
R=${1:?run dir}
SCRIPTS=/dockerdata/agentx_repro/scripts3m_prof
HOOK='"$VLLM_PYTHON" /dockerdata/agentx_repro/diag3m/profile_hook.py'
mkdir -p "$R"
for dep in ukv-store native-pp2-store; do
  UKV_TREE_NAME=headrb1_fix UKV_P_PROFILER_DIR="$R/trace_$dep" UKV_P_PROFILER_ITERS=8 \
    UKV_MAX_BATCHED_TOKENS=8192 bash "$SCRIPTS/run_3m.sh" pair_jia.env "$R/$dep" "$dep" 4:0 -- "$HOOK"
done
echo "$(date -Is) prof_pair done" >> "$R/prof_pair.log"
