#!/usr/bin/env bash
# Sync the worktree into the local runtime tree and push the python sources
# to the Mistral test nodes.
set -euo pipefail
T=/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4
HOSTS="${HOSTS:-28.12.26.57 28.12.131.79 28.12.129.205}"
python3 /dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/sync_tree.py \
  /dockerdata/wt-ukv-mistral4/vllm "$T/vllm"
cd "$T" && tar czf /dockerdata/tmp_m4_py.tgz \
  --exclude='*.so' --exclude='*.so.*' --exclude=third_party --exclude=vllm-rs \
  --exclude=__pycache__ --exclude='vllm_flash_attn/cute' \
  --exclude='vllm_flash_attn/layers' --exclude='vllm_flash_attn/ops' \
  vllm vllm/v1/worker/libpp_token_ring_native.so
for h in $HOSTS; do
  (scp -q -P 36022 -o StrictHostKeyChecking=no /dockerdata/tmp_m4_py.tgz "root@$h:/dockerdata/" &&
   ssh -p 36022 -o StrictHostKeyChecking=no "root@$h" \
     "tar xzf /dockerdata/tmp_m4_py.tgz -C $T && \
      rm -rf \"\${VLLM_CACHE_ROOT:-\$HOME/.cache/vllm}/modelinfos\" && echo pushed") 2>&1 | sed "s/^/[$h] /" &
done
wait
