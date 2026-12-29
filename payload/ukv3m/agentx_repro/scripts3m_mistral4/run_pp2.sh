#!/usr/bin/env bash
# Single-node PP2 x TP4 (35,37) bring-up of the Mistral-Large-4 port.
set -u
H="${1:?host}"; L="${2:-/dockerdata/m4_runs/M0_pp2tp4}"
ssh -p 36022 -o StrictHostKeyChecking=no "root@$H" "bash /tmp/killvllm.sh >/dev/null 2>&1; \
rm -rf $L; mkdir -p $L; cd /dockerdata && (setsid nohup env VLLM_PP_LAYER_PARTITION=35,37 \
  bash /dockerdata/m4_scripts/serve_m4.sh base3 8200 $L \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 \
  --max-model-len 32768 --max-num-batched-tokens 2048 --max-num-seqs 16 \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --gpu-memory-utilization 0.85 --watermark 0.05 --enforce-eager \
  > $L/server.log 2>&1 < /dev/null &); sleep 3; echo started"
