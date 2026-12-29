#!/usr/bin/env bash
# Restart the single-node TP8 bring-up server on a test node.
set -u
H="${1:-28.12.26.57}"; L="${2:-/dockerdata/m4_runs/M0_tp8_bringup}"
ssh -p 36022 -o StrictHostKeyChecking=no "root@$H" "bash /tmp/killvllm.sh >/dev/null 2>&1; \
rm -rf $L; mkdir -p $L; cd /dockerdata && (setsid nohup bash /dockerdata/m4_scripts/serve_m4.sh base3 8200 $L \
  --tensor-parallel-size 8 --pipeline-parallel-size 1 \
  --max-model-len 32768 --max-num-batched-tokens 2048 --max-num-seqs 16 \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --gpu-memory-utilization 0.85 --watermark 0.05 --enforce-eager \
  > $L/server.log 2>&1 < /dev/null &); sleep 3; echo started"
