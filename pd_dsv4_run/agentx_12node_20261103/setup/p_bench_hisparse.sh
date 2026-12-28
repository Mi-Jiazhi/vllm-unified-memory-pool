#!/usr/bin/env bash
# Standalone TP8 P on the PR #53592 tree with the formal round's P args (no KV transfer),
# then bench_prefill_chunk.py against it. Usage: p_bench_hisparse.sh humming|marlin
set -u
ARM=${1:?humming|marlin}
OUT=/tmp/pbench_$ARM
mkdir -p "$OUT/parts"
MODEL=/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1
SCRIPTS_DIR=$(cd "$(dirname "$0")/../scripts12n" && pwd)
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_SERVER_DEV_MODE=1 VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 PYTHONHASHSEED=0 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_PORT=20000
export NCCL_SOCKET_IFNAME=bond1 NCCL_IB_GID_INDEX=3
export LD_LIBRARY_PATH=/dockerdata/hisparse_run/lib PATH=/dockerdata/hisparse_run/gccshim:$PATH
export DG_JIT_CACHE_DIR=/dockerdata/hisparse_run/dg_cache DG_CACHE_DIR=/dockerdata/hisparse_run/dg_cache
MOE=()
[[ $ARM == marlin ]] && MOE=(--moe-backend marlin)
/dockerdata/.vllm_hisparse/bin/python -m vllm.entrypoints.cli.main serve "$MODEL" --served-model-name dsv4-flash \
  --trust-remote-code --reasoning-parser deepseek_v4 --kv-cache-dtype fp8_ds_mla --max-model-len 262144 \
  --enable-chunked-prefill --tensor-parallel-size 8 --seed 42 --no-enable-log-requests --host 0.0.0.0 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}' \
  --enable-expert-parallel --prefix-cache-retention-interval 2048 --port 8100 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --gpu-memory-utilization 0.90 --max-num-seqs 128 --enforce-eager "${MOE[@]}" \
  > "$OUT/parts/p0_r0.log" 2>&1 &
for _ in $(seq 360); do
  curl -s -o /dev/null -w '%{http_code}' --noproxy '*' http://127.0.0.1:8100/health 2>/dev/null | grep -q 200 && break
  sleep 5
done
echo "$(date -Is) server up"
P_URL=http://127.0.0.1:8100 CASE_DIR=$OUT /dockerdata/.vllm_hisparse/bin/python \
  "$SCRIPTS_DIR/bench_prefill_chunk.py" > "$OUT/bench.log" 2>&1
echo "$(date -Is) bench exit $?"
