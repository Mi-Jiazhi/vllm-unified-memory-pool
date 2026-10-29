#!/usr/bin/env bash
# N1 smoke 1 (PLAN_unified_kv_pp_2node.md §5.5): one plain engine (Flash,
# PP2 x TP4 over A and B, no KV connector) on GPU 0-3 of each host, three
# requests. Checks that B's headless stage comes up on B's GPU 0-3, the head
# logs world_size=8 / local_world_size=4, and the per-GPU memory.
#   A: smoke_single_engine.sh <out>
#   B: NODE_RANK=1 smoke_single_engine.sh <out>   (started by A)
set -euo pipefail
ROOT=/dockerdata/vllm-unified-memory-pool
HERE="$ROOT/pd_dsv4_run/unified_kv_pp_2node"
NODE_RANK="${NODE_RANK:-0}"
OUT="${1:?out dir}"
source "$HERE/env_2node.sh"
export "${NET_ENV[@]}"
TREE=/dockerdata/agentx_repro/trees/headpp4
MODEL=/dockerdata/.cache/huggingface/hub/models--sgl-project--DeepSeek-V4-Flash-FP8/snapshots/ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17
PY="$ROOT/.venv/bin/python"
cd "$TREE"
export PYTHONPATH="$TREE:${TREE}_ext"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="localhost,127.0.0.1,$A_IP,$B_IP" NO_PROXY="localhost,127.0.0.1,$A_IP,$B_IP"
export HF_HOME=/dockerdata/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=0
export VLLM_DEEP_GEMM_WARMUP=skip VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=90
export VLLM_KV_CACHE_LAYOUT=HND UNIFIED_KV=0 PYTHONHASHSEED=0
export UNIFIED_KV_CONSERVE_POOL=0 UNIFIED_KV_PEER_FETCH=0
mkdir -p "$OUT"

ARGS=(serve "$MODEL" --trust-remote-code --tokenizer-mode deepseek_v4
  --linear-backend triton --kv-cache-dtype fp8 --enable-expert-parallel
  --distributed-executor-backend mp --no-enable-prefix-caching
  --max-model-len 49152 --dynamic-sparse-token-budget 0
  --moe-backend triton --hf-overrides '{"expert_dtype":"fp8"}'
  --max-num-seqs 128 --pipeline-parallel-size 2 --tensor-parallel-size 4
  --gpu-memory-utilization 0.9 --device-ids 0,1,2,3 --enforce-eager
  --nnodes 2 --node-rank "$NODE_RANK" --master-addr "$A_IP" --master-port "$P_MASTER_PORT")
if [[ "$NODE_RANK" == "0" ]]; then
  ARGS+=(--port 8100); LOG="$OUT/engine.log"
else
  ARGS+=(--headless); LOG="$OUT/engine_b.log"
fi
source "$ROOT/pd_dsv4_run/numa_bind.sh"
pd_numa_launch NUMA prefill "" 0,1,2,3
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_HOME=/usr/local/cuda setsid "${NUMA[@]}" \
  "$PY" -m vllm.entrypoints.cli.main "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null &
PID=$!
if [[ "$NODE_RANK" != "0" ]]; then
  echo "$PID" > "$OUT/b.pgid"
  exit 0
fi

stop_all() {
  set +e
  kill "$PID" 2>/dev/null
  $SSH_B "kill -TERM -- -\$(cat $OUT/b.pgid) 2>/dev/null; for i in \$(seq 90); do pgrep -s \$(cat $OUT/b.pgid) >/dev/null || break; sleep 1; done; pkill -KILL -s \$(cat $OUT/b.pgid); true"
  wait "$PID" 2>/dev/null
  $SSH_B "cat $OUT/engine_b.log" > "$OUT/engine_b.log"
}
trap stop_all EXIT
$SSH_B "mkdir -p $OUT && NODE_RANK=1 bash $HERE/smoke_single_engine.sh $OUT"
deadline=$((SECONDS + 1800))
until curl --noproxy '*' -fsS http://127.0.0.1:8100/health >/dev/null 2>&1; do
  (( SECONDS < deadline )) || { echo "engine not ready in time" >&2; exit 1; }
  kill -0 "$PID" 2>/dev/null || { echo "head engine exited" >&2; exit 1; }
  sleep 5
done
echo "$(date -Is) engine ready"
{
  echo "--- A GPU"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
  echo "--- B GPU"; $SSH_B "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader"
} | tee "$OUT/gpu_mem.txt"
for i in 1 2 3; do
  curl --noproxy '*' -fsS --max-time 600 http://127.0.0.1:8100/v1/completions \
    -H 'Content-Type: application/json' \
    -d "{\"model\": \"$MODEL\", \"prompt\": \"Question $i: what is $i plus $i? Answer:\", \"max_tokens\": 24, \"temperature\": 0}" \
    | tee -a "$OUT/responses.jsonl"
  echo | tee -a "$OUT/responses.jsonl"
done
grep -E "DP group leader|Model loading took|Available KV cache memory|GPU KV cache size" "$OUT/engine.log" | cut -c1-260 || true
