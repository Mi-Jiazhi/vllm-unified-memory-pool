#!/bin/bash
# True PD-disaggregation for DeepSeek-V4-Flash-FP8 using NixlConnector.
#   Prefill (kv_producer) on GPUs 0-3, TP=4
#   Decode  (kv_consumer) on GPUs 4-7, TP=4  <- profiled
#   Toy proxy routes prefill->decode.
# NixlConnector implements SupportsHMA, so the hybrid KV manager stays ON and
# the DeepSeek V4 sparse-MLA block_size=8 requirement is satisfied.
# No DeepGEMM anywhere (Triton MoE + Triton FP8 linear + bf16 o_proj).
set -xe
cd "$(dirname "$0")/.."   # repo root
REPO=$(pwd)

# The corporate http(s)_proxy hijacks curl to localhost; bypass it entirely.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="localhost,127.0.0.1"
export NO_PROXY="localhost,127.0.0.1"
CURL="curl --noproxy '*' -s"

MODEL=/dockerdata/.cache/huggingface/hub/models--sgl-project--DeepSeek-V4-Flash-FP8/snapshots/ae01d80c06cdfe30581edfd0e1c5449dc7ed7f17
PY=$REPO/.vllm/bin/python
VLLM=$REPO/.vllm/bin/vllm
TRACE_DIR=$REPO/pd_dsv4_run/nixl_decode_trace_cudagraph
rm -rf "$TRACE_DIR"; mkdir -p "$TRACE_DIR"

# no-DeepGEMM + offline weights, shared by both instances
COMMON_ENV="HF_HUB_OFFLINE=1 \
VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=0 \
VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
UCX_NET_DEVICES=all VLLM_KV_CACHE_LAYOUT=HND"

# CUDA graph ENABLED: no --enforce-eager. DeepSeek V4 auto-uses breakable
# cudagraph. torch.compile (Inductor) stays off by model design
# (VLLM_USE_BREAKABLE_CUDAGRAPH=1 -> compilation mode=NONE).
# Fixes from earlier attempts:
#  - default capture went up to batch 512 (51 graphs) -> graph pool left no room
#    for KV cache (OOM). We drive concurrency 16, so cap capture sizes small.
#  - FULL decode-graph capture crashed the custom all-reduce kernel
#    (custom_all_reduce.cuh:455 illegal memory access) on TP=4. So:
#      * force cudagraph_mode=PIECEWISE (PIECEWISE capture succeeded; FULL died)
#      * --disable-custom-all-reduce (use NCCL all-reduce, graph-capture safe)
DSV4_ARGS="--trust-remote-code --tokenizer-mode deepseek_v4 \
--moe-backend triton --linear-backend triton --kv-cache-dtype fp8 \
--tensor-parallel-size 4 --enable-expert-parallel \
--gpu-memory-utilization 0.95 --max-model-len 8192 \
--dynamic-sparse-token-budget 0 \
--disable-custom-all-reduce \
-cc.cudagraph_mode=PIECEWISE \
--cudagraph-capture-sizes 1 2 4 8 16 24 32"

KV_P='{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
KV_D='{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'

trap 'echo "cleanup"; pkill -f "vllm serve" || true; pkill -f toy_proxy_server || true' EXIT

echo "########## PREFILL (kv_producer) GPUs 0-3 ##########"
env $COMMON_ENV CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_NIXL_SIDE_CHANNEL_PORT=5559 \
    $VLLM serve $MODEL --port 8100 $DSV4_ARGS \
    --kv-transfer-config "$KV_P" > /tmp/nixl_cg_prefill.log 2>&1 &

echo "########## DECODE (kv_consumer, profiled) GPUs 4-7 ##########"
# Record more decode steps; warmup 2 discards ramp-up. max_iterations auto-stops.
env $COMMON_ENV CUDA_VISIBLE_DEVICES=4,5,6,7 VLLM_NIXL_SIDE_CHANNEL_PORT=5659 \
    $VLLM serve $MODEL --port 8200 $DSV4_ARGS \
    --kv-transfer-config "$KV_D" \
    --profiler-config.profiler=torch \
    --profiler-config.torch_profiler_dir="$TRACE_DIR" \
    --profiler-config.wait_iterations=0 \
    --profiler-config.warmup_iterations=2 \
    --profiler-config.active_iterations=30 \
    --profiler-config.max_iterations=30 > /tmp/nixl_cg_decode.log 2>&1 &

wait_server() { timeout 1800 bash -c "until curl --noproxy '*' -s 127.0.0.1:$1/v1/completions >/dev/null 2>&1; do sleep 5; done"; }
echo "waiting prefill(8100)..."; wait_server 8100
echo "waiting decode(8200)...";  wait_server 8200

echo "########## PROXY :8192 ##########"
$PY tests/v1/kv_connector/nixl_integration/toy_proxy_server.py --port 8192 \
    --prefiller-hosts 127.0.0.1 --prefiller-ports 8100 \
    --decoder-hosts 127.0.0.1 --decoder-ports 8200 > /tmp/nixl_cg_proxy.log 2>&1 &
sleep 8

echo "########## START CONTINUOUS LOAD (vllm bench serve -> proxy) ##########"
# High concurrency + long output + ignore-eos keeps the decode queue saturated
# for the whole profiling window, so the profiler records real decode steps
# (not idle steps). Runs in the background; we bracket the decode profiler
# after the decode queue has ramped up.
env $COMMON_ENV $VLLM bench serve \
    --backend vllm \
    --base-url http://127.0.0.1:8192 \
    --model $MODEL \
    --dataset-name random \
    --random-input-len 1024 \
    --random-output-len 512 \
    --num-prompts 200 \
    --max-concurrency 16 \
    --ignore-eos \
    --seed 0 > /tmp/nixl_cg_bench.log 2>&1 &
BENCH_PID=$!

echo "########## WAIT FOR DECODE QUEUE TO SATURATE ##########"
# Wait until the decode instance reports Running reqs > 0 (steady-state decode).
timeout 300 bash -c '
  until grep -qE "Running: [1-9][0-9]* reqs" /tmp/nixl_cg_decode.log 2>/dev/null; do
    sleep 2
  done' && echo "decode is in steady-state" || echo "warn: never saw running reqs"
sleep 5   # let it settle into pure decode

echo "########## START PROFILE (decode) ##########"
curl --noproxy '*' -s -X POST http://127.0.0.1:8200/start_profile
# active_iterations=30 + max_iterations=30 -> auto-stops after 30 recorded steps.
# Give it enough wall-time to advance through 30 decode iterations.
sleep 20
echo "########## STOP PROFILE (decode) ##########"
curl --noproxy '*' -s -X POST http://127.0.0.1:8200/stop_profile

echo "########## LET BENCH FINISH (or kill after grace) ##########"
sleep 10
kill $BENCH_PID 2>/dev/null || true

echo "########## DONE. bench summary: ##########"
tail -30 /tmp/nixl_cg_bench.log
echo "########## traces: ##########"
ls -la "$TRACE_DIR"

