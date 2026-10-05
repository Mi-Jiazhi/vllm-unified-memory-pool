#!/usr/bin/env bash
set -euo pipefail

cd /dockerdata/vllm-unified-memory-pool

OUTPUT_DIR="${UKV_EDGE_OUTPUT_DIR:-/tmp/trace128-12k-f542-analysis/real-validation-20260930}"
mkdir -p "$OUTPUT_DIR"

export PYTHONPATH="${UKV_EDGE_EXTENSION_LIB:+$UKV_EDGE_EXTENSION_LIB:}/dockerdata/vllm-unified-memory-pool:/dockerdata/.vllm/lib/python3.12/site-packages:/usr/local/lib/python3.12/dist-packages:/usr/local/lib/python3.12/dist-packages/nvidia_cutlass_dsl/python_packages"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/dockerdata/.vllm/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export VLLM_CUDART_SO_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/libcudart.so.13
export HF_HOME=/dockerdata/.cache/huggingface
export NIXL_BACKEND=UCX
export UCX_NET_DEVICES=bond1
export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_IB_HCA=mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8
export NCCL_IB_SL=3
export NCCL_IB_TC=160
export NCCL_IB_TIMEOUT=22
export NCCL_SOCKET_IFNAME=bond1
export CUDA_MPS_PIPE_DIRECTORY="${UKV_EDGE_MPS_PIPE:-/tmp/ukv-mps/pipe}"
export CUDA_MPS_LOG_DIRECTORY="${UKV_EDGE_MPS_LOG:-/tmp/ukv-mps/log}"
export UNIFIED_KV_PD_MPS_PIPE_DIRECTORY="$CUDA_MPS_PIPE_DIRECTORY"
export UNIFIED_KV_PD_MPS_LOG_DIRECTORY="$CUDA_MPS_LOG_DIRECTORY"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0

export UNIFIED_KV_WRITEBACK_EDGE_TRACE=1
export UNIFIED_KV_PEER_FETCH=1
export UNIFIED_KV_CONSERVE_POOL=1
export UNIFIED_KV_WRITEBACK_BG_COPY=1
export UNIFIED_KV_WARM_PAGE_BUDGET=0
export UNIFIED_KV_RESIDENT_PAGE_RATIO="${UKV_EDGE_RESIDENT_RATIO:-0.4}"
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
if [[ -n "${UKV_EDGE_DECODE_EXTRA_ARGS:-}" ]]; then
  export UNIFIED_KV_PD_DECODE_EXTRA_ARGS="$UKV_EDGE_DECODE_EXTRA_ARGS"
else
  export UNIFIED_KV_PD_DECODE_EXTRA_ARGS='--compilation-config {"max_cudagraph_capture_size":512,"cudagraph_mode":"FULL_AND_PIECEWISE"}'
fi
export UNIFIED_KV_PD_PYTHON=/dockerdata/vllm-unified-memory-pool/.venv/bin/python

export UKV_MODE=unified
export BENCH_REQUIRE_HANDOFF=1
export BENCH_PLAN="${UKV_EDGE_BENCH_PLAN:-12000:24:64}"
if [[ "${UKV_EDGE_NSYS:-1}" == "1" ]]; then
  export BENCH_DECODE_NSYS="$OUTPUT_DIR/decode"
  export BENCH_DECODE_NSYS_CAPTURE="${UKV_EDGE_CAPTURE:-1}"
  # 1 = cuda-sw + event trace + graph nodes; graph = graph nodes only.
  export BENCH_DECODE_NSYS_EVENT_TRACE="${UKV_EDGE_EVENT_TRACE:-1}"
  export BENCH_DECODE_NSYS_GRAPH_TRACE="${UKV_EDGE_GRAPH_TRACE:-node}"
else
  unset BENCH_DECODE_NSYS
fi
if [[ "${UKV_EDGE_TORCH_PROFILE:-0}" == "1" ]]; then
  export BENCH_PROFILE_DIR="$OUTPUT_DIR/profile"
  export BENCH_PROFILE_WITH_STACK=true
fi
export BENCH_LOG_DIR="$OUTPUT_DIR"
export BENCH_OUTPUT_FILE="$OUTPUT_DIR/bench.json"

.venv/bin/python -c 'import unified_kv_lru; print("writeback_extension=" + unified_kv_lru.__file__)'
bash pd_dsv4_run/bench_pd_ttft_tpot.sh
