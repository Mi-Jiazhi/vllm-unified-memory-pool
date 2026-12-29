#!/bin/bash
# PD-disaggregation run for DeepSeek-V4-Flash-FP8, TP=4 each, no DeepGEMM.
# Prefill on GPUs 0-3, Decode (profiled) on GPUs 4-7.
set -e
cd "$(dirname "$0")/.."   # repo root

COMMON_ENV="HF_HUB_OFFLINE=1 \
VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 VLLM_DSV4_USE_DEEP_GEMM_O_PROJ=0 \
VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_WORKER_MULTIPROC_METHOD=spawn"

echo "########## STAGE 1: PREFILL (GPUs 0-3, TP=4) ##########"
rm -rf pd_dsv4_run/kv_storage pd_dsv4_run/output.txt
env $COMMON_ENV CUDA_VISIBLE_DEVICES=0,1,2,3 \
    .vllm/bin/python pd_dsv4_run/pd_prefill.py

echo "########## STAGE 2: DECODE + PROFILE (GPUs 4-7, TP=4) ##########"
rm -rf pd_dsv4_run/decode_trace
env $COMMON_ENV CUDA_VISIBLE_DEVICES=4,5,6,7 \
    .vllm/bin/python pd_dsv4_run/pd_decode_profile.py

echo "########## DONE. Traces: pd_dsv4_run/decode_trace/ ##########"
ls -la pd_dsv4_run/decode_trace/
