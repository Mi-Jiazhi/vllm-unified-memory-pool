#!/usr/bin/env bash
# GLM-5.1-FP8 1P1D TP8 (layout A2) on group GROUP, run on the group head: the
# HiSparse round's serving config (PR #53592 tree, NIXL, MTP k=2, store) with
# DeepGEMM MoE on P and D, one AgentX case per CASE, and the smoke checks
# (smoke_3m.py through P0 -> D0) as the hook, so a failed check stops the case
# before AIPerf. Extra ENV=VALUE args go to UKV_OVERRIDE_ENV (MAIN_D_HISPARSE=1).
# No retention interval: GLM-5.1 has no sliding-window group, and the PR tree
# rejects a non-zero interval without one. Store lease 60 s: GLM's KV is not
# compressed, and P's store read of a 170K-token prefix (~11 GB per TP rank)
# can outlast the master's 10 s default lease, which fails the request.
# Usage (on the head): glm51_1p1d.sh GROUP RUN_DIR LABEL CASE [ENV=VALUE ...]
set -u
cd /dockerdata/ukv3m/agentx_repro
GROUP=${1:?group}; RUN=${2:?run dir}; LABEL=${3:?label}; CASE=${4:?case}; shift 4
SC=/dockerdata/ukv3m/agentx_repro/scripts12n
GLM=/dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8/snapshots/f396cf805182f4ca10fa675e1a99815b3ca384db
HS=/dockerdata/.vllm_hisparse
export UKV_OVERRIDE_ENV="UKV_STACK=main MODEL_PATH=$GLM MAIN_MODEL_KIND=glm51
  MAIN_TREE=$HS/lib/python3.12/site-packages MAIN_PYTHON=$HS/bin/python MAIN_VLLM_PYTHON=$HS/bin/python
  MAIN_HS_RUNTIME=/dockerdata/hisparse_run MAIN_PD_TRANSPORT=nixl MAIN_RUNNER_V2=1
  MAIN_SPEC_METHOD=mtp MAIN_SPEC_K=2 MAIN_P_MOE=deep_gemm MAIN_D_MOE=deep_gemm
  MAIN_D_MAX_BATCHED_TOKENS=2048 AGX_STORE_POOL=1800GB AGX_BURST_PHASE_STARTS=1 STORE_DROP_CACHES=1
  STORE_LEASE_TTL=60000 $*"
export RUN_LAYOUT=A2 RUN_LABEL=$LABEL
exec bash "$SC/run_group.sh" "$GROUP" "$RUN" "$CASE" -- \
  "mkdir -p \"\$CASE_DIR/p0\" && CASE_DIR=\"\$CASE_DIR/p0\" SMOKE_ROUTE=0,0 \"\$VLLM_PYTHON\" $SC/smoke_3m.py"
