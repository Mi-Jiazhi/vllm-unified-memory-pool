#!/usr/bin/env bash
set -uo pipefail

AGX=/dockerdata/ukv3m/agentx_repro
SCRIPTS=$AGX/scripts3m
RUNS4=$AGX/runs4p4d
RUNS12=$AGX/runs12n
PY_HK=/dockerdata/ukv3m/venv_hk0118/bin/python
HOSTS="28.12.27.89 28.12.130.156 28.12.25.24 28.12.131.237 28.12.131.123 28.12.24.176 28.12.129.138 28.12.26.16"

clean_cluster() {
  echo "$(date -Is) [clean_cluster] cleaning all 8 GROUP_S nodes..."
  for h in $HOSTS; do
    ssh -p 36022 -o BatchMode=yes -o StrictHostKeyChecking=no root@"$h" '
      /tmp/killvllm.sh >/dev/null 2>&1 || true
      pkill -f "mooncake_client|mooncake_master|ukv_pair_proxy|run_case_3m|pair_up" 2>/dev/null || true
      sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
    ' &
  done
  wait
  sleep 5
}

# ---------------------------------------------------------------------------
# Track 1: 5P3D UKV (hg16 + venv_hk0118) — P320 & P384
# ---------------------------------------------------------------------------
cd "$SCRIPTS"
for P in 320 384; do
  clean_cluster
  TAG="ukvhg16_nixlspec_8nic_5p3d_p${P}_20261117"
  echo "$(date -Is) === START 5P3D UKV hg16 P${P} ($TAG) ==="
  "$PY_HK" run_pairs.py \
    --tag "$TAG" \
    --parallel "$P" \
    --duration 1800 \
    --grace 600 \
    --tree hg16 \
    --mode-env common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp_v3_nixlspec_8nic_hg16.env \
    --pairs g1:28.12.27.89:28.12.130.156 g2:28.12.25.24:28.12.131.237 g3:28.12.131.123:28.12.24.176 \
    --helper-pairs g4:28.12.129.138:28.12.26.16 \
    --helper-mode import \
    --helper-hop-overhead-tokens 0 \
    --helper-max-compute-inflight 10 \
    --helper-max-lease-inflight 36 \
    --front-proxy ukv_pair_proxy_rs.py \
    --shared-store-host 28.12.27.89 \
    --prefill-routing token_aware \
    --decode-token-soft-cap 5000000 \
    --handoff-inflight-soft-cap 12 \
    --burst \
    > "$RUNS4/${TAG}.driver.log" 2>&1
  echo "$(date -Is) === END 5P3D UKV hg16 P${P} exit=$? ==="
done

# ---------------------------------------------------------------------------
# Track 2: 4P4D UKV (hg16 + venv_hk0118) — P320 & P384
# ---------------------------------------------------------------------------
cd "$SCRIPTS"
for P in 320 384; do
  clean_cluster
  TAG="ukvhg16_nixlspec_8nic_4p4d_p${P}_20261117"
  echo "$(date -Is) === START 4P4D UKV hg16 P${P} ($TAG) ==="
  "$PY_HK" run_pairs.py \
    --tag "$TAG" \
    --parallel "$P" \
    --duration 1800 \
    --grace 600 \
    --tree hg16 \
    --mode-env common_mtp_burst_oobnp_s256_fullstack_wf4k_cg288_nixlspec_8nic_hg16.env \
    --pairs g1:28.12.27.89:28.12.130.156 g2:28.12.25.24:28.12.131.237 g3:28.12.131.123:28.12.24.176 g4:28.12.129.138:28.12.26.16 \
    --front-proxy ukv_pair_proxy_rs.py \
    --shared-store-host 28.12.27.89 \
    --prefill-routing token_aware \
    --decode-token-soft-cap 5000000 \
    --handoff-inflight-soft-cap 12 \
    --burst \
    > "$RUNS4/${TAG}.driver.log" 2>&1
  echo "$(date -Is) === END 4P4D UKV hg16 P${P} exit=$? ==="
done

# ---------------------------------------------------------------------------
# Track 3: 4P4D PR #53592 + NIXL Baseline — P320 & P384
#   (Note: P320 already archived at pr53592_nixl_4p4d_p320_20261115; run 384:1800 + 320:1800)
# ---------------------------------------------------------------------------
clean_cluster
cd "$AGX"
RUN_DIR="$RUNS12/pr53592_nixl_4p4d_gate2_20261117"
echo "$(date -Is) === START 4P4D PR #53592 + NIXL Baseline P384 & P320 ($RUN_DIR) ==="
UKV_OVERRIDE_ENV="UKV_STACK=main MAIN_PD_TRANSPORT=nixl MAIN_EP=0 MAIN_P_GPU_MEM_UTIL=0.90 MAIN_D_GPU_MEM_UTIL=0.90 MAIN_RUNNER_V2=1 MAIN_SPEC_METHOD=mtp MAIN_SPEC_K=2 MAIN_P_MOE=humming MAIN_D_MOE=humming MAIN_P_W4A8=1 MAIN_D_W4A8=1 MAIN_D_MAX_BATCHED_TOKENS=2048 MAIN_RETENTION=2048 MAIN_RETENTION_CLI=1 MAIN_HUMMING_GEMM_TYPE=indexed MAIN_TREE=/dockerdata/.vllm_hisparse/lib/python3.12/site-packages MAIN_PYTHON=/dockerdata/.vllm_hisparse/bin/python MAIN_VLLM_PYTHON=/dockerdata/.vllm_hisparse/bin/python MAIN_HS_RUNTIME=/dockerdata/hisparse_run AGX_STORE_POOL=1800GB AGX_BURST_PHASE_STARTS=1 STORE_DROP_CACHES=1" \
  RUN_LAYOUT=A8m RUN_LABEL=pr53592_nixl_4p4d_base \
  bash scripts12n/run_group.sh S "$RUN_DIR" 384:1800 320:1800
echo "$(date -Is) === ALL GATE 2 64-CARD RUNS COMPLETED exit=$? ==="
