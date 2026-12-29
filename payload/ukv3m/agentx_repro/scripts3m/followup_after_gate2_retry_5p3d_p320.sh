#!/usr/bin/env bash
set -uo pipefail

# Wait until PID 1354896 (run_gate2_all_64card_20261117.sh) finishes
while kill -0 1354896 2>/dev/null; do
  sleep 30
done

AGX=/dockerdata/ukv3m/agentx_repro
SCRIPTS=$AGX/scripts3m
RUNS4=$AGX/runs4p4d
PY_HK=/dockerdata/ukv3m/venv_hk0118/bin/python
HOSTS="28.12.27.89 28.12.130.156 28.12.25.24 28.12.131.237 28.12.131.123 28.12.24.176 28.12.129.138 28.12.26.16"

echo "$(date -Is) [followup] cleaning all 8 GROUP_S nodes before 5P3D UKV hg16 P320 retry..."
for h in $HOSTS; do
  ssh -p 36022 -o BatchMode=yes -o StrictHostKeyChecking=no root@"$h" '
    /tmp/killvllm.sh >/dev/null 2>&1 || true
    pkill -f "mooncake_client|mooncake_master|ukv_pair_proxy|run_case_3m|pair_up" 2>/dev/null || true
    sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
  ' &
done
wait
sleep 5

cd "$SCRIPTS"
TAG="ukvhg16_nixlspec_8nic_5p3d_p320_r2_20261117"
echo "$(date -Is) === START 5P3D UKV hg16 P320 RETRY ($TAG) ==="
"$PY_HK" run_pairs.py   --tag "$TAG"   --parallel 320   --duration 1800   --grace 600   --tree hg16   --mode-env common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp_v3_nixlspec_8nic_hg16.env   --pairs g1:28.12.27.89:28.12.130.156 g2:28.12.25.24:28.12.131.237 g3:28.12.131.123:28.12.24.176   --helper-pairs g4:28.12.129.138:28.12.26.16   --helper-mode import   --helper-hop-overhead-tokens 0   --helper-max-compute-inflight 10   --helper-max-lease-inflight 36   --front-proxy ukv_pair_proxy_rs.py   --shared-store-host 28.12.27.89   --prefill-routing token_aware   --decode-token-soft-cap 5000000   --handoff-inflight-soft-cap 12   --burst   > "$RUNS4/${TAG}.driver.log" 2>&1
echo "$(date -Is) === END 5P3D UKV hg16 P320 RETRY exit=$? ==="
