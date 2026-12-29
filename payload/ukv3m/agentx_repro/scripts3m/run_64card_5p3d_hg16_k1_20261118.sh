#!/usr/bin/env bash
set -uo pipefail

AGX=/dockerdata/ukv3m/agentx_repro
SCRIPTS=$AGX/scripts3m
RUNS4=$AGX/runs4p4d
PY_HK=/dockerdata/ukv3m/venv_hk0118/bin/python
HOSTS="28.12.128.166 28.12.131.87 28.12.25.175 28.12.25.81 28.12.25.88 28.12.130.121 28.12.129.189 28.12.24.101"

clean_cluster() {
  echo "$(date -Is) [clean_cluster] cleaning all 8 GROUP_M nodes..."
  for h in $HOSTS; do
    ssh -p 36022 -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR root@"$h" '
      /tmp/killvllm.sh >/dev/null 2>&1 || true
      pkill -9 -f "[m]ooncake_client|[m]ooncake_master|[u]kv_pair_proxy|[r]un_case_3m|[r]un_3m_mtp|[p]air_up" 2>/dev/null || true
      sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
    ' &
  done
  wait
  sleep 5
}

cd "$SCRIPTS"
for P in 320 384; do
  clean_cluster
  TAG="ukvhg16_k1_nixlspec_8nic_5p3d_p${P}_20261118"
  rm -rf "$RUNS4/$TAG"
  echo "$(date -Is) === START 5P3D UKV hg16 MTP-k=1 P${P} ($TAG) ==="
  "$PY_HK" run_pairs.py \
    --tag "$TAG" \
    --parallel "$P" \
    --duration 1800 \
    --grace 600 \
    --tree hg16 \
    --mode-env common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp_v3_nixlspec_8nic_hg16_k1.env \
    --pairs m1:28.12.128.166:28.12.131.87 m2:28.12.25.175:28.12.25.81 m3:28.12.25.88:28.12.130.121 \
    --helper-pairs m4:28.12.129.189:28.12.24.101 \
    --helper-mode import \
    --helper-hop-overhead-tokens 0 \
    --helper-max-compute-inflight 10 \
    --helper-max-lease-inflight 36 \
    --front-proxy ukv_pair_proxy_rs.py \
    --front-port 8310 \
    --shared-store-host 28.12.128.166 \
    --prefill-routing token_aware \
    --decode-token-soft-cap 5000000 \
    --handoff-inflight-soft-cap 12 \
    --burst \
    > "$RUNS4/${TAG}.driver.log" 2>&1
  echo "$(date -Is) === END 5P3D UKV hg16 MTP-k=1 P${P} exit=$? ==="
done

clean_cluster
echo "$(date -Is) === ALL 64-CARD 5P3D hg16 MTP-k=1 RUNS COMPLETED ==="
