#!/usr/bin/env bash
set -uo pipefail
cd /dockerdata/ukv3m/agentx_repro/scripts3m
PY=/dockerdata/ukv3m/venv/bin/python
RUNS=/dockerdata/ukv3m/agentx_repro/runs4p4d
PARALLEL=${PARALLEL:-320}
TAG=${TAG:-ukvhg15_nixlspec_5p3d_p${PARALLEL}}
HOSTS="28.12.27.89 28.12.130.156 28.12.25.24 28.12.131.237 28.12.131.123 28.12.24.176 28.12.129.138 28.12.26.16"

# Align with BASELINE_NIXL_SPEC STORE_DROP_CACHES=1 before launching Mooncake Store & engines
if [[ "${STORE_DROP_CACHES:-1}" == "1" ]]; then
  for h in $HOSTS; do
    ssh -p 36022 -o BatchMode=yes -o StrictHostKeyChecking=no root@"$h" \
      "sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true" &
  done
  wait
fi

echo "$(date -Is) start $TAG"
"$PY" run_pairs.py \
  --tag "$TAG" \
  --parallel "$PARALLEL" \
  --duration 1800 \
  --grace 600 \
  --tree hg15 \
  --mode-env common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp_v3_nixlspec.env \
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
  > "$RUNS/${TAG}.driver.log" 2>&1
rc=$?
echo "$(date -Is) end $TAG exit=$rc"
exit $rc
