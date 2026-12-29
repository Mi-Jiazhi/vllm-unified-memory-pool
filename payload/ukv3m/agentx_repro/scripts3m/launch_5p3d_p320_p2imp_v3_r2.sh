#!/usr/bin/env bash
set -uo pipefail
cd /dockerdata/ukv3m/agentx_repro/scripts3m
PY=/dockerdata/ukv3m/venv/bin/python
RUNS=/dockerdata/ukv3m/agentx_repro/runs4p4d
TAG=ukvhg15_swap_p2imp_v3_r2_5p3d_p320

echo "$(date -Is) start $TAG"
"$PY" run_pairs.py \
  --tag "$TAG" \
  --parallel 320 \
  --duration 1800 \
  --grace 600 \
  --tree hg15 \
  --mode-env common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp_v3.env \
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
  --forward-prompt-token-ids \
  --burst \
  > "$RUNS/${TAG}.driver.log" 2>&1
rc=$?
echo "$(date -Is) end $TAG exit=$rc"
exit $rc
