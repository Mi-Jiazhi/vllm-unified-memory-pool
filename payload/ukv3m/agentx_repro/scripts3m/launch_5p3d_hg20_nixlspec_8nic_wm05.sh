#!/usr/bin/env bash
set -uo pipefail
cd /dockerdata/ukv3m/agentx_repro/scripts3m

PY=/dockerdata/ukv3m/venv_hk0118/bin/python
RUNS=/dockerdata/ukv3m/agentx_repro/runs4p4d
PARALLEL=${PARALLEL:-320}
DURATION=${DURATION:-1800}
GRACE=${GRACE:-600}
CTX_1M=${CTX_1M:-0}
TREE=${TREE:-hg20}
MODE_ENV=${MODE_ENV:-common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp_v3_nixlspec_8nic_hg20.env}
TAG=${TAG:-ukvhg20_nixlspec_8nic_5p3d_wm05_p${PARALLEL}_$(date +%Y%m%d)}

# Default 64-card 5P3D group (3 co-located P+D pairs + 1 dual-P helper pair = 8 hosts).
# Override PAIRS / HELPER_PAIR / SHARED_STORE_HOST / HOSTS for another 8-host group.
PAIRS=(${PAIRS:-"g1:28.12.27.89:28.12.130.156" "g2:28.12.25.24:28.12.131.237" "g3:28.12.131.123:28.12.24.176"})
HELPER_PAIR=${HELPER_PAIR:-"g4:28.12.129.138:28.12.26.16"}
SHARED_STORE_HOST=${SHARED_STORE_HOST:-28.12.27.89}
HOSTS=${HOSTS:-"28.12.27.89 28.12.130.156 28.12.25.24 28.12.131.237 28.12.131.123 28.12.24.176 28.12.129.138 28.12.26.16"}

if [[ "$CTX_1M" == "1" ]]; then
  export UKV_MAX_MODEL_LEN=1048576
  export DATASET_DIR=${DATASET_DIR_1M:-/dockerdata/ukv3m/agentx_repro/experiments/nonukv_e8m_1m_full_wm08_graphfix_p128_20261118/dataset}
  export AGX_DATASET_ENTRIES=393
fi

for h in $HOSTS; do
  ssh -p 36022 -o BatchMode=yes -o StrictHostKeyChecking=no root@"$h" '
    pkill -f "mooncake_client|mooncake_master" 2>/dev/null || true
    sync && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
  ' &
done
wait

mkdir -p "$RUNS"
echo "$(date -Is) start $TAG (tree=$TREE mode_env=$MODE_ENV parallel=$PARALLEL ctx_1m=$CTX_1M)"
"$PY" run_pairs.py \
  --tag "$TAG" \
  --parallel "$PARALLEL" \
  --duration "$DURATION" \
  --grace "$GRACE" \
  --tree "$TREE" \
  --mode-env "$MODE_ENV" \
  --pairs "${PAIRS[@]}" \
  --helper-pairs "$HELPER_PAIR" \
  --helper-mode import \
  --helper-hop-overhead-tokens 0 \
  --helper-max-compute-inflight 10 \
  --helper-max-lease-inflight 36 \
  --front-proxy ukv_pair_proxy_rs.py \
  --shared-store-host "$SHARED_STORE_HOST" \
  --prefill-routing token_aware \
  --decode-token-soft-cap 5000000 \
  --handoff-inflight-soft-cap 12 \
  --burst \
  > "$RUNS/${TAG}.driver.log" 2>&1
rc=$?
echo "$(date -Is) end $TAG exit=$rc"
exit $rc
