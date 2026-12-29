#!/usr/bin/env bash
set -uo pipefail
for P in 4 8 12 20; do
  echo "[$(date -Iseconds)] === [Cluster 1: ukv_tp4 SJF-Fix] Starting P=${P} ==="
  H0=28.12.24.7 H1=28.12.27.109 H2=28.12.131.138 H3=28.12.129.234 \
  PARALLEL="$P" \
  TAG="p${P}_r12_popt_c2k_minl_csa16_safenvls_dspark3_sjffix" \
  bash /dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_mistral4_2p2d_ukv_tp4_dspark3_sjffix_c1.sh || true
done
echo "[$(date -Iseconds)] === [Cluster 1: ukv_tp4 SJF-Fix] ALL P=4,8,12,20 DONE ==="
