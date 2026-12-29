#!/usr/bin/env bash
set -uo pipefail
cd /dockerdata/ukv3m/agentx_repro/scripts3m
export AIPERF_DATASET_MMAP_BASE_PATH=/dockerdata/ukv3m/agentx_repro/aiperf_mmap_cache
export AGX_STORE_DEVICES="mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8"
/dockerdata/ukv3m/venv_hk0118/bin/python run_pairs.py \
  --tag "ukv_4p4d_glm51_p16_p10_hk0118_r60_wm05_8nic_p128_20261121" \
  --parallel 128 \
  --duration 1800 \
  --grace 600 \
  --tree kc1_glm_p16_p10_hk0118 \
  --mode-env common_mtp_burst_glm51_hum_p16_p10_hk0118_r60_4p4d_nixlspec_8nic_wm05.env \
  --model-kind glm51 \
  --store-lease-ttl 60000 \
  --pairs "h1:28.12.25.175:28.12.25.81" "h2:28.12.128.166:28.12.131.87" "h3:28.12.25.88:28.12.130.121" "h4:28.12.129.189:28.12.24.101" \
  --front-proxy ukv_pair_proxy_rs.py \
  --shared-store-host 28.12.25.175 \
  --prefill-routing token_aware \
  --forward-prompt-token-ids \
  --burst
