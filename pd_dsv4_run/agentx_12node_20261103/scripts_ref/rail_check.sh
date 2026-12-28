#!/usr/bin/env bash
# Cross-pair RoCE per rail, run on PAIR_A: NCCL all_reduce / send-recv of 1 GiB
# between RANK0_HOST and RANK1_HOST with one NIC forced per side
# (NCCL_IB_HCA==mlx5_bond_<k>), GPU k-1 on both.
# Usage: rail_check.sh OUT_DIR RANK1_IP RANK1_SSH_PORT "L:R ..." (local:remote rail pairs)
set -u
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?out dir}; PEER=${2:?peer ip}; PEER_PORT=${3:?peer ssh port}; RAILS=${4:-"1:1 2:2 3:3 4:4 5:5 6:6 7:7 8:8"}
# shellcheck source=/dev/null
source "$SCRIPTS/quad_yibing.env"
mkdir -p "$OUT"
BASE="NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE=0 WORLD_SIZE=2 LOCAL_RANK=0 MASTER_ADDR=$PAIR_A MASTER_PORT=29932"
for pair in $RAILS; do
  l=${pair%%:*}; r=${pair##*:}
  check="$VLLM_PYTHON $SCRIPTS/nccl_2node_check.py"
  env $BASE RANK=0 CUDA_VISIBLE_DEVICES=$((l - 1)) NCCL_IB_HCA==mlx5_bond_$l timeout 120 $check > "$OUT/rail${l}_${r}_rank0.log" 2>&1 &
  first=$!
  ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p "$PEER_PORT" "root@$PEER" \
    "cd /tmp && env $BASE RANK=1 CUDA_VISIBLE_DEVICES=$((r - 1)) NCCL_IB_HCA==mlx5_bond_$r timeout 120 $check" \
    > "$OUT/rail${l}_${r}_rank1.log" 2>&1
  wait "$first"
  echo "rail $l->$r: $(grep -hoE '(all_reduce|send/recv 0->1): .*GB/s|RESULT \w+' "$OUT/rail${l}_${r}_rank0.log" | tr '\n' ' ')"
done
