#!/usr/bin/env bash
# S0 (PLAN_agentx_pro_blog_layouts_4node.md §4), run on PAIR_A: the four hosts'
# GPUs idle and free of other processes, then cross-pair NCCL (all_reduce and
# send/recv of 1 GiB on GPU 0 over IB / GPUDirect) for P stage k <-> D stage k,
# the paths the NIXL handoff takes.
# Usage: blog_s0.sh OUT_DIR. Exit 1: GPUs busy (nothing else run), 2: NCCL failed.
set -u
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?out dir}
# shellcheck source=/dev/null
source "$SCRIPTS/quad_yibing.env"
mkdir -p "$OUT"
ssh_to() {  # ssh_to IP PORT COMMAND
  ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p "$2" "root@$1" "$3"
}
HOSTS=("$PAIR_A 0" "$PAIR_B $PAIR_B_SSH_PORT" "$QUAD_D_A $QUAD_D_A_SSH_PORT" "$QUAD_D_B $QUAD_D_B_SSH_PORT")
QUERY='nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr "\n" " "; echo "| apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"'
idle=1
for entry in "${HOSTS[@]}"; do
  set -- $entry
  if [[ "$2" == 0 ]]; then line=$(bash -c "$QUERY"); else line=$(ssh_to "$1" "$2" "$QUERY"); fi
  echo "$1 MiB: $line" | tee -a "$OUT/s0.log"
  for v in ${line%%|*}; do (( v >= 2048 )) && idle=0; done
  [[ "$line" == *"apps: 0" ]] || idle=0
done
[[ $idle == 1 ]] || { echo "S0 FAIL: GPUs not idle" | tee -a "$OUT/s0.log"; exit 1; }

NCCL_ENV="NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_GID_INDEX=3 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0 CUDA_VISIBLE_DEVICES=0 WORLD_SIZE=2 LOCAL_RANK=0"
pair_check() {  # pair_check NAME RANK0_IP RANK0_PORT RANK1_IP RANK1_PORT
  local cmd="cd /tmp && env $NCCL_ENV MASTER_ADDR=$2 MASTER_PORT=29931"
  local check="$VLLM_PYTHON $SCRIPTS/nccl_2node_check.py"
  if [[ "$3" == 0 ]]; then
    bash -c "$cmd RANK=0 $check" > "$OUT/$1_rank0.log" 2>&1 &
  else
    ssh_to "$2" "$3" "$cmd RANK=0 $check" > "$OUT/$1_rank0.log" 2>&1 &
  fi
  local first=$!
  ssh_to "$4" "$5" "$cmd RANK=1 $check" > "$OUT/$1_rank1.log" 2>&1
  wait "$first"
  grep -h -E 'GB/s|RESULT' "$OUT/$1_rank0.log" "$OUT/$1_rank1.log" | sed "s/^/$1 /" | tee -a "$OUT/s0.log"
}
pair_check stage0 "$PAIR_A" 0 "$QUAD_D_A" "$QUAD_D_A_SSH_PORT"
pair_check stage1 "$PAIR_B" "$PAIR_B_SSH_PORT" "$QUAD_D_B" "$QUAD_D_B_SSH_PORT"
grep -q 'RESULT FAIL' "$OUT"/*_rank*.log && { echo "S0 FAIL: NCCL" | tee -a "$OUT/s0.log"; exit 2; }
[[ $(grep -c 'RESULT PASS' "$OUT"/*_rank*.log | awk -F: '{s+=$2} END {print s}') == 4 ]] \
  || { echo "S0 FAIL: NCCL did not finish" | tee -a "$OUT/s0.log"; exit 2; }
echo "S0 PASS" | tee -a "$OUT/s0.log"
