#!/usr/bin/env bash
# Two rounds: 4 old hosts -> 4 new nodes, then those 8 -> the remaining 8.
cd "$(dirname "$0")"
OLD=(28.12.129.209 28.12.129.234 28.12.25.81 28.12.131.87)
mapfile -t NEW < /root/.ukv12/nodes.txt
round() {
  local -n srcs=$1; local -n dsts=$2; local pids=()
  for i in "${!dsts[@]}"; do ./copy_node.sh "${srcs[$i]}" "${dsts[$i]}" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || echo "FAILED pid $p"; done
}
R1_SRC=("${OLD[@]}"); R1_DST=("${NEW[@]:0:4}")
echo "round1 start $(date)"; round R1_SRC R1_DST; echo "round1 done $(date)"
R2_SRC=("${OLD[@]}" "${NEW[@]:0:4}"); R2_DST=("${NEW[@]:4:8}")
echo "round2 start $(date)"; round R2_SRC R2_DST; echo "round2 done $(date)"
