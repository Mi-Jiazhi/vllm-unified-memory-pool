#!/usr/bin/env bash
# (Re)start a local Mooncake store on the 8xH20 PD box:
#   master :50051 + standalone pool owner :50052 (400 GB, rdma mlx5_bond_1).
# Usage: store.sh [log_dir] [pool_size]
set -uo pipefail
LOG_DIR="${1:-/dockerdata/hisparse_run/store}"
POOL="${2:-400GB}"
PROTOCOL="${3:-rdma}"
DEVICE="${4:-mlx5_bond_1}"
PYDIR=/dockerdata/.vllm_hisparse
mkdir -p "$LOG_DIR"

port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
wait_port() {
  for _ in $(seq 180); do
    if port_open "$1"; then return 0; fi
    sleep 1
  done
  return 1
}

pkill -f "mooncake_clien[t]" 2>/dev/null || true
pkill -f "mooncake_maste[r]" 2>/dev/null || true
for _ in $(seq 30); do
  if ! port_open 50051 && ! port_open 50052; then break; fi
  sleep 1
done
if port_open 50051 || port_open 50052; then
  echo "an old Mooncake store still holds :50051/:50052" >&2
  exit 1
fi

setsid "$PYDIR/bin/mooncake_master" \
  --rpc_address 127.0.0.1 --rpc_port 50051 \
  >"$LOG_DIR/master.log" 2>&1 &
wait_port 50051 || { echo "mooncake_master did not come up" >&2; exit 1; }
setsid "$PYDIR/bin/mooncake_client" --host 127.0.0.1 --port 50052 \
  --master_server_address 127.0.0.1:50051 --metadata_server P2PHANDSHAKE \
  --protocol "$PROTOCOL" --global_segment_size "$POOL" \
  $([[ "$PROTOCOL" == "rdma" ]] && echo --device_names "$DEVICE") \
  >"$LOG_DIR/client.log" 2>&1 &
wait_port 50052 || { echo "mooncake_client did not come up" >&2; exit 1; }
echo "mooncake store up: master :50051, pool owner :50052 ($POOL, $PROTOCOL)"
