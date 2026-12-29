#!/usr/bin/env bash
# (Re)start a local Mooncake store: master on :50051 plus a standalone pool
# owner (mooncake_client) on :50052, so stored KV outlives the vLLM instances.
# Usage: master.sh [log_dir] [pool_size] [protocol] [rdma_device]
set -uo pipefail
ROOT=/dockerdata/vllm-unified-memory-pool
LOG_DIR="${1:-/tmp/mooncake_store}"
POOL="${2:-64 GB}"
PROTOCOL="${3:-tcp}"
DEVICE="${4:-mlx5_bond_1}"
mkdir -p "$LOG_DIR"

port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
wait_port() {
  for _ in $(seq 60); do
    if port_open "$1"; then return 0; fi
    sleep 1
  done
  return 1
}

# The bin/ entry points exec the real binaries from the package directory.
pkill -f "mooncake_client" 2>/dev/null || true
pkill -f "mooncake_master" 2>/dev/null || true
for _ in $(seq 30); do
  if ! port_open 50051 && ! port_open 50052; then break; fi
  sleep 1
done
if port_open 50051 || port_open 50052; then
  echo "an old Mooncake store still holds :50051/:50052" >&2
  exit 1
fi

# Every client here dials 127.0.0.1. Binding 0.0.0.0 fails (and the master
# exits 1 without a message) whenever some outgoing connection on the host
# holds 50051 as its ephemeral local port.
setsid "$ROOT/.venv/bin/mooncake_master" \
  --rpc_address "${MOONCAKE_MASTER_RPC_ADDRESS:-127.0.0.1}" --rpc_port 50051 \
  >"$LOG_DIR/master.log" 2>&1 &
wait_port 50051 || { echo "mooncake_master did not come up" >&2; exit 1; }
setsid "$ROOT/.venv/bin/mooncake_client" --host 127.0.0.1 --port 50052 \
  --master_server_address 127.0.0.1:50051 --metadata_server P2PHANDSHAKE \
  --protocol "$PROTOCOL" --global_segment_size "$POOL" \
  $([[ "$PROTOCOL" == "rdma" ]] && echo --device_names "$DEVICE") \
  >"$LOG_DIR/client.log" 2>&1 &
wait_port 50052 || { echo "mooncake_client did not come up" >&2; exit 1; }
echo "mooncake store up: master :50051, pool owner :50052 ($POOL, $PROTOCOL)"
