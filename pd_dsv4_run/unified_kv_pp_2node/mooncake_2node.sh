#!/usr/bin/env bash
# Two-node Mooncake store (PLAN_unified_kv_pp_2node.md §5.2), run on A:
# master on A_IP:50051 plus a standalone pool owner (mooncake_client) on
# A_IP:50052; stage-1 workers on B put / get across hosts over RDMA.
# Usage: mooncake_2node.sh start [log_dir] [pool_size] [rdma_device]
#        mooncake_2node.sh stop
set -uo pipefail
ROOT=/dockerdata/vllm-unified-memory-pool
HERE="$ROOT/pd_dsv4_run/unified_kv_pp_2node"
source "$HERE/env_2node.sh"

port_open() { (exec 3<>"/dev/tcp/$A_IP/$1") 2>/dev/null; }
wait_port() {
  for _ in $(seq 60); do
    if port_open "$1"; then return 0; fi
    sleep 1
  done
  return 1
}
# An outgoing connection can hold the port as its ephemeral local port; the
# master then fails to bind and exits 1 without a message.
can_bind() {
  "$ROOT/.venv/bin/python" - "$A_IP" "$1" <<'EOF' 2>/dev/null
import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind((sys.argv[1], int(sys.argv[2])))
s.close()
EOF
}

stop_store() {
  # The bin/ entry points exec the real binaries from the package directory.
  pkill -f "site-packages/mooncake/mooncake_client" 2>/dev/null || true
  pkill -f "site-packages/mooncake/mooncake_master" 2>/dev/null || true
  pkill -f "\.venv/bin/mooncake_(client|master)" 2>/dev/null || true
  for _ in $(seq 30); do
    if ! port_open 50051 && ! port_open 50052; then return 0; fi
    sleep 1
  done
  if port_open 50051 || port_open 50052; then return 1; fi
  return 0
}

write_config() {  # write_config <host ip>: the store client config of one host
  cat <<EOF
{
  "mode": "standalone-store",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "$A_IP:50051",
  "local_hostname": "$1",
  "global_segment_size": 0,
  "local_buffer_size": "2GB",
  "protocol": "rdma",
  "device_name": "mlx5_bond_1",
  "enable_offload": false
}
EOF
}

case "${1:-}" in
  stop)
    stop_store || { echo "an old Mooncake store still holds :50051/:50052" >&2; exit 1; }
    echo "mooncake store stopped"
    exit 0
    ;;
  start) ;;
  *) echo "usage: $0 start [log_dir] [pool_size] [rdma_device] | stop" >&2; exit 2 ;;
esac

LOG_DIR="${2:-/tmp/mooncake_2node}"
POOL="${3:-64 GB}"
DEVICE="${4:-mlx5_bond_1}"
mkdir -p "$LOG_DIR"

write_config "$A_IP" > /tmp/mooncake_2node.json
write_config "$B_IP" | $SSH_B "cat > /tmp/mooncake_2node.json" \
  || { echo "cannot write the store config on B" >&2; exit 1; }

stop_store || { echo "an old Mooncake store still holds :50051/:50052" >&2; exit 1; }
for port in 50051 50052; do
  for i in $(seq 120); do
    can_bind "$port" && break
    [[ "$i" == 1 ]] && echo "$A_IP:$port is taken (ephemeral port?), waiting" >&2
    sleep 5
  done
  can_bind "$port" || { echo "$A_IP:$port stayed taken for 10 min" >&2; exit 1; }
done

setsid "$ROOT/.venv/bin/mooncake_master" --rpc_address "$A_IP" --rpc_port 50051 \
  >"$LOG_DIR/master.log" 2>&1 < /dev/null &
wait_port 50051 || { echo "mooncake_master did not come up" >&2; exit 1; }
setsid "$ROOT/.venv/bin/mooncake_client" --host "$A_IP" --port 50052 \
  --master_server_address "$A_IP:50051" --metadata_server P2PHANDSHAKE \
  --protocol rdma --device_names "$DEVICE" --global_segment_size "$POOL" \
  >"$LOG_DIR/client.log" 2>&1 < /dev/null &
wait_port 50052 || { echo "mooncake_client did not come up" >&2; exit 1; }
echo "mooncake store up: master $A_IP:50051, pool owner $A_IP:50052 ($POOL, rdma $DEVICE)"
