#!/usr/bin/env bash
# Mooncake store of one group, run on the group's head (GROUP_HOSTS[0]): master
# on :50051 plus a standalone pool owner (mooncake_client) on :50052, so stored
# KV outlives the vLLM instances; every host's P workers reach it over RDMA.
# Writes /tmp/mooncake_12n.json on every host. Derived from store_master_3m.sh.
# Usage: store_spec.sh LOG_DIR POOL_SIZE   |   store_spec.sh --stop
# Env: GROUP_HOSTS (space-separated, head first), VLLM_PYTHON,
#   STORE_MASTER_PORT (50051), STORE_POOL_PORT (50052).
set -uo pipefail
MASTER_PORT=${STORE_MASTER_PORT:-50051}
POOL_PORT=${STORE_POOL_PORT:-50052}
DEVICE=mlx5_bond_1
read -ra HOSTS <<<"${GROUP_HOSTS:?set GROUP_HOSTS}"
HEAD=${HOSTS[0]}
PY=${VLLM_PYTHON:?set VLLM_PYTHON}
MC_DIR=$("$PY" -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))')
SSH=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

port_open() { (exec 3<>"/dev/tcp/$HEAD/$1") 2>/dev/null; }
wait_port() {
  # Registering a large RDMA segment takes minutes before the port opens.
  for _ in $(seq 600); do port_open "$1" && return 0; sleep 1; done
  return 1
}
# An outgoing connection can hold the port as its ephemeral local port; the
# master then fails to bind and exits 1 without a message.
can_bind() {
  "$PY" - "$HEAD" "$1" <<'EOF' 2>/dev/null
import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind((sys.argv[1], int(sys.argv[2])))
s.close()
EOF
}
stop_store() {
  pkill -f "^$MC_DIR/mooncake_client" 2>/dev/null || true
  pkill -f "^$MC_DIR/mooncake_master" 2>/dev/null || true
  for _ in $(seq 30); do
    port_open "$MASTER_PORT" || port_open "$POOL_PORT" || return 0
    sleep 1
  done
  ! port_open "$MASTER_PORT" && ! port_open "$POOL_PORT"
}
write_config() {
  cat <<EOF
{
  "mode": "standalone-store",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "$HEAD:$MASTER_PORT",
  "local_hostname": "$1",
  "global_segment_size": 0,
  "local_buffer_size": "2GB",
  "protocol": "rdma",
  "device_name": "$DEVICE",
  "enable_offload": false
}
EOF
}

if [[ "${1:-}" == --stop ]]; then
  stop_store || { echo "an old Mooncake store still holds :$MASTER_PORT/:$POOL_PORT" >&2; exit 1; }
  exit 0
fi
LOG_DIR=${1:?log dir}
POOL=${2:?pool size}
mkdir -p "$LOG_DIR"

for host in "${HOSTS[@]}"; do
  write_config "$host" | "${SSH[@]}" "root@$host" "cat > /tmp/mooncake_12n.json" \
    || { echo "cannot write the store config on $host" >&2; exit 1; }
done
stop_store || { echo "an old Mooncake store still holds :$MASTER_PORT/:$POOL_PORT" >&2; exit 1; }
for port in "$MASTER_PORT" "$POOL_PORT"; do
  for i in $(seq 120); do
    can_bind "$port" && break
    [[ "$i" == 1 ]] && echo "$HEAD:$port is taken (ephemeral port?), waiting" >&2
    sleep 5
  done
  can_bind "$port" || { echo "$HEAD:$port stayed taken for 10 min" >&2; exit 1; }
done

start_store() {
  setsid "$MC_DIR/mooncake_master" --rpc_address "$HEAD" --rpc_port "$MASTER_PORT" \
    >"$LOG_DIR/master.log" 2>&1 < /dev/null &
  wait_port "$MASTER_PORT" || { echo "mooncake_master did not come up" >&2; return 1; }
  setsid "$MC_DIR/mooncake_client" --host "$HEAD" --port "$POOL_PORT" \
    --master_server_address "$HEAD:$MASTER_PORT" --metadata_server P2PHANDSHAKE \
    --protocol rdma --device_names "$DEVICE" --global_segment_size "$POOL" \
    >"$LOG_DIR/client.log" 2>&1 < /dev/null &
  wait_port "$POOL_PORT" || { echo "mooncake_client did not come up" >&2; return 1; }
  echo "mooncake store up: master $HEAD:$MASTER_PORT, pool owner $HEAD:$POOL_PORT ($POOL, rdma $DEVICE)"
  # A pool owner can shut itself down right after its service starts (seen
  # once: graceful stop 1 s in, the master then expires it), so look again.
  sleep 20
  pgrep -f "^$MC_DIR/mooncake_master" >/dev/null && port_open "$MASTER_PORT" \
    || { echo "mooncake_master is gone" >&2; return 1; }
  pgrep -f "^$MC_DIR/mooncake_client" >/dev/null && port_open "$POOL_PORT" \
    || { echo "the pool owner is gone" >&2; return 1; }
}

for attempt in 1 2 3; do
  start_store && exit 0
  stop_store
  for log in master client; do
    [[ -f "$LOG_DIR/$log.log" ]] && mv "$LOG_DIR/$log.log" "$LOG_DIR/$log.attempt$attempt.log"
  done
  echo "store start attempt $attempt failed" >&2
done
exit 1
