#!/usr/bin/env bash
# Pair copy of scripts/store_master_2node.sh: master on A:50051 plus a
# standalone pool owner (mooncake_client) on A:50052, so stored KV outlives the
# vLLM instances; workers on B reach it over RDMA. Writes /tmp/mooncake_3m.json
# on A and B.
# Usage: store_master_3m.sh [log_dir] [pool_size] [rdma_device]
#        store_master_3m.sh --stop
# Env: PAIR_A, PAIR_B, PAIR_B_SSH_PORT (env_pair.sh), VLLM_PYTHON (its
#   site-packages/mooncake holds the binaries), UKV_STORE_MASTER_PORT (50051),
#   UKV_STORE_POOL_PORT (50052), UKV_STORE_POOL_B (size of a second pool owner
#   on B:POOL_PORT, e.g. "600 GB"; unset = none).
set -uo pipefail
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
MASTER_PORT=${UKV_STORE_MASTER_PORT:-50051}
POOL_PORT=${UKV_STORE_POOL_PORT:-50052}
# shellcheck source=/dev/null
source "$SCRIPTS/env_pair.sh"
PY=${VLLM_PYTHON:?set VLLM_PYTHON}
MC_DIR=$("$PY" -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))')

port_open() { (exec 3<>"/dev/tcp/${2:-$A_IP}/$1") 2>/dev/null; }
wait_port() {  # wait_port <port> [host]
  # Registering a large RDMA segment takes minutes before the port opens.
  for _ in $(seq 600); do
    if port_open "$1" "${2:-$A_IP}"; then return 0; fi
    sleep 1
  done
  return 1
}
# An outgoing connection can hold the port as its ephemeral local port; the
# master then fails to bind and exits 1 without a message.
can_bind() {
  "$PY" - "$A_IP" "$1" <<'EOF' 2>/dev/null
import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind((sys.argv[1], int(sys.argv[2])))
s.close()
EOF
}
stop_store() {
  # Only this stack's binaries: another user's store on the host is left alone.
  pkill -f "^$MC_DIR/mooncake_client" 2>/dev/null || true
  pkill -f "^$MC_DIR/mooncake_master" 2>/dev/null || true
  if [[ -n "${UKV_STORE_POOL_B:-}" ]]; then
    $SSH_B "pkill -f '^$MC_DIR/mooncake_client'" 2>/dev/null || true
  fi
  for _ in $(seq 30); do
    if ! port_open "$MASTER_PORT" && ! port_open "$POOL_PORT" && ! b_pool_open; then return 0; fi
    sleep 1
  done
  if port_open "$MASTER_PORT" || port_open "$POOL_PORT" || b_pool_open; then return 1; fi
  return 0
}
b_pool_open() { [[ -n "${UKV_STORE_POOL_B:-}" ]] && port_open "$POOL_PORT" "$B_IP"; }
write_config() {  # write_config <host ip>
  cat <<EOF
{
  "mode": "standalone-store",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "$A_IP:$MASTER_PORT",
  "local_hostname": "$1",
  "global_segment_size": 0,
  "local_buffer_size": "2GB",
  "protocol": "rdma",
  "device_name": "mlx5_bond_1",
  "enable_offload": false
}
EOF
}

if [[ "${1:-}" == --stop ]]; then
  stop_store || { echo "an old Mooncake store still holds :$MASTER_PORT/:$POOL_PORT" >&2; exit 1; }
  exit 0
fi
LOG_DIR="${1:-/tmp/mooncake_store}"
POOL="${2:-600 GB}"
DEVICE="${3:-mlx5_bond_1}"
mkdir -p "$LOG_DIR"

write_config "$A_IP" > /tmp/mooncake_3m.json
write_config "$B_IP" | $SSH_B "cat > /tmp/mooncake_3m.json" \
  || { echo "cannot write the store config on B" >&2; exit 1; }
stop_store || { echo "an old Mooncake store still holds :$MASTER_PORT/:$POOL_PORT" >&2; exit 1; }
for port in "$MASTER_PORT" "$POOL_PORT"; do
  for i in $(seq 120); do
    can_bind "$port" && break
    [[ "$i" == 1 ]] && echo "$A_IP:$port is taken (ephemeral port?), waiting" >&2
    sleep 5
  done
  can_bind "$port" || { echo "$A_IP:$port stayed taken for 10 min" >&2; exit 1; }
done

start_store() {
  setsid "$MC_DIR/mooncake_master" --rpc_address "$A_IP" --rpc_port "$MASTER_PORT" \
    >"$LOG_DIR/master.log" 2>&1 < /dev/null &
  wait_port "$MASTER_PORT" || { echo "mooncake_master did not come up" >&2; return 1; }
  setsid "$MC_DIR/mooncake_client" --host "$A_IP" --port "$POOL_PORT" \
    --master_server_address "$A_IP:$MASTER_PORT" --metadata_server P2PHANDSHAKE \
    --protocol rdma --device_names "$DEVICE" --global_segment_size "$POOL" \
    >"$LOG_DIR/client.log" 2>&1 < /dev/null &
  wait_port "$POOL_PORT" || { echo "mooncake_client did not come up" >&2; return 1; }
  echo "mooncake store up: master $A_IP:$MASTER_PORT, pool owner $A_IP:$POOL_PORT ($POOL, rdma $DEVICE)"
  if [[ -n "${UKV_STORE_POOL_B:-}" ]]; then
    # Only the client goes to the background: a backgrounded `a && b` list
    # would keep the SSH session's stdout open.
    $SSH_B "mkdir -p '$LOG_DIR' || exit 1; setsid '$MC_DIR/mooncake_client' --host '$B_IP' --port '$POOL_PORT' \
      --master_server_address '$A_IP:$MASTER_PORT' --metadata_server P2PHANDSHAKE \
      --protocol rdma --device_names '$DEVICE' --global_segment_size '$UKV_STORE_POOL_B' \
      > '$LOG_DIR/client_b.log' 2>&1 < /dev/null &" \
      || { echo "cannot start the pool owner on B" >&2; return 1; }
    wait_port "$POOL_PORT" "$B_IP" || { echo "mooncake_client on B did not come up" >&2; return 1; }
    echo "second pool owner $B_IP:$POOL_PORT ($UKV_STORE_POOL_B)"
  fi
  # A pool owner can shut itself down right after its service starts (seen
  # once: graceful stop 1 s in, the master then expires it), so look again.
  sleep 20
  pgrep -f "^$MC_DIR/mooncake_master" >/dev/null && port_open "$MASTER_PORT" \
    || { echo "mooncake_master is gone" >&2; return 1; }
  pgrep -f "^$MC_DIR/mooncake_client" >/dev/null && port_open "$POOL_PORT" \
    || { echo "the pool owner on A is gone" >&2; return 1; }
  if [[ -n "${UKV_STORE_POOL_B:-}" ]]; then
    $SSH_B "pgrep -f '^$MC_DIR/mooncake_client'" >/dev/null && port_open "$POOL_PORT" "$B_IP" \
      || { echo "the pool owner on B is gone" >&2; return 1; }
  fi
}

for attempt in 1 2 3; do
  start_store && exit 0
  stop_store
  for log in master client client_b; do
    [[ -f "$LOG_DIR/$log.log" ]] && mv "$LOG_DIR/$log.log" "$LOG_DIR/$log.attempt$attempt.log"
  done
  echo "store start attempt $attempt failed" >&2
done
exit 1
