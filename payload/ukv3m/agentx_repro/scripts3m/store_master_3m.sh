#!/usr/bin/env bash
# Pair copy of scripts/store_master_2node.sh: master on A:50051 plus a
# standalone pool owner (mooncake_client) on A:50052, so stored KV outlives the
# vLLM instances; workers on B reach it over RDMA. Writes /tmp/mooncake_3m.json
# on A and B.
# Usage: store_master_3m.sh [log_dir] [pool_size] [rdma_device]
#        store_master_3m.sh --stop
# Env: PAIR_A, PAIR_B, PAIR_B_SSH_PORT (env_pair.sh), VLLM_PYTHON (its
#   site-packages/mooncake holds the binaries), UKV_STORE_MASTER_PORT (50051),
#   UKV_STORE_POOL_PORT (50052), AGX_SHARED_STORE (HOST:PORT of a master that
#   run_pairs.py --shared-store-host runs for every pair: this pair then starts
#   only its pool owner, registered with that master, and never stops the master).
set -uo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export MC_MAX_MR_SIZE=1073741824
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
MASTER_PORT=${UKV_STORE_MASTER_PORT:-50051}
POOL_PORT=${UKV_STORE_POOL_PORT:-50052}
SHARED=${AGX_SHARED_STORE:-}
# shellcheck source=/dev/null
source "$SCRIPTS/env_pair.sh"
PY=${VLLM_PYTHON:?set VLLM_PYTHON}
MC_DIR=$("$PY" -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))')

port_open() { (exec 3<>"/dev/tcp/$A_IP/$1") 2>/dev/null; }
wait_port() {
  # Registering a large RDMA segment takes minutes before the port opens.
  for _ in $(seq 1200); do
    if port_open "$1"; then return 0; fi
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
master_down() { [[ -n "$SHARED" ]] || ! port_open "$MASTER_PORT"; }
stop_store() {
  # Only this stack's binaries: another user's store on the host is left alone.
  pkill -f "^$MC_DIR/mooncake_client" 2>/dev/null || true
  if [[ -z "$SHARED" ]]; then
    pkill -f "^$MC_DIR/mooncake_master" 2>/dev/null || true
  fi
  for _ in $(seq 30); do
    if master_down && ! port_open "$POOL_PORT"; then return 0; fi
    sleep 1
  done
  master_down && ! port_open "$POOL_PORT"
}
write_config() {  # write_config <host ip>
  cat <<EOF
{
  "mode": "standalone-store",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "${SHARED:-$A_IP:$MASTER_PORT}",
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
LOG_DIR="${1:-/tmp/mooncake_store}"
POOL="${2:-600 GB}"
DEVICE="${3:-${AGX_STORE_DEVICES:-mlx5_bond_1}}"
mkdir -p "$LOG_DIR"

write_config "$A_IP" > /tmp/mooncake_3m.json
write_config "$B_IP" | $SSH_B "cat > /tmp/mooncake_3m.json" \
  || { echo "cannot write the store config on B" >&2; exit 1; }
stop_store || { echo "an old Mooncake store still holds :$MASTER_PORT/:$POOL_PORT" >&2; exit 1; }
ports=("$POOL_PORT")
[[ -z "$SHARED" ]] && ports=("$MASTER_PORT" "$POOL_PORT")
for port in "${ports[@]}"; do
  for i in $(seq 120); do
    can_bind "$port" && break
    [[ "$i" == 1 ]] && echo "$A_IP:$port is taken (ephemeral port?), waiting" >&2
    sleep 5
  done
  can_bind "$port" || { echo "$A_IP:$port stayed taken for 10 min" >&2; exit 1; }
done

if [[ -n "$SHARED" ]]; then
  MASTER=$SHARED
  (exec 3<>"/dev/tcp/${SHARED%:*}/${SHARED##*:}") 2>/dev/null \
    || { echo "shared mooncake_master $SHARED is not reachable" >&2; exit 1; }
else
  MASTER=$A_IP:$MASTER_PORT
  LEASE=()
  [[ -n "${STORE_LEASE_TTL:-}" ]] && LEASE=(--default_kv_lease_ttl "$STORE_LEASE_TTL")
  setsid "$MC_DIR/mooncake_master" --rpc_address "$A_IP" --rpc_port "$MASTER_PORT" "${LEASE[@]}" \
    >"$LOG_DIR/master.log" 2>&1 < /dev/null &
  wait_port "$MASTER_PORT" || { echo "mooncake_master did not come up" >&2; exit 1; }
fi
setsid "$MC_DIR/mooncake_client" --host "$A_IP" --port "$POOL_PORT" \
  --master_server_address "$MASTER" --metadata_server P2PHANDSHAKE \
  --protocol rdma --device_names "$DEVICE" --global_segment_size "$POOL" \
  >"$LOG_DIR/client.log" 2>&1 < /dev/null &
wait_port "$POOL_PORT" || { echo "mooncake_client did not come up" >&2; exit 1; }
echo "mooncake store up: master $MASTER, pool owner $A_IP:$POOL_PORT ($POOL, rdma $DEVICE)"
