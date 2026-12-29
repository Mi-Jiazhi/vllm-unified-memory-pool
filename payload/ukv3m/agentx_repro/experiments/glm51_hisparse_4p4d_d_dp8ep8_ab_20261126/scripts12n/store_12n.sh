#!/usr/bin/env bash
set -uo pipefail
# MC_MAX_MR_SIZE unset by default so 1800GB splits into 2 chunks instead of 1800
MASTER_PORT=${AGX_STORE_MASTER_PORT:-50051}
POOL_PORT=${AGX_STORE_POOL_PORT:-50052}
DEVICE=${AGX_STORE_DEVICES:-mlx5_bond_1}
PAIR_POOLS=${AGX_STORE_PAIR_POOLS:-0}
read -ra HOSTS <<<"${GROUP_HOSTS:?set GROUP_HOSTS}"
HEAD=${HOSTS[0]}
PY=${VLLM_PYTHON:?set VLLM_PYTHON}
MC_DIR=${AGX_STORE_MC_DIR:-$("$PY" -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))')}
SSH=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

port_open_host() { (exec 3<>"/dev/tcp/$1/$2") 2>/dev/null; }
port_open() { port_open_host "$HEAD" "$1"; }
wait_port_host() {
  local h=$1 p=$2
  for _ in $(seq 1200); do port_open_host "$h" "$p" && return 0; sleep 1; done
  return 1
}
wait_port() { wait_port_host "$HEAD" "$1"; }

can_bind() {
  "$PY" - "$HEAD" "$1" <<'PY' 2>/dev/null
import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind((sys.argv[1], int(sys.argv[2])))
s.close()
PY
}

stop_store() {
  for h in "${HOSTS[@]}"; do
    "${SSH[@]}" "root@$h" "pkill -f \"^$MC_DIR/mooncake_client\" 2>/dev/null || true" &
  done
  wait
  pkill -f "^$MC_DIR/mooncake_master" 2>/dev/null || true
  for _ in $(seq 30); do
    busy=0
    port_open "$MASTER_PORT" && busy=1
    for h in "${HOSTS[@]}"; do
      port_open_host "$h" "$POOL_PORT" && busy=1
    done
    (( busy == 0 )) && return 0
    sleep 1
  done
  return 0
}

wait_mem() {
  local pool=${1// /} need avail
  case ${pool^^} in
    *TB) need=$((${pool%??} * 1024)) ;;
    *GB) need=${pool%??} ;;
    *) need=0 ;;
  esac
  need=$((need + ${STORE_RESERVE_GIB:-300}))
  for i in $(seq 180); do
    avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
    ((avail >= need)) && return 0
    [[ "$i" == 1 ]] && echo "waiting for $need GiB available ($avail GiB now)" >&2
    sleep 5
  done
  echo "only $avail GiB available after 15 min, the pool needs $need GiB" >&2
  return 1
}

write_config() {
  cat <<JSON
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
JSON
}

if [[ "${1:-}" == --stop ]]; then
  stop_store
  exit 0
fi
LOG_DIR=${1:?log dir}
POOL=${2:?pool size}
mkdir -p "$LOG_DIR"

for host in "${HOSTS[@]}"; do
  write_config "$host" | "${SSH[@]}" "root@$host" "cat > /tmp/mooncake_12n.json" \
    || { echo "cannot write the store config on $host" >&2; exit 1; }
done
stop_store

POOL_HOSTS=("$HEAD")
SHARD_POOL="$POOL"
if [[ "$PAIR_POOLS" == all ]]; then
  POOL_HOSTS=("${HOSTS[@]}")
  SHARD_POOL="${AGX_STORE_SHARD_POOL:-450 GB}"
elif [[ "$PAIR_POOLS" == 1 && ${#HOSTS[@]} -ge 8 ]]; then
  POOL_HOSTS=("${HOSTS[0]}" "${HOSTS[2]}" "${HOSTS[4]}" "${HOSTS[6]}")
  SHARD_POOL="${AGX_STORE_SHARD_POOL:-450 GB}"
fi
if [[ "${STORE_DROP_CACHES:-0}" == 1 ]]; then
  for h in "${HOSTS[@]}"; do
    "${SSH[@]}" "root@$h" "sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true" &
  done
  wait
fi
wait_mem "$SHARD_POOL" || exit 1

for port in "$MASTER_PORT" "$POOL_PORT"; do
  for i in $(seq 120); do
    can_bind "$port" && break
    sleep 5
  done
  can_bind "$port" || { echo "$HEAD:$port stayed taken for 10 min" >&2; exit 1; }
done

LEASE=()
[[ -n "${STORE_LEASE_TTL:-}" ]] && LEASE=(--default_kv_lease_ttl "$STORE_LEASE_TTL")

start_store() {
  (setsid "$MC_DIR/mooncake_master" --rpc_address "$HEAD" --rpc_port "$MASTER_PORT" "${LEASE[@]}" \
    >"$LOG_DIR/master.log" 2>&1 < /dev/null &)
  wait_port "$MASTER_PORT" || { echo "mooncake_master did not come up" >&2; return 1; }

  for idx in "${!POOL_HOSTS[@]}"; do
    ph="${POOL_HOSTS[$idx]}"
    "${SSH[@]}" -n -f "root@$ph" "mkdir -p \"$LOG_DIR\" && setsid \"$MC_DIR/mooncake_client\" --host \"$ph\" --port \"$POOL_PORT\" --master_server_address \"$HEAD:$MASTER_PORT\" --metadata_server P2PHANDSHAKE --protocol rdma --device_names \"$DEVICE\" --global_segment_size \"$SHARD_POOL\" >\"$LOG_DIR/client_${ph}.log\" 2>&1 < /dev/null &"
  done

  for ph in "${POOL_HOSTS[@]}"; do
    wait_port_host "$ph" "$POOL_PORT" || { echo "mooncake_client on $ph did not come up" >&2; return 1; }
  done
  echo "mooncake store up: master $HEAD:$MASTER_PORT, pool owners ${POOL_HOSTS[*]} ($SHARD_POOL each, rdma $DEVICE)"
  sleep 10
  port_open "$MASTER_PORT" || { echo "mooncake_master is gone" >&2; return 1; }
  for ph in "${POOL_HOSTS[@]}"; do
    port_open_host "$ph" "$POOL_PORT" || { echo "pool owner on $ph is gone" >&2; return 1; }
  done
}

for attempt in 1 2 3; do
  if start_store; then
    if [[ "${STORE_DROP_CACHES:-0}" == 1 ]]; then
      for h in "${HOSTS[@]}"; do
        "${SSH[@]}" "root@$h" "sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true" &
      done
      true
    fi
    exit 0
  fi
  stop_store
  echo "store start attempt $attempt failed" >&2
done
exit 1
