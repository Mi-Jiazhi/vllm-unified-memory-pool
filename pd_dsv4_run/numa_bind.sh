# Sourced by the P/D launch scripts: run each engine on the NUMA node its GPUs
# attach to, so its model threads launch kernels without crossing sockets.
#
#   pd_numa_launch <array-var> <role> <setting> <gpu-ids>
#
# Sets <array-var> to a command prefix (empty when not binding). <setting> is
# UNIFIED_KV_PD_{PREFILL,DECODE}_NUMA_NODE: a node number forces that node,
# "none" disables binding, empty picks the node shared by all <gpu-ids>
# (nvidia-smi indices) and skips binding if they span nodes. Spawned workers
# inherit the binding.
pd_numa_launch() {
  local -n _launch="$1"
  local role="$2" setting="$3" gpus="$4" node="" gpu bus gpu_node
  _launch=()
  if [[ "$setting" == "none" ]] || ! command -v numactl >/dev/null 2>&1; then
    return 0
  fi
  if [[ -n "$setting" ]]; then
    node="$setting"
  else
    for gpu in ${gpus//,/ }; do
      bus=$(nvidia-smi -i "$gpu" --query-gpu=pci.bus_id --format=csv,noheader \
        2>/dev/null) || return 0
      # nvidia-smi: 00000000:84:00.0, sysfs: 0000:84:00.0
      bus="${bus:4}"
      gpu_node=$(cat "/sys/bus/pci/devices/${bus,,}/numa_node" 2>/dev/null) \
        || return 0
      if (( gpu_node < 0 )) || [[ -n "$node" && "$gpu_node" != "$node" ]]; then
        return 0
      fi
      node="$gpu_node"
    done
    [[ -n "$node" ]] || return 0
  fi
  echo "numa: $role engine bound to node $node" >&2
  _launch=(numactl --cpunodebind="$node" --preferred="$node")
}
