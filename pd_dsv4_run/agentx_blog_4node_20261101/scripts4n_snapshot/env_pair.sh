# Sourced by the scripts3m launchers on both hosts of a pair. A is the head
# (orchestrator, API servers), B the second host.
# Required env: PAIR_A, PAIR_B. Optional: PAIR_B_SSH_PORT (default 22),
# UKV_LAYOUT (pp | split | quad, default pp); quad also needs QUAD_D_A,
# QUAD_D_B (D's hosts; A and B then hold P only).
A_IP=${PAIR_A:?set PAIR_A}
B_IP=${PAIR_B:?set PAIR_B}
D_A_IP=${QUAD_D_A:-}
D_B_IP=${QUAD_D_B:-}
SSH_B="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -p ${PAIR_B_SSH_PORT:-22} root@$B_IP"
# Process group ports, below the ephemeral range (32768-60999).
P_MASTER_PORT=29610
D_MASTER_PORT=29710
my_ip() { ifconfig bond1 | awk '/inet /{print $2}'; }
# VLLM_HOST_IP: the head's scheduler-output queue and the Mooncake store
# client both take this host's address from get_ip(); each host sets its own.
# VLLM_NIXL_SIDE_CHANNEL_HOST: under pp the P / D handshake listeners run in
# the head's EngineCores and B's workers dial them there; under split each
# host runs a whole engine and listens on its own address; under quad P's
# listener is on A and D's on QUAD_D_A (ROLE is the caller's role).
# MC_MAX_MR_SIZE: register large segments in 1 GiB MRs (one huge MR soft-locks
# the host for tens of seconds on deregistration).
if [[ "${UKV_LAYOUT:-pp}" == split ]]; then
  SIDE_HOST="$(my_ip)"
elif [[ "${UKV_LAYOUT:-pp}" == quad && "${ROLE:-prefill}" == decode ]]; then
  SIDE_HOST="${D_A_IP:?set QUAD_D_A}"
else
  SIDE_HOST="$A_IP"
fi
NET_ENV=(VLLM_HOST_IP="$(my_ip)" NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1
  NCCL_IB_GID_INDEX=3 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0
  VLLM_NIXL_SIDE_CHANNEL_HOST="$SIDE_HOST"
  MC_MAX_MR_SIZE=1073741824
  MOONCAKE_CONFIG_PATH=/tmp/mooncake_3m.json)
