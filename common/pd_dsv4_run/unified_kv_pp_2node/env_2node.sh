# Sourced by the two-node scripts (PLAN_unified_kv_pp_2node.md §5.1) on both
# hosts: A (head, stage 0 of P and D) and B (stage 1, headless).
A_IP=28.12.25.181
B_IP=28.12.128.166
SSH_B="ssh -o BatchMode=yes -o ServerAliveInterval=30 root@$B_IP"
# Process group ports, below the ephemeral range (32768-60999).
P_MASTER_PORT=29610
D_MASTER_PORT=29710
my_ip() { ifconfig bond1 | awk '/inet /{print $2}'; }
# VLLM_HOST_IP: the head's scheduler-output queue and the Mooncake store
# client both take this host's address from get_ip(); each host sets its own.
# VLLM_NIXL_SIDE_CHANNEL_HOST: the P / D handshake listeners run in the head's
# EngineCores, and B's workers dial them there.
# MC_MAX_MR_SIZE: register large segments in 1 GiB MRs (one huge MR soft-locks
# the host for tens of seconds on deregistration).
NET_ENV=(VLLM_HOST_IP="$(my_ip)" NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1
  NCCL_IB_GID_INDEX=3 NCCL_IB_HCA=mlx5_bond NCCL_CUMEM_ENABLE=0
  VLLM_NIXL_SIDE_CHANNEL_HOST="$A_IP"
  MC_MAX_MR_SIZE=1073741824
  MOONCAKE_CONFIG_PATH=/tmp/mooncake_2node.json)
