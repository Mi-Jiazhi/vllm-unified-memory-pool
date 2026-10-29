#!/usr/bin/env bash
# Copy the two-node scripts (not runs/) to the same path on B.
set -euo pipefail
HERE=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/unified_kv_pp_2node
source "$HERE/env_2node.sh"
$SSH_B "mkdir -p $HERE"
tar -C "$HERE" --exclude=./runs --exclude=__pycache__ -cf - . | $SSH_B "tar -C $HERE -xpf -"
