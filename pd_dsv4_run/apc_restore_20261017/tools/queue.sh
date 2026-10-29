#!/usr/bin/env bash
W=/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261017/run_restore.sh
bash $W C0_noconserve_apc 0 0 UNIFIED_KV_CONSERVE_POOL=0; echo "C0 rc=$?"; sleep 10
bash $W R0_perm_norestore 1 0; echo "R0 rc=$?"; sleep 10
bash $W R2_noperm_restore 0 1; echo "R2 rc=$?"
