#!/bin/bash
# S8c: S8a rerun after imports stopped waiting behind P1 prefills (budget reserve + lookahead bypass).
R=mlx5_bond_1:1,mlx5_bond_2:1,mlx5_bond_3:1,mlx5_bond_4:1,mlx5_bond_5:1,mlx5_bond_6:1,mlx5_bond_7:1,mlx5_bond_8:1
export UKV_P_UCX_NET_DEVICES="bond1,$R" UKV_P2_UCX_NET_DEVICES="bond1,$R" UKV_P2_STORE=1
HOOK="\"\$VLLM_PYTHON\" \"\$AGX_ROOT/scripts_p2i/smoke_p2i.py\""
cd /dockerdata/ukv3m/agentx_repro/scripts_p2i
bash queue_p2i.sh s8c_agx_followup_admit followup 64:1800 -- "$HOOK"
