#!/usr/bin/env bash
# UKV 4P4D AgentX burst, P256 then P320, on the eight hosts of task ..20de3481
# (Group 2): hg10 + the three out-of-band control-plane optimizations, without
# UNIFIED_KV_POLL_NOTIFS_WHILE_BUSY (bisA2 showed it is what faults the MPS
# server with Xid 31 under load). One shared Mooncake master on the head,
# least-loaded prefill routing, prompt_token_ids forwarded P -> D.
set -u
cd /dockerdata/ukv3m/agentx_repro/scripts3m
PY=/dockerdata/ukv3m/venv/bin/python
R=/dockerdata/ukv3m/agentx_repro/runs4p4d
PAIRS=(g1:28.12.27.89:28.12.130.156 g2:28.12.25.24:28.12.131.237
       g3:28.12.131.123:28.12.24.176 g4:28.12.129.138:28.12.26.16)
for p in 256 320; do
  tag=ukvhg10_oobnp_4p4d_p$p
  echo "$(date -Is) start $tag"
  "$PY" run_pairs.py --tag "$tag" --parallel "$p" --duration 1800 --grace 600 \
    --tree hg10 --mode-env common_mtp_burst_fairhalokchumoob_nopoll.env \
    --front-proxy ukv_pair_proxy_rs.py --shared-store-host 28.12.27.89 \
    --prefill-routing least_loaded --forward-prompt-token-ids --burst \
    --pairs "${PAIRS[@]}" > "$R/$tag.driver.log" 2>&1
  echo "$(date -Is) end $tag exit=$?"
done
echo "$(date -Is) all done"
