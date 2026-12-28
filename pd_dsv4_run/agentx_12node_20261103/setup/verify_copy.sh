#!/usr/bin/env bash
# Compare file count and total bytes of every copied path on each node with 129.209.
PATHS="/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Pro /dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k /dockerdata/.cache/huggingface/hub/models--sgl-project--DeepSeek-V4-Flash-FP8 /dockerdata/.cache/huggingface/datasets /dockerdata/ukv3m/venv /dockerdata/ukv3m/agentx_repro/aiperf-venv /dockerdata/ukv3m/agentx_repro/trees/headrb1_fix /dockerdata/ukv3m/agentx_repro/trees/headrb1_fix_ext /root/.local/share/uv/python /root/.cache/aiperf"
CMD="for p in $PATHS; do echo \"\$p \$(find \$p -type f 2>/dev/null | wc -l) \$(find \$p -type f -printf '%s\n' 2>/dev/null | awk '{s+=\$1} END {print s+0}')\"; done"
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o LogLevel=ERROR -p 36022"
ref=$($SSH root@28.12.129.209 "$CMD")
for ip in ${@:-$(cat /root/.ukv12/nodes.txt)}; do
  got=$($SSH root@$ip "$CMD")
  if [[ "$got" == "$ref" ]]; then echo "$ip OK"; else echo "$ip MISMATCH"; diff <(echo "$ref") <(echo "$got"); fi
done
