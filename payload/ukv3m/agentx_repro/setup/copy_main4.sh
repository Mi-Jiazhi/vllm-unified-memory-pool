#!/usr/bin/env bash
# Copy the serving environment of the 4-node main-baseline group
# (PLAN_agentx_12node_main_baseline.md §6.6) from SRC to DST, both reachable on
# port 36022: the V4-Pro weights and the AgentX dataset, the /dockerdata/.vllm
# venv, uv Python and the JIT caches; with WITH_TOKENIZER=1 (the head, where
# AIPerf runs) also the AIPerf tokenizer repo, in full: offline AIPerf rejects
# a cached snapshot with any file missing. Files over 64 MiB go in NSTREAMS
# parallel tar-over-ssh streams, everything else in one more.
# The baseline tree (/dockerdata/vllm_main) is copied separately.
# PATHS (comma-separated, relative to /) copies only those paths instead.
# Usage: [WITH_TOKENIZER=1] [PATHS=a,b] copy_main4.sh SRC_IP DST_IP
set -euo pipefail
SRC=$1
DST=$2
NSTREAMS=${NSTREAMS:-8}
LOG=${LOG_DIR:-/root/.ukv12/copylog}/main4_${SRC}_to_${DST}.log
mkdir -p "$(dirname "$LOG")"
SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022"
HUB=dockerdata/.cache/huggingface/hub
FULL="$HUB/models--deepseek-ai--DeepSeek-V4-Pro,$HUB/datasets--semianalysisai--cc-traces-weka-062126-256k"
[[ "${WITH_TOKENIZER:-0}" == 1 ]] && FULL="$FULL,$HUB/models--sgl-project--DeepSeek-V4-Flash-FP8"
REST="dockerdata/.cache/huggingface/datasets,dockerdata/.vllm,root/.local/share/uv/python,root/.cache/flashinfer,root/.cache/vllm,root/.triton,root/.nv,root/.tilelang"
# ssh drops empty remote arguments; "none" names no existing path.
if [[ -n "${PATHS:-}" ]]; then FULL=$PATHS; REST=none; fi

# shellcheck disable=SC2029
ssh $SSH_OPTS root@"$SRC" bash -s -- "$DST" "$NSTREAMS" "$FULL" "$REST" >"$LOG" 2>&1 <<'EOF'
set -euo pipefail
DST=$1 N=$2
exist() { local out=(); IFS=, read -ra all <<<"$1"; for p in "${all[@]}"; do [[ -e /$p ]] && out+=("$p"); done; echo "${out[@]}"; }
cd /
read -ra FULL <<<"$(exist "$3")"; read -ra REST <<<"$(exist "$4")"
TO="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -c aes128-gcm@openssh.com -o Compression=no -p 36022 root@$DST"
BIGSRC=("${FULL[@]}" "${REST[@]}")
ALL=("${BIGSRC[@]}")
# find with no path would walk / (cwd).
((${#BIGSRC[@]})) || { echo "nothing to copy from $(hostname -I)"; exit 1; }
find "${BIGSRC[@]}" -type f -size +64M -printf '%s %p\n' | sort -rn > /tmp/copy4_big.$DST
# Hosts seeded from 25.175 have the venv only at /dockerdata/.vllm_main.
PY=/dockerdata/.vllm/bin/python
[[ -x $PY ]] || PY=/dockerdata/.vllm_main/bin/python
"$PY" - "$N" /tmp/copy4_big.$DST <<'PY'
import sys
n, path = int(sys.argv[1]), sys.argv[2]
bins = [[0, []] for _ in range(n)]
for line in open(path):
    size, name = line.rstrip("\n").split(" ", 1)
    b = min(bins, key=lambda x: x[0])
    b[0] += int(size)
    b[1].append(name)
for i, (_, names) in enumerate(bins):
    open(f"{path}.{i}", "w").write("\n".join(names) + ("\n" if names else ""))
PY
find "${BIGSRC[@]}" ! -type d \( ! -type f -o -size -65M \) > /tmp/copy4_rest.$DST
start=$(date +%s)
# Directories first: parallel extractions creating the same parent race.
find "${ALL[@]}" -type d | tar cf - --no-recursion -T - | $TO "tar xf - -C /"
pids=()
for ((i = 0; i < N; i++)); do
  [[ -s /tmp/copy4_big.$DST.$i ]] || continue
  tar cf - -T /tmp/copy4_big.$DST.$i | $TO "tar xf - -C /" &
  pids+=($!)
done
tar cf - -T /tmp/copy4_rest.$DST | $TO "tar xf - -C /" &
pids+=($!)
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "copy $(hostname -I | awk '{print $1}') -> $DST rc=$rc in $(( $(date +%s) - start )) s"
exit $rc
EOF
