#!/usr/bin/env bash
# Copy the serving environment (model, dataset, venvs, frozen tree, scripts,
# JIT caches) from SRC to DST, both reachable on port 36022. Model blobs go in
# NSTREAMS parallel tar-over-ssh streams, everything else in one more.
# Usage: copy_node.sh SRC_IP DST_IP
set -euo pipefail
SRC=$1
DST=$2
NSTREAMS=${NSTREAMS:-8}
LOG=${LOG_DIR:-/root/.ukv12/copylog}/${SRC}_to_${DST}.log
mkdir -p "$(dirname "$LOG")"
SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=no -o LogLevel=ERROR -p 36022"
HUB=/dockerdata/.cache/huggingface/hub
# Only the repos the run reads; some sources cache other models too.
# SW_ONLY=1 skips them (software re-sync).
# Comma-joined: ssh flattens the remote argv into one string.
REPOS="models--deepseek-ai--DeepSeek-V4-Pro,datasets--semianalysisai--cc-traces-weka-062126-256k,models--sgl-project--DeepSeek-V4-Flash-FP8"
[[ "${SW_ONLY:-0}" == 1 ]] && REPOS=none
REST=(
  /dockerdata/.cache/huggingface/datasets
  /dockerdata/ukv3m/venv
  /dockerdata/ukv3m/agentx_repro/aiperf-venv
  /dockerdata/ukv3m/agentx_repro/trees/headrb1_fix
  /dockerdata/ukv3m/agentx_repro/trees/headrb1_fix_ext
  /dockerdata/ukv3m/agentx_repro/scripts4n
  /root/.local/share/uv/python
  /root/.cache/aiperf /root/.cache/vllm /root/.cache/flashinfer
  /root/.tilelang /root/.triton /root/.nv
)

# shellcheck disable=SC2029
ssh $SSH_OPTS root@"$SRC" bash -s -- "$DST" "$NSTREAMS" "$HUB" "$REPOS" "${REST[@]}" >"$LOG" 2>&1 <<'EOF'
set -euo pipefail
DST=$1 N=$2 HUB=$3; REPOS=(); [[ $4 == none ]] || IFS=, read -ra REPOS <<<"$4"; shift 4
TO="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o LogLevel=ERROR -c aes128-gcm@openssh.com -o Compression=no -p 36022 root@$DST"
cd /
DIRS=()
for repo in "${REPOS[@]}"; do DIRS+=("${HUB#/}/$repo"); done
# Greedy bins by size over the big files of the repos; small files with the rest.
: > /tmp/copy_big.$DST
((${#DIRS[@]})) && find "${DIRS[@]}" -type f -size +64M -printf '%s %p\n' | sort -rn > /tmp/copy_big.$DST
python3 - "$N" /tmp/copy_big.$DST <<'PY'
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
{ ((${#DIRS[@]})) && find "${DIRS[@]}" ! -type d \( ! -type f -o -size -65M \)
  for p in "$@"; do [[ -e $p ]] && echo "${p#/}"; done; } > /tmp/copy_rest.$DST
start=$(date +%s)
# Directories first: parallel extractions creating the same parent race, and
# the loser fails to open its file.
{ ((${#DIRS[@]})) && find "${DIRS[@]}" -type d; for p in "$@"; do [[ -d $p ]] && find "${p#/}" -type d; done; } \
  | tar cf - --no-recursion -T - | $TO "tar xf - -C /"
pids=()
for ((i = 0; i < N; i++)); do
  [[ -s /tmp/copy_big.$DST.$i ]] || continue
  tar cf - -T /tmp/copy_big.$DST.$i | $TO "tar xf - -C /" &
  pids+=($!)
done
tar cf - -T /tmp/copy_rest.$DST | $TO "mkdir -p /root/.local/share/uv /root/.cache && tar xf - -C /" &
pids+=($!)
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "copy $(hostname -I | awk '{print $1}') -> $DST rc=$rc in $(( $(date +%s) - start )) s"
exit $rc
EOF
