#!/usr/bin/env bash
# Copy the main-baseline serving software (PLAN_agentx_12node_main_baseline.md
# §2.1: /dockerdata/vllm with its fixes and build products, the /dockerdata/.vllm
# venv, FlashInfer and the other JIT caches) from SRC to DST, both reachable on
# port 36022. Files over 64 MiB go in NSTREAMS parallel tar-over-ssh streams,
# the rest in one more. The caches are content-keyed, so they merge into DST's.
# Usage: copy_main.sh SRC_IP DST_IP
set -euo pipefail
SRC=$1
DST=$2
NSTREAMS=${NSTREAMS:-8}
LOG=${LOG_DIR:-/root/.ukv12/copylog}/main_${SRC}_to_${DST}.log
mkdir -p "$(dirname "$LOG")"
SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=no -o LogLevel=ERROR -p 36022"
PATHS=(
  /dockerdata/vllm /dockerdata/.vllm
  /root/.cache/flashinfer /root/.cache/vllm /root/.triton /root/.nv /tmp/torchinductor_root
)

# shellcheck disable=SC2029
ssh $SSH_OPTS root@"$SRC" bash -s -- "$DST" "$NSTREAMS" "${PATHS[@]}" >"$LOG" 2>&1 <<'EOF'
set -euo pipefail
DST=$1 N=$2; shift 2
TO="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o LogLevel=ERROR -c aes128-gcm@openssh.com -o Compression=no -p 36022 root@$DST"
cd /
DIRS=()
for p in "$@"; do [[ -e $p ]] && DIRS+=("${p#/}"); done
find "${DIRS[@]}" -type f -size +64M -printf '%s %p\n' | sort -rn > /tmp/copym_big.$DST
/dockerdata/.vllm/bin/python - "$N" /tmp/copym_big.$DST <<'PY'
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
find "${DIRS[@]}" ! -type d \( ! -type f -o -size -65M \) > /tmp/copym_rest.$DST
start=$(date +%s)
# Directories first: parallel extractions creating the same parent race.
find "${DIRS[@]}" -type d | tar cf - --no-recursion -T - | $TO "tar xf - -C /"
pids=()
for ((i = 0; i < N; i++)); do
  [[ -s /tmp/copym_big.$DST.$i ]] || continue
  tar cf - -T /tmp/copym_big.$DST.$i | $TO "tar xf - -C /" &
  pids+=($!)
done
tar cf - -T /tmp/copym_rest.$DST | $TO "tar xf - -C /" &
pids+=($!)
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "copy $(hostname -I | awk '{print $1}') -> $DST rc=$rc in $(( $(date +%s) - start )) s"
exit $rc
EOF
