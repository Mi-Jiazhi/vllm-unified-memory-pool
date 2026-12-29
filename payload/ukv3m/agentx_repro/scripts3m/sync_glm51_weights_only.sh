#!/usr/bin/env bash
# Fast 8-stream tar-over-ssh sync of GLM-5.1-FP8 weights only (SRC_IP -> DST_IP).
set -euo pipefail
SRC=$1
DST=$2
N=${3:-8}
SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022"
REL="dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8"

run_on_src() {
  bash -s -- "$DST" "$N" "$REL" <<'INNER'
set -euo pipefail
DST=$1 N=$2 REL=$3
cd /
TO="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -c aes128-gcm@openssh.com -o Compression=no -p 36022 root@$DST"
find "$REL" -type f -size +64M -printf '%s %p\n' | sort -rn > "/tmp/sync_glm51_w_big.$DST"
/dockerdata/ukv3m/venv_hk0118/bin/python - "$N" "/tmp/sync_glm51_w_big.$DST" <<'PY'
import sys
n, path = int(sys.argv[1]), sys.argv[2]
bins = [[0, []] for _ in range(n)]
for line in open(path):
    size, name = line.rstrip("\n").split(" ", 1)
    b = min(bins, key=lambda x: x[0])
    b[0] += int(size)
    b[1].append(name)
for i, (sz, names) in enumerate(bins):
    open(f"{path}.{i}", "w").write("\n".join(names) + ("\n" if names else ""))
    print(f"  [{path.split('.')[-1]}] stream {i}: {len(names)} files ({sz/1e9:.1f} GB)", flush=True)
PY
find "$REL" ! -type d \( ! -type f -o -size -65M \) > "/tmp/sync_glm51_w_rest.$DST"

t0=$(date +%s)
echo "[$(date -Is)] Syncing $REL -> $DST ($N streams)..."
find "$REL" -type d | tar cf - --no-recursion -T - | $TO "tar xf - -C /"
pids=()
for ((i = 0; i < N; i++)); do
  [[ -s "/tmp/sync_glm51_w_big.$DST.$i" ]] || continue
  tar cf - -T "/tmp/sync_glm51_w_big.$DST.$i" | $TO "tar xf - -C /" &
  pids+=($!)
done
if [[ -s "/tmp/sync_glm51_w_rest.$DST" ]]; then
  tar cf - -T "/tmp/sync_glm51_w_rest.$DST" | $TO "tar xf - -C /" &
  pids+=($!)
fi
fail=0
for pid in "${pids[@]}"; do
  wait "$pid" || fail=1
done
t1=$(date +%s)
echo "[$(date -Is)] Sync -> $DST finished in $((t1 - t0))s (fail=$fail)"
exit "$fail"
INNER
}

if [[ "$SRC" == "local" || "$SRC" == "28.12.128.166" ]]; then
  run_on_src
else
  ssh $SSH_OPTS root@"$SRC" "$(declare -f run_on_src); DST='$DST' N='$N' REL='$REL'; run_on_src"
fi
