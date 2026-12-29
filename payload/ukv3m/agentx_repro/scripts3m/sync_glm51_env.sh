#!/usr/bin/env bash
# Fast 8-stream tar-over-ssh sync of GLM-5.1-FP8 + venv_hk0118 + kc1_glm_p16_dp4 + JIT caches.
# Usage: sync_glm51_env.sh SRC_IP DST_IP [NSTREAMS]
set -euo pipefail
SRC=$1
DST=$2
NSTREAMS=${3:-8}

SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022"
PATHS=(
  "dockerdata/.cache/huggingface/hub/models--zai-org--GLM-5.1-FP8"
  "dockerdata/ukv3m/venv_hk0118"
  "dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4"
  "dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_ext"
  "root/.local/share/uv/python"
  "root/.cache/vllm/deep_gemm"
  "root/.cache/vllm/flashinfer_autotune_cache"
  "root/.cache/flashinfer"
)
PATHS_CSV=$(IFS=,; echo "${PATHS[*]}")

run_copy() {
  bash -s -- "$DST" "$NSTREAMS" "$PATHS_CSV" <<'EOF'
set -euo pipefail
DST=$1 N=$2
IFS=, read -ra RAW <<< "$3"
ALL=()
cd /
for p in "${RAW[@]}"; do
  [[ -e "/$p" ]] && ALL+=("$p")
done
((${#ALL[@]})) || { echo "nothing to copy"; exit 1; }

TO="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -c aes128-gcm@openssh.com -o Compression=no -p 36022 root@$DST"

find "${ALL[@]}" -type f -size +64M -printf '%s %p\n' | sort -rn > "/tmp/sync_glm51_big.$DST"
/dockerdata/ukv3m/venv_hk0118/bin/python - "$N" "/tmp/sync_glm51_big.$DST" <<'PY'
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
    print(f"  stream {i}: {len(names)} big files ({sz/1e9:.1f} GB)", flush=True)
PY
find "${ALL[@]}" ! -type d \( ! -type f -o -size -65M \) > "/tmp/sync_glm51_rest.$DST"

start=$(date +%s)
echo "Creating directory skeleton on $DST..."
find "${ALL[@]}" -type d | tar cf - --no-recursion -T - | $TO "tar xf - -C /"

pids=()
for ((i = 0; i < N; i++)); do
  [[ -s "/tmp/sync_glm51_big.$DST.$i" ]] || continue
  tar cf - -T "/tmp/sync_glm51_big.$DST.$i" | $TO "tar xf - -C /" &
  pids+=($!)
done
tar cf - -T "/tmp/sync_glm51_rest.$DST" | $TO "tar xf - -C /" &
pids+=($!)

rc=0
for p in "${pids[@]}"; do
  wait "$p" || rc=1
done
elapsed=$(( $(date +%s) - start ))
echo "SYNC -> $DST rc=$rc in ${elapsed}s"
exit $rc
EOF
}

if [[ "$SRC" == "local" || "$SRC" == "28.12.128.166" ]]; then
  run_copy
else
  # shellcheck disable=SC2029
  ssh $SSH_OPTS "root@$SRC" "$(declare -f run_copy); DST=$DST NSTREAMS=$NSTREAMS PATHS_CSV=$PATHS_CSV run_copy"
fi
