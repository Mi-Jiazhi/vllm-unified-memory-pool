#!/usr/bin/env bash
# Fast 8-stream tar-over-ssh sync of DeepSeek-V3.2 weights.
# Usage: sync_dsv32_weights.sh SRC_IP DST_IP [NSTREAMS]
set -euo pipefail
SRC=$1
DST=$2
NSTREAMS=${3:-8}

SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022"
PATHS_CSV="dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2"

run_copy() {
  local dst="$DST" n="$NSTREAMS" csv="$PATHS_CSV"
  local RAW=()
  IFS=, read -ra RAW <<< "$csv"
  local ALL=()
  cd /
  for p in "${RAW[@]}"; do
    [[ -e "/$p" ]] && ALL+=("$p")
  done
  ((${#ALL[@]})) || { echo "nothing to copy"; exit 1; }

  local TO=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -c aes128-gcm@openssh.com -o Compression=no -p 36022 "root@$dst")

  local already
  already=$("${TO[@]}" -n 'SNAP=/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2/snapshots/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6; if [ -f "$SNAP/config.json" ] && [ "$(ls "$SNAP"/*.safetensors 2>/dev/null | wc -l)" -eq 163 ]; then echo YES; else echo NO; fi')
  if [[ "$already" == "YES" ]]; then
    echo "SKIP $dst: DeepSeek-V3.2 already complete (163 safetensors)"
    exit 0
  fi

  find "${ALL[@]}" -type f -size +64M -printf '%s %p\n' | sort -rn > "/tmp/sync_dsv32_big.$dst"
  /dockerdata/ukv3m/venv_hk0118/bin/python - "$n" "/tmp/sync_dsv32_big.$dst" <<'PY'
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
  find "${ALL[@]}" ! -type d \( ! -type f -o -size -65M \) > "/tmp/sync_dsv32_rest.$dst"

  local start
  start=$(date +%s)
  echo "$(date -Is) Creating directory skeleton on $dst..."
  find "${ALL[@]}" -type d | tar cf - --no-recursion -T - | "${TO[@]}" "tar xf - -C /"

  local pids=()
  local i
  for ((i = 0; i < n; i++)); do
    [[ -s "/tmp/sync_dsv32_big.$dst.$i" ]] || continue
    tar cf - -T "/tmp/sync_dsv32_big.$dst.$i" | "${TO[@]}" "tar xf - -C /" &
    pids+=($!)
  done
  tar cf - -T "/tmp/sync_dsv32_rest.$dst" | "${TO[@]}" "tar xf - -C /" &
  pids+=($!)

  local rc=0 p
  for p in "${pids[@]}"; do
    wait "$p" || rc=1
  done
  local elapsed=$(( $(date +%s) - start ))
  local cnt
  cnt=$("${TO[@]}" -n 'ls /dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2/snapshots/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/*.safetensors 2>/dev/null | wc -l')
  echo "$(date -Is) SYNC -> $dst rc=$rc safetensors=$cnt in ${elapsed}s"
  [[ "$rc" -eq 0 && "$cnt" -eq 163 ]]
}

if [[ "$SRC" == "local" || "$SRC" == "28.12.128.166" ]]; then
  run_copy
else
  # shellcheck disable=SC2029
  ssh $SSH_OPTS -n "root@$SRC" "$(declare -f run_copy); DST=$DST NSTREAMS=$NSTREAMS PATHS_CSV=$PATHS_CSV run_copy"
fi
