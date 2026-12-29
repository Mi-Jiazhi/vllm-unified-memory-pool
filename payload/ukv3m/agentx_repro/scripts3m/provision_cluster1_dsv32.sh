#!/usr/bin/env bash
# Fast 2-stage fan-out provisioning of Cluster 1 (DeepSeek-V3.2 + UKV Opt v2 + Base/HiSparse DP8 + AIPerf)
# Stage 1: local -> 28.12.24.218 (head) & 28.12.128.37 (worker-0) in parallel
# Stage 2: 28.12.24.218 -> 28.12.27.154 & 28.12.128.37 -> 28.12.27.87 in parallel
set -euo pipefail

HEAD=28.12.24.218
W0=28.12.128.37
W1=28.12.27.154
W2=28.12.27.87
ALL_HOSTS=("$HEAD" "$W0" "$W1" "$W2")

SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -c aes128-gcm@openssh.com -o Compression=no -p 36022)

COMMON_PATHS=(
  "dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2"
  "dockerdata/ukv3m/venv_hk0118"
  "dockerdata/.vllm_hisparse"
  "dockerdata/hisparse_run"
  "dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4"
  "dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4_ext"
  "dockerdata/ukv3m/agentx_repro/trees/hisparse_pp_pull"
  "dockerdata/ukv3m/agentx_repro/diag_smcut"
  "dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126"
  "root/.local/share/uv/python"
  "root/.cache/vllm/deep_gemm"
  "root/.cache/vllm/flashinfer_autotune_cache"
  "root/.cache/flashinfer"
)
HEAD_EXTRA=(
  "dockerdata/ukv3m/agentx_repro/aiperf-venv"
  "dockerdata/ukv3m/agentx_repro/scripts3m"
)

copy_local_to_dst() {
  local dst=$1
  local nstreams=$2
  shift 2
  local paths=("$@")
  local existing=()
  cd /
  for p in "${paths[@]}"; do
    [[ -e "/$p" ]] && existing+=("$p")
  done
  local TO=(ssh "${SSH_OPTS[@]}" "root@$dst")

  local big="/tmp/prov_big.$dst"
  local rest="/tmp/prov_rest.$dst"
  find "${existing[@]}" -type f -size +64M -printf '%s %p\n' | sort -rn > "$big"
  /dockerdata/ukv3m/venv_hk0118/bin/python - "$nstreams" "$big" <<'PY'
import sys
n, path = int(sys.argv[1]), sys.argv[2]
bins = [[0, []] for _ in range(n)]
for line in open(path):
    sz, name = line.rstrip("\n").split(" ", 1)
    b = min(bins, key=lambda x: x[0])
    b[0] += int(sz)
    b[1].append(name)
for i, (sz, names) in enumerate(bins):
    open(f"{path}.{i}", "w").write("\n".join(names) + ("\n" if names else ""))
    print(f"  [{path}] stream {i}: {len(names)} big files ({sz/1e9:.1f} GB)", flush=True)
PY
  find "${existing[@]}" ! -type d \( ! -type f -o -size -65M \) > "$rest"

  local t0=$(date +%s)
  echo "[$(date -Is)] Skeleton -> $dst ..."
  find "${existing[@]}" -type d | tar cf - --no-recursion -T - | "${TO[@]}" "tar xf - -C /"

  local pids=()
  for ((i = 0; i < nstreams; i++)); do
    [[ -s "$big.$i" ]] || continue
    tar cf - -T "$big.$i" | "${TO[@]}" "tar xf - -C /" &
    pids+=($!)
  done
  tar cf - -T "$rest" | "${TO[@]}" "tar xf - -C /" &
  pids+=($!)

  local rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  echo "[$(date -Is)] Done local -> $dst rc=$rc in $(( $(date +%s) - t0 ))s"
  return $rc
}

copy_remote_to_remote() {
  local src=$1 dst=$2 nstreams=$3
  local csv
  csv=$(IFS=,; echo "${COMMON_PATHS[*]}")
  echo "[$(date -Is)] Starting remote fan-out $src -> $dst ($nstreams streams)..."
  ssh "${SSH_OPTS[@]}" "root@$src" bash -s -- "$dst" "$nstreams" "$csv" <<'EOF'
set -euo pipefail
DST=$1 N=$2
IFS=, read -ra RAW <<< "$3"
ALL=()
cd /
for p in "${RAW[@]}"; do [[ -e "/$p" ]] && ALL+=("$p"); done
TO=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -c aes128-gcm@openssh.com -o Compression=no -p 36022 "root@$DST")
BIG="/tmp/prov_big.$DST"
REST="/tmp/prov_rest.$DST"
find "${ALL[@]}" -type f -size +64M -printf '%s %p\n' | sort -rn > "$BIG"
/dockerdata/ukv3m/venv_hk0118/bin/python - "$N" "$BIG" <<'PY'
import sys
n, path = int(sys.argv[1]), sys.argv[2]
bins = [[0, []] for _ in range(n)]
for line in open(path):
    sz, name = line.rstrip("\n").split(" ", 1)
    b = min(bins, key=lambda x: x[0])
    b[0] += int(sz)
    b[1].append(name)
for i, (sz, names) in enumerate(bins):
    open(f"{path}.{i}", "w").write("\n".join(names) + ("\n" if names else ""))
PY
find "${ALL[@]}" ! -type d \( ! -type f -o -size -65M \) > "$REST"
T0=$(date +%s)
find "${ALL[@]}" -type d | tar cf - --no-recursion -T - | "${TO[@]}" "tar xf - -C /"
PIDS=()
for ((i = 0; i < N; i++)); do
  [[ -s "$BIG.$i" ]] || continue
  tar cf - -T "$BIG.$i" | "${TO[@]}" "tar xf - -C /" &
  PIDS+=($!)
done
tar cf - -T "$REST" | "${TO[@]}" "tar xf - -C /" &
PIDS+=($!)
RC=0
for p in "${PIDS[@]}"; do wait "$p" || RC=1; done
echo "[$(date -Is)] Done fan-out -> $DST rc=$RC in $(( $(date +%s) - T0 ))s"
exit $RC
EOF
}

echo "[$(date -Is)] === Stage 0: Sync /tmp/killvllm.sh to all Cluster 1 hosts ==="
for h in "${ALL_HOSTS[@]}"; do
  if [[ -f /tmp/killvllm.sh ]]; then
    cat /tmp/killvllm.sh | ssh "${SSH_OPTS[@]}" "root@$h" 'cat > /tmp/killvllm.sh && chmod +x /tmp/killvllm.sh' &
  fi
done
wait

echo "[$(date -Is)] === Stage 1: local -> $HEAD (with head extras) & $W0 in parallel ==="
copy_local_to_dst "$HEAD" 8 "${COMMON_PATHS[@]}" "${HEAD_EXTRA[@]}" &
P1=$!
copy_local_to_dst "$W0" 8 "${COMMON_PATHS[@]}" &
P2=$!
wait "$P1"
wait "$P2"

echo "[$(date -Is)] === Stage 2: $HEAD -> $W1 & $W0 -> $W2 in parallel ==="
copy_remote_to_remote "$HEAD" "$W1" 8 &
P3=$!
copy_remote_to_remote "$W0" "$W2" 8 &
P4=$!
wait "$P3"
wait "$P4"

echo "[$(date -Is)] === Verification on all 4 Cluster 1 hosts ==="
for h in "${ALL_HOSTS[@]}"; do
  ssh "${SSH_OPTS[@]}" "root@$h" '
    ip=$(ifconfig bond1 2>/dev/null | awk "/inet /{print \$2}")
    cnt=$(ls /dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V3.2/snapshots/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/*.safetensors 2>/dev/null | wc -l)
    bsso=$(md5sum /dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4/vllm/v1/unified_kv/_tp_mla_p2p_a2a.so 2>/dev/null | cut -c1-8 || echo NONE)
    hs=$(test -x /dockerdata/.vllm_hisparse/bin/python && echo Y || echo N)
    ukv=$(test -x /dockerdata/ukv3m/venv_hk0118/bin/python && echo Y || echo N)
    printf "%-15s dsv32_st=%s/163 bsso=%s hs=%s ukv=%s\n" "$ip" "$cnt" "$bsso" "$hs" "$ukv"
  ' &
done
wait
echo "[$(date -Is)] === PROVISIONING CLUSTER 1 COMPLETE ==="
