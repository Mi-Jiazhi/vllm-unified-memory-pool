#!/usr/bin/env bash
# Decode staircase of PLAN_agentx_64card_mtp_humming.md §6.2, run on the D host:
# a TP8 D (start_spec.sh, Humming W4A8 indexed, chunk 2048, no prefix cache) on
# this host fed by a TP8 P on P_HOST over MooncakeConnector, the reference proxy
# on :18300 and staircase_driver_mc.py as in stair_dspark_humming_20261106
# (81,920-token shared prefix + unique suffix, temperature 0, ignore_eos,
# max_tokens 8192, +4 lanes per stair). The driver here also records the
# spec-decode rounds per stair (round_ms, accept_len).
# Usage: run_stair_special.sh TAG P_HOST MAX_BS [KEY=VALUE ...]
#   KEY=VALUE: start_spec.sh knobs for both P and D (e.g. SPEC_METHOD=mtp SPEC_K=2).
set -uo pipefail
TAG=${1:?tag} P=${2:?P host} MAX_BS=${3:?max bs}
shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
RUN=$HERE/runs/$TAG
mkdir -p "$RUN"
exec > >(tee -a "$RUN/run.log") 2>&1
D=$(ifconfig bond1 | awk '/inet /{print $2}')
PY=/dockerdata/.vllm_main/bin/python
MODEL=/dockerdata/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1
PROXY_PY=$HERE/../agentx_12node_20261103/scripts12n/mc_proxy.py
REMOTE=/dockerdata/ukv3m/agentx_repro/stair_mtp
SSH=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR
     -o ConnectTimeout=10 -p 36022 "root@$P")
KNOBS=("$@")
GH="$P $D"
export no_proxy="127.0.0.1,localhost,$P,$D" NO_PROXY="127.0.0.1,localhost,$P,$D"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

healthy() { curl -sf -o /dev/null --max-time 3 "$1/health"; }
teardown() {
  echo "$(date +%T) teardown"
  [[ -n "${DRIVER:-}" ]] && kill -TERM -- "-$DRIVER" 2>/dev/null
  [[ -n "${PROXY:-}" ]] && kill -TERM -- "-$PROXY" 2>/dev/null
  [[ -n "${DPID:-}" ]] && kill -TERM -- "-$DPID" 2>/dev/null
  "${SSH[@]}" "bash /tmp/killvllm.sh" >/dev/null 2>&1
  sleep 20
  [[ -n "${DRIVER:-}" ]] && kill -KILL -- "-$DRIVER" 2>/dev/null
  # By process group only: other work on this host has its own resource trackers.
  [[ -n "${DPID:-}" ]] && kill -KILL -- "-$DPID" 2>/dev/null
  "${SSH[@]}" "cat $REMOTE/runs/$TAG/prefill.log" > "$RUN/prefill.log" 2>/dev/null
  echo "$(date +%T) done"
}
trap teardown EXIT

busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2048' | wc -l)
pbusy=$("${SSH[@]}" "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '\$1 > 2048' | wc -l")
[[ $busy == 0 && $pbusy == 0 ]] || { echo "GPUs busy: D $busy, P $pbusy"; trap - EXIT; exit 1; }

echo "$(date +%T) start $TAG: P $P, D $D, max_bs $MAX_BS, knobs ${KNOBS[*]}"
"${SSH[@]}" "mkdir -p $REMOTE/runs/$TAG && cat > $REMOTE/start_spec.sh" < "$HERE/start_spec.sh"
# shellcheck disable=SC2029
"${SSH[@]}" "cd $REMOTE && (setsid env MODEL_PATH=$MODEL INST_PORT=8100 INST_BOOTSTRAP_PORT=8998 \
  GROUP_HOSTS='$GH' P_STORE=0 RETENTION=2048 ${KNOBS[*]} bash start_spec.sh prefill \
  > runs/$TAG/prefill.log 2>&1 < /dev/null &)"
setsid env MODEL_PATH="$MODEL" INST_PORT=8200 GROUP_HOSTS="$GH" "${KNOBS[@]}" \
  bash "$HERE/start_spec.sh" decode > "$RUN/decode.log" 2>&1 < /dev/null &
DPID=$!
for _ in $(seq 360); do
  healthy "http://$P:8100" && healthy "http://127.0.0.1:8200" && break
  kill -0 "$DPID" 2>/dev/null || { echo "D exited during startup"; exit 1; }
  sleep 10
done
healthy "http://$P:8100" && healthy "http://127.0.0.1:8200" || { echo "instances not healthy"; exit 1; }
echo "$(date +%T) P and D healthy"
grep -h "GPU KV cache size" "$RUN/decode.log" | tail -1

setsid "$PY" "$PROXY_PY" --port 18300 --prefiller-hosts "$P" --prefiller-ports 8100 \
  --prefiller-bootstrap-ports 8998 --decoder-hosts "$D" --decoder-ports 8200 \
  > "$RUN/proxy.log" 2>&1 < /dev/null &
PROXY=$!
for _ in $(seq 60); do curl -sf -o /dev/null http://127.0.0.1:18300/healthcheck && break; sleep 2; done

cd "$HERE" || exit 1
setsid "$PY" staircase_driver_mc.py --model "$MODEL" --served-model dsv4-pro \
  --proxy-url http://127.0.0.1:18300 --prefill-url "http://$P:8100" --decode-url http://127.0.0.1:8200 \
  --parts-file prompt_parts_81920.json --out-dir "$RUN/stair" --start 4 --step 4 --max-bs "$MAX_BS" \
  > "$RUN/driver.log" 2>&1 < /dev/null &
DRIVER=$!
wait "$DRIVER"
echo "$(date +%T) driver exit $?"
