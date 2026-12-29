#!/usr/bin/env bash
# Diagnostics: T0 bench with spinner.py resident on every P GPU (GPU 0-3 on A
# and B), as MPS clients of the case's daemon. Needs UKV_FORCE_MPS=1 and the
# MPS pipe env on the engines. Env from run_case_3m.py hooks: AGX_ROOT,
# VLLM_PYTHON, PAIR_B, PAIR_B_SSH_PORT, CASE_DIR.
set -u
D=$AGX_ROOT/diag_census
SPIN_ENV="CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps/log CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH SPIN_BUILD_DIR=/tmp/ukv_spinner_build CUDA_VISIBLE_DEVICES=0,1,2,3 ${SPIN_EXTRA_ENV:-}"
SSH_B=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p "$PAIR_B_SSH_PORT" "root@$PAIR_B")

mkdir -p /tmp/ukv_spinner_build
env $SPIN_ENV "$VLLM_PYTHON" "$D/spinner.py" > "$CASE_DIR/spinner_a.log" 2>&1 &
a_pid=$!
"${SSH_B[@]}" "mkdir -p /tmp/ukv_spinner_build; setsid nohup env $SPIN_ENV $VLLM_PYTHON $D/spinner.py > /tmp/ukv_spinner_b.log 2>&1 < /dev/null & echo \$! > /tmp/ukv_spinner_b.pid"
for _ in $(seq 180); do
  a=$(grep -c "spinner device" "$CASE_DIR/spinner_a.log" 2>/dev/null)
  b=$("${SSH_B[@]}" "grep -c 'spinner device' /tmp/ukv_spinner_b.log 2>/dev/null")
  [[ "${a:-0}" -ge 4 && "${b:-0}" -ge 4 ]] && break
  sleep 2
done
echo "spinners up: A=$a B=$b"
rc=0
"$VLLM_PYTHON" "$AGX_ROOT/scripts3m/bench_prefill_chunk.py" || rc=$?
kill -TERM "$a_pid"; wait "$a_pid"
"${SSH_B[@]}" 'kill -TERM $(cat /tmp/ukv_spinner_b.pid); for i in $(seq 60); do grep -q "stopped cleanly" /tmp/ukv_spinner_b.log && break; sleep 1; done; cat /tmp/ukv_spinner_b.log' > "$CASE_DIR/spinner_b.log" 2>&1
tail -1 "$CASE_DIR/spinner_a.log"; tail -1 "$CASE_DIR/spinner_b.log"
exit $rc
