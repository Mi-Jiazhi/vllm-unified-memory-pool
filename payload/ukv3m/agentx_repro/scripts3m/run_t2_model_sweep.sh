#!/usr/bin/env bash
# Task 2 Non-UKV (P=PP2xDP4, D=PP2xTP4) sweep runner with automatic early stop:
# Stops remaining higher concurrencies for a model if TWO consecutive concurrency
# levels both have steady-state [900,1800)s standard (25ms^15s) goodput == 0.
#
# Usage:
#   run_t2_model_sweep.sh <dsv32|glm51|mistral4> <FRONT_PORT> <MASTER_PORT> <P1_A> <P1_B> <P2_A> <P2_B> [PAR_LIST...]
set -uo pipefail

if [ "$#" -lt 7 ]; then
  echo "Usage: $0 <dsv32|glm51|mistral4> <FRONT_PORT> <MASTER_PORT> <P1_A> <P1_B> <P2_A> <P2_B> [PAR...]" >&2
  exit 2
fi

MODEL="$1"
FRONT_PORT="$2"
MASTER_PORT="$3"
P1_A="$4"
P1_B="$5"
P2_A="$6"
P2_B="$7"
shift 7

if [ "$#" -gt 0 ]; then
  PARS=("$@")
else
  case "$MODEL" in
    dsv32)    PARS=(32 40 48 56 64 72 80 88 96) ;;
    glm51)    PARS=(8 16 24 32 40 48 56 64) ;;
    mistral4) PARS=(4 8 12 16 20 24 28 32) ;;
    *) echo "Unknown model: $MODEL" >&2; exit 2 ;;
  esac
fi

case "$MODEL" in
  dsv32)
    RUN_ROOT=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32/nonukv_pp2dp4_pp2tp4
    ;;
  glm51)
    RUN_ROOT=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51/nonukv_pp2dp4_pp2tp4
    ;;
  mistral4)
    RUN_ROOT=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4/nonukv_pp2dp4_pp2tp4
    ;;
esac

PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
S3=/dockerdata/ukv3m/agentx_repro/scripts3m
SC=/dockerdata/ukv3m/agentx_repro/experiments/glm51_hisparse_4p4d_d_dp8ep8_ab_20261126/scripts12n
HOSTS=("$P1_A" "$P1_B" "$P2_A" "$P2_B")
SSH_CMD=(ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022)

mkdir -p "$RUN_ROOT"

drop_caches() {
  for h in "${HOSTS[@]}"; do
    timeout 20 "${SSH_CMD[@]}" root@"$h" 'sync && echo 1 > /proc/sys/vm/drop_caches 2>/dev/null || true' &
  done
  wait
  sleep 5
}

zero_streak=0

# Each segment applies the "two consecutive zeros" rule on its own. When a curve is split across
# clusters the boundary pair cannot be observed by either side, which at worst costs one extra
# high-concurrency run (if the segment's first two levels are zero it still stops after them).
for PAR in "${PARS[@]}"; do
  TAG="p${PAR}_nonukv_pp2dp4_pp2tp4"
  CASE_DIR="$RUN_ROOT/$TAG"
  echo "[$(date -Is)] === [T2 $MODEL] START P${PAR} (zero_streak=$zero_streak) -> $CASE_DIR ==="
  drop_caches
  rm -rf "$CASE_DIR"

  rc=1
  for attempt in 1 2; do
    if [ "$attempt" -gt 1 ]; then
      echo "[$(date -Is)] === [T2 $MODEL] RETRY attempt=$attempt for P${PAR} after 20s cooldown ==="
      sleep 20
      drop_caches
      rm -rf "$CASE_DIR"
    fi
    "$PY" -u "$S3/run_2p2d_nonukv_pp2dp4_pp2tp4.py" \
      --model "$MODEL" \
      --tag "$TAG" \
      --run-root "$RUN_ROOT" \
      --pairs "p1:${P1_A}:${P1_B}" "p2:${P2_A}:${P2_B}" \
      --parallel "$PAR" --duration 1800 --grace 600 \
      --front-port "$FRONT_PORT" --master-port "$MASTER_PORT"
    rc=$?
    [ "$rc" -eq 0 ] && break
  done

  if [ "$rc" -ne 0 ]; then
    echo "[$(date -Is)] WARN: [T2 $MODEL] P${PAR} exited with rc=$rc — NOT counting failed run toward zero_streak"
    continue
  fi

  echo "[$(date -Is)] === [T2 $MODEL] ANALYZE $CASE_DIR ==="
  "$PY" "$SC/analyze_12n.py" --output "$CASE_DIR/summary_full.json" "$CASE_DIR" || true
  "$PY" "$SC/analyze_12n.py" --skip-seconds 900 --output "$CASE_DIR/summary_steady900.json" "$CASE_DIR" || true

  # Extract steady & full standard (25ms^15s) goodput and check early-stop rule
  verdict=$("$PY" - "$CASE_DIR/summary_steady900.json" "$CASE_DIR/summary_full.json" <<'PY'
import json, sys
def get_std(path):
    try:
        data = json.load(open(path))
        row = data[0] if isinstance(data, list) else data
        if row.get('status') != 'completed':
            return None, None
        sla = (row.get('joint_sla') or {}).get('standard_25ms_15s') or {}
        gp = sla.get('joint_goodput_tok_s')
        att = sla.get('joint_attainment_pct')
        return (0.0 if gp is None else float(gp)), (0.0 if att is None else float(att))
    except Exception:
        return None, None

s_gp, s_att = get_std(sys.argv[1])
f_gp, f_att = get_std(sys.argv[2])
if s_gp is None:
    print("INVALID")
elif s_gp <= 0.0:
    print(f"ZERO steady={s_gp:.2f}({s_att:.1f}%) full={f_gp if f_gp is not None else -1:.2f}({f_att if f_att is not None else -1:.1f}%)")
else:
    print(f"POS steady={s_gp:.2f}({s_att:.1f}%) full={f_gp if f_gp is not None else -1:.2f}({f_att if f_att is not None else -1:.1f}%)")
PY
)
  echo "[$(date -Is)] === [T2 $MODEL] P${PAR} VERDICT: $verdict ==="

  case "$verdict" in
    ZERO*)
      zero_streak=$((zero_streak + 1))
      echo "[$(date -Is)] [T2 $MODEL] standard_25ms_15s steady goodput == 0 (consecutive=$zero_streak/2)"
      if [ "$zero_streak" -ge 2 ]; then
        echo "[$(date -Is)] === [T2 $MODEL] EARLY STOP TRIGGERED after 2 consecutive zero standard goodput levels (last P=${PAR}) ==="
        break
      fi
      ;;
    POS*)
      zero_streak=0
      ;;
    *)
      echo "[$(date -Is)] WARN: [T2 $MODEL] Could not parse summary for P${PAR}, keeping zero_streak=$zero_streak"
      ;;
  esac
done

echo "[$(date -Is)] === [T2 $MODEL] SWEEP FINISHED ==="
