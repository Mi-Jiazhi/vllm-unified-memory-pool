#!/usr/bin/env bash
# TraceLab PP2xTP4 baseline: 15-point THREE-cluster schedule.
#
# Three 16-GPU clusters each own one model's concurrency ladder, so all 15
# points finish in the time one ladder takes (~4-5 h) instead of 8-9 h.
#
#   Cluster 2 (port 8192) : Mistral-Large-4  P4 -> P8 -> P16 -> P24 -> P32
#   Cluster 1 (port 8191) : DSV3.2           P32 -> P48 -> P64 -> P80 -> P96
#   Cluster 3 (port 8193) : GLM-5.1          P16 -> P32 -> P40 -> P48 -> P64
#
# Re-running is safe: each point checks for summary_steady900.json and skips.
#
# Usage: $0 [mistral4|dsv32|glm51|all]
set -uo pipefail

LOG_DIR=/tmp
POINT=/dockerdata/ukv3m/agentx_repro/scripts3m_mistral4/run_tracelab_native_pp2tp4_point.sh

C2_HOSTS=(28.12.24.7 28.12.27.109 28.12.131.138 28.12.129.234)
C1_HOSTS=(28.12.24.218 28.12.128.37 28.12.27.154 28.12.27.87)
C3_HOSTS=(28.12.130.156 28.12.26.167 28.12.25.181 28.12.129.138)

run_mistral() {
  for p in 4 8 16 24 32; do
    echo "[$(date -Is)] === C2 mistral4 P$p ==="
    bash "$POINT" mistral4 "$p" 8192 "${C2_HOSTS[@]}" 1800 2>&1 | tee -a "$LOG_DIR/npp_c2_mistral4.log"
  done
  echo "[$(date -Is)] === C2 mistral4 DONE ==="
}

run_dsv32() {
  for p in 32 48 64 80 96; do
    echo "[$(date -Is)] === C1 dsv32 P$p ==="
    bash "$POINT" dsv32 "$p" 8191 "${C1_HOSTS[@]}" 1800 2>&1 | tee -a "$LOG_DIR/npp_c1_dsv32.log"
  done
  echo "[$(date -Is)] === C1 dsv32 DONE ==="
}

run_glm51() {
  for p in 16 32 40 48 64; do
    echo "[$(date -Is)] === C3 glm51 P$p ==="
    bash "$POINT" glm51 "$p" 8193 "${C3_HOSTS[@]}" 1800 2>&1 | tee -a "$LOG_DIR/npp_c3_glm51.log"
  done
  echo "[$(date -Is)] === C3 glm51 DONE ==="
}

WHICH="${1:-all}"
case "$WHICH" in
  mistral4) run_mistral ;;
  dsv32)    run_dsv32 ;;
  glm51)    run_glm51 ;;
  all)
    run_dsv32 & a=$!
    run_glm51 & b=$!
    wait $a $b
    ;;
  *) echo "Usage: $0 [mistral4|dsv32|glm51|all]" >&2; exit 2 ;;
esac

echo "[$(date -Is)] === SCHEDULE ($WHICH) COMPLETE ==="
