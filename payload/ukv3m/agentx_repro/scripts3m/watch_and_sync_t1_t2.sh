#!/usr/bin/env bash
# Autonomous disconnect-proof sync & summary watcher (runs in detached tmux on 28.12.128.166).
# Periodically syncs completed Task 1 & Task 2 results from C1/C2/C3 to local disk and writes
# /tmp/exp_logs/LIVE_STATUS.md. Exits cleanly once all 4 clusters finish both Task 1 & Task 2.
set -uo pipefail

SSH_OPTS=(-p 36022 -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR)
PY=/dockerdata/ukv3m/agentx_repro/aiperf-venv/bin/python
DSV=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32
GLM=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51
M4=/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4

sync_dir() {
  local host=$1 dir=$2
  ssh "${SSH_OPTS[@]}" root@"$host" "[ -d '$dir' ]" 2>/dev/null || return 0
  mkdir -p "$dir"
  ssh "${SSH_OPTS[@]}" root@"$host" \
    "tar -C '$dir' --exclude='parts' --exclude='pair_*' --exclude='store' --exclude='*.log' -cf - ." 2>/dev/null \
    | tar -C "$dir" -xf - 2>/dev/null || true
}

sync_all() {
  # C1: Task 1 Base DP8 + Task 2 dsv32 + Task 2 mistral4 clean rerun P16 (only sync completed)
  for p in 40 56 72 88; do sync_dir 28.12.24.7 "$DSV/base_dp8/p$p"; done
  for p in 8 16 24; do sync_dir 28.12.24.7 "$GLM/base_dp8/p$p"; done
  sync_dir 28.12.24.7 "$DSV/nonukv_pp2dp4_pp2tp4"
  if ssh "${SSH_OPTS[@]}" root@28.12.24.7 "[ -f '$M4/nonukv_pp2dp4_pp2tp4/p16_nonukv_pp2dp4_pp2tp4/summary_full.json' ]" 2>/dev/null; then
    sync_dir 28.12.24.7 "$M4/nonukv_pp2dp4_pp2tp4/p16_nonukv_pp2dp4_pp2tp4"
  fi

  # C2: Task 1 HiSparse DP8 (dsv32 P40/56/72/88, glm51 P8/16/24) + Task 2 dsv32 high half
  for p in 40 56 72 88; do sync_dir 28.12.130.156 "$DSV/hisparse_dp8/p$p"; done
  for p in 8 16 24; do sync_dir 28.12.130.156 "$GLM/hisparse_dp8/p$p"; done
  sync_dir 28.12.130.156 "$DSV/nonukv_pp2dp4_pp2tp4"

  # C3: Task 1 UKV Opt v1 + Task 2 glm51 + Task 2 mistral4 clean rerun P8/12 (only sync completed points)
  for p in 40 56 72 88; do sync_dir 28.12.131.79 "$DSV/ukv_tp4/p${p}_r12_popt_c2k_minl512_sticky_opt_v1"; done
  for p in 8 16 24; do sync_dir 28.12.131.79 "$GLM/ukv_tp4/p${p}_r12_popt_c2k_minl512_sticky_opt_v1"; done
  sync_dir 28.12.131.79 "$GLM/nonukv_pp2dp4_pp2tp4"
  for p in 8 12; do
    if ssh "${SSH_OPTS[@]}" root@28.12.131.79 "[ -f '$M4/nonukv_pp2dp4_pp2tp4/p${p}_nonukv_pp2dp4_pp2tp4/summary_full.json' ]" 2>/dev/null; then
      sync_dir 28.12.131.79 "$M4/nonukv_pp2dp4_pp2tp4/p${p}_nonukv_pp2dp4_pp2tp4"
    fi
  done
  # C4 runs on this host, so its Task 2 results (mistral4 P4/20/24/28/32) are already local.
}

write_status() {
  local out_file=$1
  "$PY" - "$out_file" <<'PY'
import json, pathlib, time, sys

out_path = pathlib.Path(sys.argv[1])
DSV = pathlib.Path('/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32')
GLM = pathlib.Path('/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261128_isl149k/glm51')
M4  = pathlib.Path('/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4')

def fmt_row(label, case_dir):
    sf = case_dir / 'summary_steady900.json'
    ff = case_dir / 'summary_full.json'
    if not sf.exists():
        return f"| {label} | pending | - | - | - | - | - |"
    try:
        d = json.load(open(sf))[0]
        f = json.load(open(ff))[0] if ff.exists() else {}
        sla = d.get('joint_sla') or {}
        fsla = f.get('joint_sla') or {}
        s20 = (sla.get('strict_20ms_10s') or {}).get('joint_goodput_tok_s')
        s25 = (sla.get('standard_25ms_15s') or {}).get('joint_goodput_tok_s')
        s25a = (sla.get('standard_25ms_15s') or {}).get('joint_attainment_pct')
        f25 = (fsla.get('standard_25ms_15s') or {}).get('joint_goodput_tok_s')
        ttft50 = (d.get('ttft_ms') or {}).get('p50', 0) / 1000.0
        ttft90 = (d.get('ttft_ms') or {}).get('p90', 0) / 1000.0
        itl = (d.get('itl_ms') or {}).get('mean', 0)
        return (f"| {label} | {d.get('profile_requests')} ({d.get('error_records')} err) | "
                f"{ttft50:.2f}s / {ttft90:.2f}s | {itl:.2f}ms | {s20} | "
                f"**{s25}** ({s25a}%) | {f25} |")
    except Exception as e:
        return f"| {label} | parse_err: {e} | - | - | - | - | - |"

lines = [f"# Live Experiment Status ({time.strftime('%Y-%m-%d %H:%M:%S')})\n"]

lines.append("## Task 1: DS-V3.2 New Concurrencies (P40/56/72/88)\n")
lines.append("| Case | Reqs (Err) | TTFT p50/p90 | ITL mean | 20ms^10s (steady) | 25ms^15s (steady) | 25ms^15s (full) |")
lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
for p in (40, 56, 72, 88):
    lines.append(fmt_row(f"dsv32 base_dp8 P{p}", DSV / f"base_dp8/p{p}/base_dp8_p{p}"))
    lines.append(fmt_row(f"dsv32 hisparse_dp8 P{p}", DSV / f"hisparse_dp8/p{p}/hisparse_dp8_p{p}"))
    lines.append(fmt_row(f"dsv32 ukv_opt_v1 P{p}", DSV / f"ukv_tp4/p{p}_r12_popt_c2k_minl512_sticky_opt_v1"))

lines.append("\n## Task 1: GLM-5.1 New Concurrencies (P8/16/24)\n")
lines.append("| Case | Reqs (Err) | TTFT p50/p90 | ITL mean | 20ms^10s (steady) | 25ms^15s (steady) | 25ms^15s (full) |")
lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
for p in (8, 16, 24):
    lines.append(fmt_row(f"glm51 base_dp8 P{p}", GLM / f"base_dp8/p{p}/base_dp8_p{p}"))
    lines.append(fmt_row(f"glm51 hisparse_dp8 P{p}", GLM / f"hisparse_dp8/p{p}/hisparse_dp8_p{p}"))
    lines.append(fmt_row(f"glm51 ukv_opt_v1 P{p}", GLM / f"ukv_tp4/p{p}_r12_popt_c2k_minl512_sticky_opt_v1"))

lines.append("\n## Task 2: Non-UKV (P=PP2xDP4, D=PP2xTP4) Ablation\n")
lines.append("| Case | Reqs (Err) | TTFT p50/p90 | ITL mean | 20ms^10s (steady) | 25ms^15s (steady) | 25ms^15s (full) |")
lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
for p in (32, 40, 48, 56, 64, 72, 80, 88, 96):
    lines.append(fmt_row(f"dsv32 nonukv P{p}", DSV / f"nonukv_pp2dp4_pp2tp4/p{p}_nonukv_pp2dp4_pp2tp4"))
for p in (8, 16, 24, 32, 40, 48, 56, 64):
    lines.append(fmt_row(f"glm51 nonukv P{p}", GLM / f"nonukv_pp2dp4_pp2tp4/p{p}_nonukv_pp2dp4_pp2tp4"))
for p in (4, 8, 12, 16, 20, 24, 28, 32):
    lines.append(fmt_row(f"mistral4 nonukv P{p}", M4 / f"nonukv_pp2dp4_pp2tp4/p{p}_nonukv_pp2dp4_pp2tp4"))

out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
}

any_running() {
  local alive=0
  ssh "${SSH_OPTS[@]}" root@28.12.24.7 "tmux has-session -t t1_c1_base 2>/dev/null || tmux has-session -t t2_c1_dsv32_chain 2>/dev/null || tmux has-session -t t2_c1_m4_clean_p16 2>/dev/null" 2>/dev/null && alive=1
  ssh "${SSH_OPTS[@]}" root@28.12.130.156 "tmux has-session -t t1_c2_hisp 2>/dev/null || tmux has-session -t t2_c2_dsv32_chain 2>/dev/null" 2>/dev/null && alive=1
  ssh "${SSH_OPTS[@]}" root@28.12.131.79 "tmux has-session -t t1_c3_ukv 2>/dev/null || tmux has-session -t t2_c3_glm51_chain 2>/dev/null || tmux has-session -t t2_c3_glm51_hi 2>/dev/null || tmux has-session -t t2_c3_m4_clean_8_12_16 2>/dev/null" 2>/dev/null && alive=1
  (tmux has-session -t t2_c4_mistral4 2>/dev/null) && alive=1
  return $((1 - alive))
}

while true; do
  echo "[$(date -Is)] Syncing completed results from C1/C2/C3..."
  sync_all
  write_status /tmp/exp_logs/LIVE_STATUS.md
  if ! any_running; then
    echo "[$(date -Is)] All 4 cluster tmux queues finished! Doing final sync..."
    sleep 15
    sync_all
    write_status /tmp/exp_logs/ALL_EXPERIMENTS_DONE.md
    cp /tmp/exp_logs/ALL_EXPERIMENTS_DONE.md /tmp/exp_logs/LIVE_STATUS.md
    echo "[$(date -Is)] === ALL EXPERIMENTS DONE & SYNCED ==="
    break
  fi
  sleep 600
done
