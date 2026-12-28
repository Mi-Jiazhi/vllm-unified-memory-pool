import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path('/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mtp1_20261129_isl135k/dsv32')
OUT_DIR = Path('/dockerdata/vllm-unified-memory-pool/pd_dsv4_run')

# 1. Load official combined_5sla_metrics JSON (steady900)
comb = json.load(open(ROOT / 'combined_5sla_metrics_p32_p48_p64_p80_p96_opt_v1.json'))
rows_s900 = comb['steady900']

# Map systems cleanly (use Opt v1 for UKV)
PARS = [32, 48, 64, 80, 96]
by_sys = {'Base DP8': {}, 'HiSparse DP8': {}, 'UKV': {}}
for r in rows_s900:
    p = int(r['par'].replace('P', ''))
    sys_raw = r['sys']
    if sys_raw == 'Base DP8':
        by_sys['Base DP8'][p] = r
    elif sys_raw == 'HiSparse DP8':
        by_sys['HiSparse DP8'][p] = r
    elif 'Opt v1' in sys_raw or 'opt_v1' in str(r.get('tag', '')).lower():
        by_sys['UKV'][p] = r

# Verify all 5 points present for all 3 systems
for s, d in by_sys.items():
    assert sorted(d.keys()) == PARS, f'Missing points for {s}: {sorted(d.keys())}'
print('Loaded all 15 steady900 summary rows cleanly.')

# 2. Compute exact continuous ITL-SLO frontier from per-request profile_export.jsonl
RUN_DIRS = {
    'Base DP8': {p: ROOT / f'base_dp8/p{p}/base_dp8_p{p}' for p in PARS},
    'HiSparse DP8': {p: ROOT / f'hisparse_dp8/p{p}/hisparse_dp8_p{p}' for p in PARS},
    'UKV': {p: ROOT / f'ukv_tp4/p{p}_r12_popt_c2k_minl512_sticky_opt_v1' for p in PARS},
}

def load_steady_reqs(cdir: Path):
    s900 = json.load(open(cdir / 'summary_steady900.json'))
    c = s900[0] if isinstance(s900, list) else s900
    pw = c['profiling_window']
    w_start = pw['start'] + 900.0 if pw.get('skip_s', 0) == 0 else pw['start']
    w_end = pw['sent_end']
    pe = next(cdir.glob('**/profile_export.jsonl'))
    reqs = []
    for line in pe.open():
        if not line.strip():
            continue
        rec = json.loads(line)
        meta = rec.get('metadata', {})
        if meta.get('benchmark_phase') != 'profiling':
            continue
        if meta.get('was_cancelled') or meta.get('context_overflow_skip'):
            continue
        req_start = meta['request_start_ns'] / 1e9
        req_end = meta['request_end_ns'] / 1e9
        m = rec.get('metrics', {})
        def mv(k):
            v = m.get(k)
            return v['value'] if isinstance(v, dict) else v
        ttft_ms = mv('time_to_first_token')
        itl_ms = mv('inter_token_latency')
        osl = mv('output_sequence_length') or mv('output_token_count') or 0
        if ttft_ms is None or osl <= 0:
            continue
        if itl_ms is None:
            # compute mean ITL from decode duration
            dec_ms = max(0.0, (req_end - req_start) * 1000.0 - ttft_ms)
            itl_ms = dec_ms / max(1, osl - 1) if osl > 1 else 0.0
        dec_start = req_start + ttft_ms / 1000.0
        if req_end <= dec_start:
            continue
        overlap = max(0.0, min(req_end, w_end) - max(dec_start, w_start))
        in_send = (w_start <= req_start < w_end)
        tok_in_win = osl * overlap / (req_end - dec_start)
        reqs.append((ttft_ms / 1000.0, itl_ms, tok_in_win, in_send))
    return reqs, (w_end - w_start)

per_req = {s: {} for s in RUN_DIRS}
for s, pm in RUN_DIRS.items():
    for p, cdir in pm.items():
        per_req[s][p] = load_steady_reqs(cdir)

# Cross-check our per-request calculation against official combined_5sla_metrics at 25ms & 15s!
print('\n--- Cross-check @ 25ms & 15s (ours vs official JSON) ---')
for s in ('Base DP8', 'HiSparse DP8', 'UKV'):
    for p in (64, 80, 96):
        reqs, dur = per_req[s][p]
        gp = sum(tok for ttft, itl, tok, _ in reqs if ttft <= 15.0 and itl <= 25.0) / dur
        in_s = [r for r in reqs if r[3]]
        att = 100.0 * sum(1 for ttft, itl, _, _ in in_s if ttft <= 15.0 and itl <= 25.0) / max(1, len(in_s))
        ref = by_sys[s][p]['sla']['25ms_15s']
        print(f'  {s:12s} P{p}: calc gp={gp:6.1f} (att={att:5.1f}%) | ref gp={ref["gp"]:6.1f} (att={ref["att"]:5.1f}%)')

# Compute continuous ITL-SLO sweep (16.0 -> 32.0 ms, step 0.5 ms) for TTFT <= 15s and TTFT <= 30s
itl_grid = np.linspace(16.0, 32.0, 65)
frontier_15s = {s: [] for s in RUN_DIRS}
frontier_30s_90att = {s: [] for s in RUN_DIRS}
frontier_15s_85att = {s: [] for s in RUN_DIRS}

for s in RUN_DIRS:
    for t_itl in itl_grid:
        best_15 = 0.0
        best_30_90 = 0.0
        for p in PARS:
            reqs, dur = per_req[s][p]
            in_s = [r for r in reqs if r[3]]
            n_in = max(1, len(in_s))
            gp15 = sum(tok for ttft, itl, tok, _ in reqs if ttft <= 15.0 and itl <= t_itl) / dur
            if gp15 > best_15:
                best_15 = gp15
            # Check >=90% attainment at TTFT <= 30s
            att30 = sum(1 for ttft, itl, _, _ in in_s if ttft <= 30.0 and itl <= t_itl) / n_in
            if att30 >= 0.90:
                gp30 = sum(tok for ttft, itl, tok, _ in reqs if ttft <= 30.0 and itl <= t_itl) / dur
                if gp30 > best_30_90:
                    best_30_90 = gp30
        frontier_15s[s].append(best_15)
        frontier_30s_90att[s].append(best_30_90)

print('\n--- >=90% SLO Attainment Peak Goodput (TTFT <= 30s) ---')
for t_check in (20.0, 25.0, 28.6):
    idx = int(np.argmin(np.abs(itl_grid - t_check)))
    print(f'  ITL <= {t_check:4.1f}ms: UKV={frontier_30s_90att["UKV"][idx]:.1f}, Base={frontier_30s_90att["Base DP8"][idx]:.1f}, HS={frontier_30s_90att["HiSparse DP8"][idx]:.1f}')

# ==============================================================================
# Publication-Quality 2x2 Figure (OSDI / SOSP / MLSys Style)
# ==============================================================================
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10.5,
    'axes.titlesize': 11.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 10.5,
    'xtick.labelsize': 9.8,
    'ytick.labelsize': 9.8,
    'legend.fontsize': 10.2,
    'axes.linewidth': 0.9,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

C_UKV = '#007F5F'      # Deep emerald teal (Ours)
C_BASE = '#475569'     # Slate blue-gray (Base DP8)
C_HS = '#D97706'       # Warm amber-orange (HiSparse DP8)
C_FILL = '#D1FAE5'     # Soft mint dominance shading

STYLES = {
    'UKV':          dict(color=C_UKV,  marker='o', ls='-',  lw=2.6, ms=7.2, zorder=5, label='UKV (Ours, TP4 + NVLS)'),
    'Base DP8':     dict(color=C_BASE, marker='s', ls='-',  lw=2.0, ms=6.2, zorder=3, label='vLLM Base (DP8 + EP8)'),
    'HiSparse DP8': dict(color=C_HS,   marker='^', ls='--', lw=2.0, ms=6.6, zorder=4, label='HiSparse (DP8 + EP8)'),
}

fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8), dpi=300)
fig.patch.set_facecolor('white')

def style_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, axis='y', linestyle='--', linewidth=0.6, alpha=0.35, color='#94A3B8')
    ax.set_axisbelow(True)

# ------------------------------------------------------------------
# Panel (a): Peak Steady Goodput Across 4 Standard SLA Tiers (Bars)
# ------------------------------------------------------------------
ax = axes[0, 0]
style_ax(ax)
tiers = [
    ('Strict\n(20ms, 10s)', '20ms_10s'),
    ('Interactive\n(25ms, 15s)', '25ms_15s'),
    ('Balanced-15s\n(28.6ms, 15s)', '28.6ms_15s'),
    ('Relaxed-30s\n(28.6ms, 30s)', '28.6ms_30s'),
]
x = np.arange(len(tiers))
w = 0.25

vals_base = [max(by_sys['Base DP8'][p]['sla'][k]['gp'] for p in PARS) for _, k in tiers]
vals_hs   = [max(by_sys['HiSparse DP8'][p]['sla'][k]['gp'] for p in PARS) for _, k in tiers]
vals_ukv  = [max(by_sys['UKV'][p]['sla'][k]['gp'] for p in PARS) for _, k in tiers]

b1 = ax.bar(x - w, vals_base, width=w, color=C_BASE, edgecolor='white', linewidth=0.8, label='vLLM Base (DP8 + EP8)', alpha=0.90)
b2 = ax.bar(x,     vals_hs,   width=w, color=C_HS,   edgecolor='white', linewidth=0.8, hatch='///', label='HiSparse (DP8 + EP8)', alpha=0.90)
b3 = ax.bar(x + w, vals_ukv,  width=w, color=C_UKV,  edgecolor='white', linewidth=0.8, label='UKV (Ours, TP4 + NVLS)', alpha=0.96)

for i in range(len(tiers)):
    best_bl = max(vals_base[i], vals_hs[i])
    gain = 100.0 * (vals_ukv[i] - best_bl) / best_bl
    ax.text(x[i] + w, vals_ukv[i] + 18, f'{vals_ukv[i]:.0f}\n(+{gain:.0f}%)',
            ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#065F46')
    ax.text(x[i] - w, vals_base[i] + 12, f'{vals_base[i]:.0f}', ha='center', va='bottom', fontsize=8.0, color='#334155')
    ax.text(x[i],     vals_hs[i] + 12,   f'{vals_hs[i]:.0f}',   ha='center', va='bottom', fontsize=8.0, color='#B45309')

ax.set_xticks(x)
ax.set_xticklabels([t[0] for t in tiers])
ax.set_ylabel('Peak Steady Goodput (tok/s)')
ax.set_ylim(0, 1340)
ax.set_title('(a) Peak Goodput Across SLA Tiers (Best of P32–P96)', pad=10)

# ------------------------------------------------------------------
# Panel (b): Continuous ITL-SLO Goodput Frontier (TTFT <= 15s)
# ------------------------------------------------------------------
ax = axes[0, 1]
style_ax(ax)
ax.grid(True, axis='x', linestyle=':', linewidth=0.5, alpha=0.30, color='#94A3B8')

ukv_arr = np.array(frontier_15s['UKV'])
base_arr = np.array(frontier_15s['Base DP8'])
hs_arr = np.array(frontier_15s['HiSparse DP8'])
best_bl_arr = np.maximum(base_arr, hs_arr)

ax.fill_between(itl_grid, best_bl_arr, ukv_arr, where=(ukv_arr >= best_bl_arr),
                color=C_FILL, alpha=0.65, zorder=1)
ax.plot(itl_grid, base_arr, color=C_BASE, ls='-', lw=2.1, zorder=3)
ax.plot(itl_grid, hs_arr,   color=C_HS,   ls='--', lw=2.1, zorder=4)
ax.plot(itl_grid, ukv_arr,  color=C_UKV,  ls='-', lw=2.8, zorder=5)

# Reference vertical lines at standard ITL SLO anchors
for xv, lbl, y_off in [(20.0, '20 ms\n(50 tok/s)', 92), (25.0, '25 ms\n(40 tok/s)', 92), (28.6, '28.6 ms\n(35 tok/s)', 92)]:
    ax.axvline(xv, color='#64748B', ls=':', lw=1.0, alpha=0.7, zorder=2)
    ax.text(xv + 0.18, y_off, lbl, fontsize=8.0, color='#475569', va='bottom')

# Highlight key points on UKV frontier
for xv, dx, dy in [(20.0, -1.2, 125), (25.0, -0.4, 85), (28.6, -0.4, 85)]:
    idx = int(np.argmin(np.abs(itl_grid - xv)))
    yv = ukv_arr[idx]
    bv = best_bl_arr[idx]
    pct = 100.0 * (yv - bv) / max(1e-6, bv)
    ax.scatter([xv], [yv], color=C_UKV, s=42, zorder=6)
    ax.annotate(f'{yv:.0f} (+{pct:.0f}%)', xy=(xv, yv), xytext=(xv + dx, yv + dy),
                fontsize=8.6, fontweight='bold', color='#065F46', ha='center',
                arrowprops=dict(arrowstyle='->', color='#065F46', lw=0.8, shrinkA=0, shrinkB=3))

ax.text(24.0, 760, 'UKV Dominance Zone', fontsize=9.2, fontweight='bold', color='#047857', ha='center', alpha=0.85)
ax.set_xlabel('ITL / TPOT SLO Threshold (ms)')
ax.set_ylabel('Peak Steady Goodput (tok/s)')
ax.set_xlim(16.0, 32.0)
ax.set_ylim(0, 1220)
ax.set_title('(b) Continuous ITL-SLO Frontier (TTFT ≤ 15 s)', pad=10)

# ------------------------------------------------------------------
# Panel (c): Concurrency Scaling (Interactive 25ms ∧ 15s Goodput)
# ------------------------------------------------------------------
ax = axes[1, 0]
style_ax(ax)
xs_p = np.arange(len(PARS))
for s in ('Base DP8', 'HiSparse DP8', 'UKV'):
    ys = [by_sys[s][p]['sla']['25ms_15s']['gp'] for p in PARS]
    atts = [by_sys[s][p]['sla']['25ms_15s']['att'] for p in PARS]
    ax.plot(xs_p, ys, **STYLES[s])
    # Mark >=90% attainment points with a subtle white center ring or star? Better: annotate UKV cleanly
    if s == 'UKV':
        for i, (yv, att) in enumerate(zip(ys, atts)):
            off_y = 28 if i != 4 else 25
            tag = f'{yv:.0f}' if i < 3 else (f'{yv:.0f}\n(+61.6%)' if i == 3 else f'{yv:.0f}\n(+42.3%)')
            ax.text(xs_p[i], yv + off_y, tag, ha='center', va='bottom',
                    fontsize=8.6, fontweight='bold', color='#065F46')

# Also annotate Base peak & HS drop gently
ax.text(3, by_sys['Base DP8'][80]['sla']['25ms_15s']['gp'] + 24, '615', ha='center', fontsize=8.2, color='#334155')
ax.text(4, by_sys['Base DP8'][96]['sla']['25ms_15s']['gp'] + 22, '568', ha='center', fontsize=8.2, color='#334155')
ax.text(4, by_sys['HiSparse DP8'][96]['sla']['25ms_15s']['gp'] - 52, '388', ha='center', fontsize=8.2, color='#B45309')

ax.set_xticks(xs_p)
ax.set_xticklabels([f'P{p}' for p in PARS])
ax.set_xlabel('Concurrency (Parallel Long-Context Sessions)')
ax.set_ylabel('Steady Goodput (tok/s)')
ax.set_ylim(0, 1200)
ax.set_title('(c) Goodput Scaling Under Standard Interactive SLA (25 ms, 15 s)', pad=10)

# ------------------------------------------------------------------
# Panel (d): Throughput vs. Tail TTFT p90 Pareto (Mechanism View)
# ------------------------------------------------------------------
ax = axes[1, 1]
style_ax(ax)
ax.grid(True, axis='x', linestyle=':', linewidth=0.5, alpha=0.30, color='#94A3B8')

for s in ('Base DP8', 'HiSparse DP8', 'UKV'):
    xs_t = [by_sys[s][p]['srv_gen'] for p in PARS]
    ys_l = [by_sys[s][p]['ttft_p90'] for p in PARS]
    ax.plot(xs_t, ys_l, **STYLES[s])

# Horizontal SLA threshold lines
ax.axhline(15.0, color='#64748B', ls=':', lw=1.0, alpha=0.8)
ax.text(590, 17.0, 'TTFT = 15 s', fontsize=8.2, color='#475569')
ax.axhline(30.0, color='#64748B', ls=':', lw=1.0, alpha=0.8)
ax.text(740, 32.0, 'TTFT = 30 s', fontsize=8.2, color='#475569')

# Clean annotations for concurrency trajectory & tail reduction
for p, dx, dy in [(32, 0, -7.8), (64, 0, -7.8), (80, -30, -8.5), (96, -15, 6.0)]:
    xt = by_sys['UKV'][p]['srv_gen']
    yl = by_sys['UKV'][p]['ttft_p90']
    lbl = f'P{p}: {yl:.1f}s' if p in (80, 96) else f'P{p}'
    ax.text(xt + dx, yl + dy, lbl, fontsize=8.3, fontweight='bold', color='#065F46', ha='center')

# Annotate DP8 tail blowup at P96
b96_x, b96_y = by_sys['Base DP8'][96]['srv_gen'], by_sys['Base DP8'][96]['ttft_p90']
ax.annotate('Base / HS P96:\n106–108 s (5.4× worse)', xy=(b96_x, b96_y), xytext=(835, 108),
            fontsize=8.5, fontweight='bold', color='#334155', ha='center',
            arrowprops=dict(arrowstyle='->', color='#475569', lw=0.9))

# Arrow showing "Better" direction (lower-right, placed in clean open area)
ax.annotate('Better\n(Higher Tput,\nLower Tail TTFT)', xy=(1310, 36), xytext=(1135, 62),
            fontsize=8.4, fontweight='bold', color='#047857', ha='center',
            bbox=dict(boxstyle='round,pad=0.3', fc='#ECFDF5', ec='#059669', lw=0.8),
            arrowprops=dict(arrowstyle='->', color='#059669', lw=1.3))

ax.set_xlabel('Server Generation Throughput (tok/s)')
ax.set_ylabel('TTFT p90 Latency (s, lower is better)')
ax.set_xlim(420, 1360)
ax.set_ylim(0, 122)
ax.set_title('(d) Throughput vs. Tail TTFT Pareto (P32 → P96)', pad=10)

# Shared top legend
handles = [
    plt.Line2D([0], [0], color=C_BASE, marker='s', ls='-', lw=2.0, ms=6.5, label='vLLM Base (DP8 + EP8)'),
    plt.Line2D([0], [0], color=C_HS,   marker='^', ls='--', lw=2.0, ms=6.8, label='HiSparse (DP8 + EP8)'),
    plt.Line2D([0], [0], color=C_UKV,  marker='o', ls='-', lw=2.6, ms=7.2, label='UKV (Ours, TP4 + NVLS)'),
    Patch(facecolor=C_FILL, edgecolor='#059669', alpha=0.65, linewidth=0.6, label='UKV Dominance Region'),
]
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.965),
           ncol=4, frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1', columnspacing=1.6)

fig.suptitle('DeepSeek-V3.2 (61L, 160K Context, ISL ≈ 135K, MTP=1) on 32×H20-3e (2P2D) — Steady-State [900, 1800)s',
             fontsize=13.0, fontweight='bold', y=0.995, color='#0F172A')

plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.915], h_pad=2.2, w_pad=2.0)

png_path = OUT_DIR / 'fig_paper_dsv32_isl135k_eval_v1.png'
pdf_path = OUT_DIR / 'fig_paper_dsv32_isl135k_eval_v1.pdf'
fig.savefig(png_path, dpi=300, bbox_inches='tight')
fig.savefig(pdf_path, bbox_inches='tight')
print(f'\nSaved publication figures:\n  {png_path}\n  {pdf_path}')
