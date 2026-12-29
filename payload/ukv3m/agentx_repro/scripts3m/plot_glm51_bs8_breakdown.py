#!/usr/bin/env python3
"""Plot publication-quality GLM-5.1-FP8 bs=8 decode breakdown figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RUN_ROOT = Path('/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_bs8_breakdown_20261203')
OUT_DIR = Path('/dockerdata/vllm-unified-memory-pool/pd_dsv4_run')
data = json.loads((RUN_ROOT / 'bs8_breakdown_analysis.json').read_text())

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 11.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
})

tp8 = data['baseline_tp8']
dp8 = data['baseline_dp8_ep8']
hs8 = data['hisparse_dp8_ep8']


def draw_waterfall(ax, steps: list[tuple[str, float, str]], title: str, ylim: tuple[float, float]):
    """Draw a clean waterfall chart. Each step is (label, value, kind) with kind in {'base','pos','neg','total'}."""
    n = len(steps)
    xs = np.arange(n)
    running = 0.0
    bottoms = []
    heights = []
    colors = []
    annots = []

    for label, val, kind in steps:
        if kind == 'base':
            bottoms.append(0.0)
            heights.append(val)
            colors.append('#4C78A8')
            annots.append(f'{val:.2f}')
            running = val
        elif kind == 'total':
            bottoms.append(0.0)
            heights.append(val)
            colors.append('#2F4B7C')
            annots.append(f'{val:.2f}')
        elif kind == 'pos':
            bottoms.append(running)
            heights.append(val)
            colors.append('#D95F02')
            annots.append(f'+{val:.2f}')
            running += val
        elif kind == 'neg':
            running += val
            bottoms.append(running)
            heights.append(-val)
            colors.append('#1B9E77')
            annots.append(f'{val:.2f}')

    bars = ax.bar(xs, heights, bottom=bottoms, width=0.62, color=colors, edgecolor='white', linewidth=0.8, zorder=3)

    # Connector lines
    cur = steps[0][1]
    for i in range(n - 1):
        if i > 0:
            if steps[i][2] in ('pos', 'neg'):
                cur += steps[i][1]
        y_conn = steps[0][1] if i == 0 else cur
        ax.plot([xs[i] + 0.31, xs[i + 1] - 0.31], [y_conn, y_conn], color='#666666', lw=0.8, ls=':', zorder=2)

    for i, (b, h, txt, (_, val, kind)) in enumerate(zip(bottoms, heights, annots, steps)):
        y_top = b + h
        dy = (ylim[1] - ylim[0]) * 0.015
        txt_color = '#B33B00' if kind == 'pos' else ('#0E6B4E' if kind == 'neg' else '#1E293B')
        ax.text(xs[i], y_top + dy, txt, ha='center', va='bottom', fontsize=8.5, fontweight='bold', color=txt_color)

    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in steps], rotation=28, ha='right', fontsize=8.3)
    ax.set_ylim(*ylim)
    ax.set_ylabel('Decode Step Latency (ms/token)')
    ax.set_title(title, pad=10)
    ax.set_axisbelow(True)


# ============================================================================
# FIGURE 1: 3-Panel Executive Breakdown (Stacked + Two Waterfalls)
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.2), gridspec_kw={'width_ratios': [1.15, 1.35, 1.25]})
fig.suptitle(
    'GLM-5.1-FP8 (78L, No-MTP, 72K Cold Prompt) Decode Latency Breakdown at bs = 8 (8×H20-3e, torch.profiler)',
    fontsize=13, fontweight='bold', y=0.985,
)

# --- Panel A: Stacked Bar ---
ax = axes[0]
arm_labels = ['vLLM TP8\n(TP-Split Idx)', 'vLLM DP8+EP8\n(Pure HBM)', 'HiSparse DP8+EP8\n(Host Offload)']
arms_data = [tp8, dp8, hs8]

stack_specs = [
    ('Attn_Linear_GEMM',    'Attn & Non-MoE Linear GEMM', '#3B6EA5'),
    ('MoE_Routed_Compute',  'MoE Routed Compute',         '#5DA5DA'),
    ('Comm_TP_or_EP',       'Comm (TP NVLS / EP NCCL)',   '#E15759'),
    ('DSA_Indexer_TopK',    'DSA Indexer + TopK',         '#F28E2B'),
    ('MLA_Sparse_Attn',     'MLA Sparse Attention',       '#59A14F'),
    ('HiSparse_Offload',    'HiSparse Offload (Res+H2D)', '#B07AA1'),
    ('Norm_Quant_Shared',   'Norm / Quant / Exp. Shared', '#EDC948'),
    ('CPU_Launch_Sync_Gap', 'GPU Idle / Stream-Sync Gap', '#9C9C9C'),
]

xs = np.arange(3)
bottom = np.zeros(3)
for key, label, color in stack_specs:
    vals = []
    for a in arms_data:
        ec = a['excl_coarse_ms']
        if key == 'Norm_Quant_Shared':
            vals.append(ec['Norm_Quant_Misc'] + ec['MoE_Shared_Expert'])
        else:
            vals.append(ec[key])
    vals = np.array(vals)
    ax.bar(xs, vals, bottom=bottom, width=0.54, label=label, color=color, edgecolor='white', linewidth=0.7, zorder=3)
    for i, v in enumerate(vals):
        if v >= 1.20:
            txt_c = 'white' if color in ('#3B6EA5', '#E15759', '#B07AA1', '#59A14F') else '#111111'
            ax.text(xs[i], bottom[i] + v / 2.0, f'{v:.2f}', ha='center', va='center', fontsize=8.3, fontweight='bold', color=txt_c)
    bottom += vals

for i, a in enumerate(arms_data):
    ax.text(
        xs[i], bottom[i] + 0.55,
        f"Prof: {a['wall_step_ms_mean']:.2f} ms\n(Clean: {a['clean_itl_ms']:.2f} ms)\nKV: {a['d_kv_usage']*100:.1f}%",
        ha='center', va='bottom', fontsize=8.2, fontweight='bold', color='#111827',
    )

ax.set_xticks(xs)
ax.set_xticklabels(arm_labels, fontsize=9)
ax.set_ylim(0, 48.0)
ax.set_ylabel('Per-Step Critical-Path Time (ms/token)')
ax.set_title('(a) Critical-Path Step Breakdown (bs = 8)', pad=10)
ax.legend(loc='upper center', fontsize=7.5, frameon=True, framealpha=0.95, ncol=2, columnspacing=0.8, handletextpad=0.4)
ax.set_axisbelow(True)

# --- Panel B: Waterfall DP8 vs TP8 ---
ef_tp = tp8['excl_fine_ms']
ef_dp = dp8['excl_fine_ms']
ec_tp = tp8['excl_coarse_ms']
ec_dp = dp8['excl_coarse_ms']

d_oproj = ef_dp['Attn_o_proj'] - ef_tp['Attn_o_proj']
d_other_lin = (ec_dp['Attn_Linear_GEMM'] - ec_tp['Attn_Linear_GEMM']) - d_oproj
d_comm = ec_dp['Comm_TP_or_EP'] - ec_tp['Comm_TP_or_EP']
d_gap = ec_dp['CPU_Launch_Sync_Gap'] - ec_tp['CPU_Launch_Sync_Gap']
d_norm_sh = (ec_dp['Norm_Quant_Misc'] + ec_dp['MoE_Shared_Expert']) - (ec_tp['Norm_Quant_Misc'] + ec_tp['MoE_Shared_Expert'])
d_mla = ec_dp['MLA_Sparse_Attn'] - ec_tp['MLA_Sparse_Attn']
d_moe = (ec_dp['MoE_Routed_Compute'] - ec_tp['MoE_Routed_Compute']) + (ec_dp['DSA_Indexer_TopK'] - ec_tp['DSA_Indexer_TopK'])

wf_dp_tp = [
    ('vLLM TP8\n(Base)', tp8['wall_step_ms_mean'], 'base'),
    ('Attn o_proj\n(Unsharded)', d_oproj, 'pos'),
    ('Other Linear\n(q_b/BMM/LM)', d_other_lin, 'pos'),
    ('Comm Shift\n(EP vs TP)', d_comm, 'pos'),
    ('GPU Idle /\nStream Sync', d_gap, 'pos'),
    ('RMSNorm &\nExp. Shared', d_norm_sh, 'pos'),
    ('MLA Attn\n(1× vs 8× KV)', d_mla, 'neg'),
    ('MoE Routed\n+ Indexer', d_moe, 'neg'),
    ('vLLM DP8\n+ EP8', dp8['wall_step_ms_mean'], 'total'),
]
draw_waterfall(axes[1], wf_dp_tp, f"(b) Why DP8+EP8 is +{dp8['wall_step_ms_mean']-tp8['wall_step_ms_mean']:.2f} ms Slower than TP8", ylim=(0, 38.5))

# --- Panel C: Waterfall HiSparse DP8 vs Baseline DP8 ---
ef_hs = hs8['excl_fine_ms']
ec_hs = hs8['excl_coarse_ms']

d_hs_res = ef_hs['HiSparse_Resolve_LRU'] - ef_dp['HiSparse_Resolve_LRU']
d_hs_gat = ef_hs['HiSparse_Gather_H2D'] - ef_dp['HiSparse_Gather_H2D']
d_ag_strag = ef_hs['Comm_EP_AllGather'] - ef_dp['Comm_EP_AllGather']
d_lin_cont = ec_hs['Attn_Linear_GEMM'] - ec_dp['Attn_Linear_GEMM']
d_hs_gap = ec_hs['CPU_Launch_Sync_Gap'] - ec_dp['CPU_Launch_Sync_Gap']
d_hs_misc = (hs8['wall_step_ms_mean'] - dp8['wall_step_ms_mean']) - (d_hs_res + d_hs_gat + d_ag_strag + d_lin_cont + d_hs_gap)

wf_hs_dp = [
    ('vLLM DP8\n+ EP8', dp8['wall_step_ms_mean'], 'base'),
    ('HiSparse\nResolve/LRU', d_hs_res, 'pos'),
    ('HiSparse\nGather H2D', d_hs_gat, 'pos'),
    ('EP AllGather\nStraggler', d_ag_strag, 'pos'),
    ('Linear GEMM\n(q_b Cont.)', d_lin_cont, 'pos'),
    ('Stream/Host\nSync Gap', d_hs_gap, 'pos'),
    ('KV Write &\nOther Net', d_hs_misc, 'pos' if d_hs_misc >= 0 else 'neg'),
    ('HiSparse\nDP8+EP8', hs8['wall_step_ms_mean'], 'total'),
]
draw_waterfall(axes[2], wf_hs_dp, f"(c) Why HiSparse DP8 is +{hs8['wall_step_ms_mean']-dp8['wall_step_ms_mean']:.2f} ms Slower than DP8", ylim=(26.0, 36.2))

fig.tight_layout(rect=[0, 0, 1, 0.94])
p1 = OUT_DIR / 'glm51_bs8_breakdown_20261203.png'
fig.savefig(p1, dpi=220)
plt.close(fig)
print(f'Saved {p1}')

# ============================================================================
# FIGURE 2: 2-Panel Deep Micro-Architecture & Straggler Diagnostics
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={'width_ratios': [1.35, 1.0]})
fig.suptitle(
    'GLM-5.1-FP8 (bs = 8) Fine-Grained Kernel Comparison & HiSparse Cross-Rank Straggler Proof',
    fontsize=12.5, fontweight='bold', y=0.98,
)

# --- Panel A: Fine-Grained Horizontal Grouped Bar ---
fine_rows = [
    ('Attn o_proj (FP8 GEMM)',         lambda a: a['excl_fine_ms']['Attn_o_proj']),
    ('Attn q_b_proj (FP8 GEMM)',       lambda a: a['excl_fine_ms']['Attn_q_b_proj']),
    ('Attn qkv_a + BMM + Dense + LM',  lambda a: a['excl_fine_ms']['Attn_qkv_a_proj'] + a['excl_fine_ms']['Attn_absorbed_BMM'] + a['excl_fine_ms']['Dense_MLP_L0_2'] + a['excl_fine_ms']['LM_Head_Sampling']),
    ('MoE Routed (Humming w13+w2)',    lambda a: a['excl_fine_ms']['MoE_humming_w13'] + a['excl_fine_ms']['MoE_humming_w2']),
    ('MoE Router/Align/Combine',       lambda a: a['excl_fine_ms']['MoE_route_prep_comb']),
    ('EP Comm (AG + RS) / TP Comm',    lambda a: a['excl_coarse_ms']['Comm_TP_or_EP']),
    ('DSA Indexer + TopK',             lambda a: a['excl_coarse_ms']['DSA_Indexer_TopK']),
    ('MLA Sparse Attn (SplitKV+Comb)', lambda a: a['excl_coarse_ms']['MLA_Sparse_Attn']),
    ('HiSparse Resolve + Gather H2D',  lambda a: a['excl_coarse_ms']['HiSparse_Offload']),
    ('Shared Expert (Raw / Overlapped)', lambda a: a['raw_fine_ms']['Shared_Expert_MLP']),
    ('GPU Idle / Stream-Sync Bubbles', lambda a: a['excl_coarse_ms']['CPU_Launch_Sync_Gap']),
]
fine_rows = fine_rows[::-1]  # top-to-bottom

y = np.arange(len(fine_rows))
h = 0.26
c_tp, c_dp, c_hs = '#2B5C8F', '#E67E22', '#8E44AD'

vals_tp = [fn(tp8) for _, fn in fine_rows]
vals_dp = [fn(dp8) for _, fn in fine_rows]
vals_hs = [fn(hs8) for _, fn in fine_rows]

ax1.barh(y + h, vals_tp, height=h, label='vLLM TP8 (20.87 ms)', color=c_tp, edgecolor='white', zorder=3)
ax1.barh(y,     vals_dp, height=h, label='vLLM DP8+EP8 (31.00 ms)', color=c_dp, edgecolor='white', zorder=3)
ax1.barh(y - h, vals_hs, height=h, label='HiSparse DP8+EP8 (33.68 ms)', color=c_hs, edgecolor='white', zorder=3)

for i in range(len(fine_rows)):
    for offset, v, col in [(h, vals_tp[i], c_tp), (0, vals_dp[i], c_dp), (-h, vals_hs[i], c_hs)]:
        if v >= 0.05:
            ax1.text(v + 0.08, y[i] + offset, f'{v:.2f}', va='center', ha='left', fontsize=7.5, color='#222222')

ax1.set_yticks(y)
ax1.set_yticklabels([r[0] for r in fine_rows], fontsize=8.8)
ax1.set_xlabel('Time per Decode Step (ms/token)')
ax1.set_xlim(0, 7.2)
ax1.set_title('(a) Fine-Grained Subsystem Comparison (8-Rank Mean)', pad=10)
ax1.legend(loc='lower right', fontsize=8.5, frameon=True, framealpha=0.95)
ax1.set_axisbelow(True)

# --- Panel B: Cross-Rank HiSparse Straggler -> EP AllGather Barrier ---
ranks = np.arange(8)
hs_per_rank = np.array([r['overlap']['hisparse_raw_ms'] for r in hs8['ranks']])
ag_per_rank = np.array([r['raw_fine_ms']['Comm_EP_AllGather'] for r in hs8['ranks']])
dp_ag_mean = dp8['raw_fine_ms']['Comm_EP_AllGather']
corr = np.corrcoef(hs_per_rank, ag_per_rank)[0, 1]

b1 = ax2.bar(ranks, hs_per_rank, width=0.58, label='Local HiSparse Kernels (Resolve + H2D)', color='#9B59B6', edgecolor='white', zorder=3)
b2 = ax2.bar(ranks, ag_per_rank, bottom=hs_per_rank, width=0.58, label='Local EP AllGather (includes straggler wait)', color='#E74C3C', alpha=0.88, edgecolor='white', zorder=3)

# Reference line for Baseline DP8 EP AllGather
ax2.axhline(dp_ag_mean, color='#2C3E50', ls='--', lw=1.3, zorder=4, label=f'Baseline DP8 EP AllGather mean ({dp_ag_mean:.2f} ms)')
ax2.axhline(np.mean(hs_per_rank + ag_per_rank), color='#7F8C8D', ls=':', lw=1.2, zorder=4)

for i in range(8):
    ax2.text(ranks[i], hs_per_rank[i] / 2.0, f'{hs_per_rank[i]:.2f}', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
    ax2.text(ranks[i], hs_per_rank[i] + ag_per_rank[i] / 2.0, f'{ag_per_rank[i]:.2f}', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
    ax2.text(ranks[i], hs_per_rank[i] + ag_per_rank[i] + 0.08, f'{hs_per_rank[i]+ag_per_rank[i]:.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold', color='#111111')

ax2.text(
    0.02, 0.97,
    f'Pearson r(HiSparse, EP_AllGather) = {corr:+.3f}\n'
    f'Fastest HiSparse (DP2: 1.67 ms) waits\n'
    f'longest in AllGather (3.17 ms) → flat\n'
    f'ceiling ≈ 4.75 ms (+0.40 ms tax)',
    transform=ax2.transAxes, va='top', ha='left', fontsize=8.0,
    bbox=dict(boxstyle='round,pad=0.35', facecolor='#FFF8E7', edgecolor='#E67E22', alpha=0.95),
)

ax2.set_xticks(ranks)
ax2.set_xticklabels([f'DP{i}' for i in ranks], fontsize=9)
ax2.set_ylim(0, 6.95)
ax2.set_ylabel('Time per Decode Step (ms/token)')
ax2.set_title('(b) HiSparse Cross-Rank Straggler → EP AllGather Barrier', pad=10)
ax2.legend(loc='upper right', fontsize=7.6, frameon=True, framealpha=0.95)
ax2.set_axisbelow(True)

fig.tight_layout(rect=[0, 0, 1, 0.94])
p2 = OUT_DIR / 'glm51_bs8_deep_diagnostics_20261203.png'
fig.savefig(p2, dpi=220)
plt.close(fig)
print(f'Saved {p2}')
