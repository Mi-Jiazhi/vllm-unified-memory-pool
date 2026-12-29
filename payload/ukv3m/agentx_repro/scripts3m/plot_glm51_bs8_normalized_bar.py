#!/usr/bin/env python3
"""Plot normalized stacked bar chart (HiSparse DP8+EP8 = 1.00) for GLM-5.1-FP8 bs=8 decode breakdown."""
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
    'font.size': 10.5,
    'axes.titlesize': 12.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
})

tp8 = data['baseline_tp8']
dp8 = data['baseline_dp8_ep8']
hs8 = data['hisparse_dp8_ep8']

norm_base = hs8['wall_step_ms_mean']  # 33.676 ms -> 1.000
arms = [tp8, dp8, hs8]
arm_labels = [
    'vLLM TP8\n(TP-Split Indexer)',
    'vLLM DP8+EP8\n(Pure HBM)',
    'HiSparse DP8+EP8\n(Host Offload = 1.00)',
]

# Stacking order bottom -> top
stack_specs = [
    ('Attn_Linear_GEMM',    'Attn & Non-MoE Linear GEMM', '#2F5D8A', None),
    ('MoE_Routed_Compute',  'MoE Routed Compute',         '#5DA5DA', None),
    ('Comm_TP_or_EP',       'Comm (TP NVLS / EP NCCL)',   '#E15759', None),
    ('DSA_Indexer_TopK',    'DSA Indexer + TopK',         '#F28E2B', None),
    ('MLA_Sparse_Attn',     'MLA Sparse Attention',       '#59A14F', None),
    ('HiSparse_Offload',    'HiSparse Offload (Res+H2D)', '#9B59B6', None),
    ('Norm_Quant_Shared',   'Norm / Quant / Exp. Shared', '#E9C46A', None),
    ('CPU_Launch_Sync_Gap', 'GPU Idle / Stream-Sync Gap', '#8C8C8C', None),
]

fig, ax = plt.subplots(figsize=(10.2, 6.0))

xs = np.arange(len(arms))
width = 0.50
bottom = np.zeros(len(arms))
bar_handles = []
bar_labels = []

for key, label, color, hatch in stack_specs:
    raw_vals = []
    for a in arms:
        ec = a['excl_coarse_ms']
        if key == 'Norm_Quant_Shared':
            raw_vals.append(ec['Norm_Quant_Misc'] + ec['MoE_Shared_Expert'])
        else:
            raw_vals.append(ec[key])
    norm_vals = np.array(raw_vals) / norm_base

    bars = ax.bar(
        xs, norm_vals, bottom=bottom, width=width,
        color=color, edgecolor='white', linewidth=0.9,
        hatch=hatch, zorder=3, label=label,
    )
    bar_handles.append(bars)
    bar_labels.append(label)

    # Segment numeric labels
    dark_bg = color in ('#2F5D8A', '#E15759', '#59A14F', '#9B59B6', '#8C8C8C')
    txt_color = 'white' if dark_bg else '#1A1A1A'
    for i, nv in enumerate(norm_vals):
        if nv >= 0.036:
            ax.text(
                xs[i], bottom[i] + nv / 2.0,
                f'{nv:.3f}',
                ha='center', va='center',
                fontsize=8.6, fontweight='bold', color=txt_color, zorder=5,
            )
    bottom += norm_vals

# Reference line at 1.00
ax.axhline(1.0, color='#666666', linestyle='--', linewidth=1.0, alpha=0.65, zorder=2)

# Top annotations (Normalized value + absolute ms)
for i, a in enumerate(arms):
    total_norm = bottom[i]
    raw_ms = a['wall_step_ms_mean']
    ax.text(
        xs[i], total_norm + 0.014,
        f'{total_norm:.3f}×\n({raw_ms:.2f} ms)',
        ha='center', va='bottom',
        fontsize=9.6, fontweight='bold', color='#111827', zorder=6,
        bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.88),
    )

# Right-side legend ordered top-to-bottom matching visual stack order
ax.legend(
    bar_handles[::-1], bar_labels[::-1],
    loc='center left', bbox_to_anchor=(1.02, 0.5),
    frameon=True, framealpha=0.95, edgecolor='#D1D5DB',
    fontsize=9.2, title='Critical-Path Breakdown', title_fontsize=9.6,
)

ax.set_xticks(xs)
ax.set_xticklabels(arm_labels, fontsize=10.2, fontweight='bold')
ax.set_ylim(0, 1.16)
ax.set_yticks(np.linspace(0.0, 1.0, 6))
ax.set_yticklabels([f'{v:.1f}' for v in np.linspace(0.0, 1.0, 6)])
ax.set_ylabel('Normalized Decode Step Time (HiSparse DP8+EP8 = 1.0)')
ax.set_title(
    'GLM-5.1-FP8 (78L, 72K Prompt, bs = 8) Normalized Decode Time Breakdown',
    pad=12,
)
ax.set_axisbelow(True)

fig.tight_layout()
p_png = OUT_DIR / 'glm51_bs8_breakdown_normalized_20261203.png'
p_pdf = OUT_DIR / 'glm51_bs8_breakdown_normalized_20261203.pdf'
fig.savefig(p_png, dpi=240, bbox_inches='tight')
fig.savefig(p_pdf, bbox_inches='tight')
plt.close(fig)
print(f'Saved {p_png} and {p_pdf}')
