#!/usr/bin/env python3
"""Simplified paper-ready normalized stacked bar chart (HiSparse DP8+EP8 = 1.00).

Styled to match the paper's exact tab10 color palette (#1f77b4 / #d62728 / #ff7f0e / #2ca02c,
sampled as #2374ad / #cf2a2c / #f3811d / #309d31) and serif typography.
"""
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
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'font.size': 10.5,
    'axes.titlesize': 11.5,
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
    'vLLM (TP8)',
    'vLLM (DP8×EP8)',
    'HiSparse (DP8×EP8)',
]


def get_bucket_ms(a: dict, key: str) -> float:
    ec = a['excl_coarse_ms']
    if key == 'Core_Compute':
        return (
            ec['MoE_Routed_Compute']
            + ec['DSA_Indexer_TopK']
            + ec['MLA_Sparse_Attn']
            + ec['Norm_Quant_Misc']
            + ec['MoE_Shared_Expert']
        )
    return ec[key]


# Exact palette matching the user's paper legend:
#   Blue   #1f77b4 (sampled #2374ad) -> Non-MoE Linear GEMM
#   Red    #d62728 (sampled #cf2a2c) -> Communication (TP / EP)
#   Green  #2ca02c (sampled #309d31) -> HiSparse Offload (matches HiSparse green in paper!)
#   Orange #ff7f0e (sampled #f3811d) -> Sync & Launch Bubbles
#   Neutral light gray #d8dde3       -> Core Compute (MoE, Sparse Attn & Norm)
stack_specs = [
    ('Core_Compute',        'MoE, Sparse Attn & Norm',  '#d8dde3', '#1f2937'),
    ('Attn_Linear_GEMM',    'Non-MoE Linear GEMM',      '#1f77b4', 'white'),
    ('Comm_TP_or_EP',       'Communication (TP / EP)',  '#d62728', 'white'),
    ('HiSparse_Offload',    'HiSparse Offload',         '#2ca02c', 'white'),
    ('CPU_Launch_Sync_Gap', 'Sync & Launch Bubbles',    '#ff7f0e', 'white'),
]

fig, ax = plt.subplots(figsize=(7.2, 5.1))

xs = np.arange(len(arms))
width = 0.48
bottom = np.zeros(len(arms))
handles = []
labels = []

for key, label, color, txt_color in stack_specs:
    norm_vals = np.array([get_bucket_ms(a, key) / norm_base for a in arms])
    bars = ax.bar(
        xs, norm_vals, bottom=bottom, width=width,
        color=color, edgecolor='white', linewidth=1.0, zorder=3, label=label,
    )
    handles.append(bars)
    labels.append(label)

    for i, nv in enumerate(norm_vals):
        if nv >= 0.045:
            ax.text(
                xs[i], bottom[i] + nv / 2.0,
                f'{nv:.2f}',
                ha='center', va='center',
                fontsize=9.8, fontweight='bold', color=txt_color, zorder=5,
            )
    bottom += norm_vals

# Dashed 1.0 reference line
ax.axhline(1.0, color='#666666', linestyle='--', linewidth=1.0, alpha=0.65, zorder=2)

# Clean total labels above each bar
for i, a in enumerate(arms):
    total_norm = bottom[i]
    raw_ms = a['wall_step_ms_mean']
    ax.text(
        xs[i], total_norm + 0.018,
        f'{total_norm:.2f}× ({raw_ms:.1f} ms)',
        ha='center', va='bottom',
        fontsize=10.2, fontweight='bold', color='#111111', zorder=6,
        bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.90),
    )

ax.set_xticks(xs)
ax.set_xticklabels(arm_labels, fontsize=11.0, fontweight='bold')
ax.set_ylim(0, 1.15)
ax.set_yticks(np.linspace(0.0, 1.0, 6))
ax.set_yticklabels([f'{v:.1f}' for v in np.linspace(0.0, 1.0, 6)], fontsize=10.5)
ax.set_ylabel('Normalized Step Latency\n(HiSparse DP8×EP8 = 1.0)', fontsize=11.0)
ax.set_axisbelow(True)

# Compact top legend matching paper serif aesthetic
ax.legend(
    handles, labels,
    loc='lower center', bbox_to_anchor=(0.5, 1.02),
    ncol=3, frameon=False, fontsize=9.6,
    columnspacing=1.1, handletextpad=0.45, handlelength=1.4,
)

fig.tight_layout()
p_png = OUT_DIR / 'glm51_bs8_breakdown_paper_simple_20261203.png'
p_pdf = OUT_DIR / 'glm51_bs8_breakdown_paper_simple_20261203.pdf'
fig.savefig(p_png, dpi=300, bbox_inches='tight')
fig.savefig(p_pdf, bbox_inches='tight')
plt.close(fig)
print(f'Saved {p_png} and {p_pdf}')
