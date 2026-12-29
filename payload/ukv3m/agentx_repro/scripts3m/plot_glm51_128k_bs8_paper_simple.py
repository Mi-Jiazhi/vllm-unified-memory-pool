#!/usr/bin/env python3
"""Horizontal normalized stacked bar chart for GLM-5.1-FP8 decode-step breakdown
at 128K (131,072 tokens), bs=8 (Fig. 3 in paper).

Normalized to HiSparse (DP8xEP8) = 1.00 (34.5 ms).
Designed at ~5.064 in tight PDF width so LaTeX \\columnwidth (3.335 in) scales
at 3.335 / 5.064 = 0.6586x, matching Fig. 11 (6.300 / 9.565 = 0.6586x) for
exact 1:1 rendered PDF typography and STIXGeneral styling.

Outputs:
  pd_dsv4_run/glm51_128k_bs8_breakdown_paper_simple_20261203.pdf
  pd_dsv4_run/glm51_128k_bs8_breakdown_paper_simple_20261203.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RUN_ROOT = Path('/dockerdata/ukv3m/agentx_repro/runs4p4d/glm51_128k_bs8_breakdown_20261203')
OUT_DIR = Path('/dockerdata/vllm-unified-memory-pool/pd_dsv4_run')
data = json.loads((RUN_ROOT / 'bs8_128k_breakdown_analysis.json').read_text())

plt.rcParams.update({
    'font.family': 'STIXGeneral',
    'mathtext.fontset': 'stix',
    'font.size': 13.0,
    'axes.labelsize': 13.5,
    'xtick.labelsize': 11.4,
    'ytick.labelsize': 12.2,
    'legend.fontsize': 13.0,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 1.1,
    'axes.edgecolor': '#000000',
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.size': 3.5,
    'ytick.major.size': 3.5,
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})

tp8 = data['baseline_tp8']
dp8 = data['baseline_dp8_ep8']
hs8 = data['hisparse_dp8_ep8']

norm_base = hs8['wall_step_ms_mean']  # 34.498 ms -> 1.000
arms = [tp8, dp8, hs8]
y_labels = [
    'vLLM\n(TP8*)',
    'vLLM\n(DP8×EP8)',
    'HiSparse\n(DP8×EP8)',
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


stack_specs = [
    ('Core_Compute',        'MoE, Sparse Attn & Norm', '#e5e7eb', '#1f2937'),
    ('Attn_Linear_GEMM',    'Non-MoE Linear GEMM',     '#3b73a5', 'white'),
    ('Comm_TP_or_EP',       'Communication (TP / EP)', '#e08e52', '#1f2937'),
    ('HiSparse_Offload',    'HiSparse Offload',        '#5aa88d', 'white'),
    ('CPU_Launch_Sync_Gap', 'Sync & Launch Bubbles',   '#7f8fb8', 'white'),
]

# Tight PDF width ~5.064 in -> scales 3.335/5.064 = 0.6586x into \columnwidth (1:1 with Fig. 11)
fig, ax = plt.subplots(figsize=(5.19, 2.88), dpi=300)
fig.subplots_adjust(left=0.20, right=0.988, top=0.70, bottom=0.19)

ys = np.arange(len(arms))[::-1]  # TP8 on top -> HiSparse on bottom
bar_h = 0.62
left = np.zeros(len(arms))
handles = []
labels = []

for key, label, color, txt_c in stack_specs:
    norm_vals = np.array([get_bucket_ms(a, key) / norm_base for a in arms])
    bars = ax.barh(
        ys, norm_vals, left=left, height=bar_h,
        color=color, edgecolor='white', linewidth=1.0, zorder=3, label=label,
    )
    handles.append(bars)
    labels.append(label)

    for i, nv in enumerate(norm_vals):
        if nv >= 0.055:
            if nv < 0.075:
                fs = 8.4
            elif nv < 0.12:
                fs = 11.4
            else:
                fs = 12.0
            ax.text(
                left[i] + nv / 2.0, ys[i],
                f'{nv:.2f}',
                ha='center', va='center',
                fontsize=fs, fontweight='normal', color=txt_c, zorder=5,
            )
    left += norm_vals

ax.axvline(1.0, color='#64748b', linestyle='--', linewidth=0.95, alpha=0.7, zorder=2)

for i, a in enumerate(arms):
    raw_ms = a['wall_step_ms_mean']
    ax.text(
        left[i] + 0.016, ys[i],
        f'{left[i]:.2f}×\n({raw_ms:.1f} ms)',
        ha='left', va='center',
        fontsize=11.6, fontweight='normal', color='#111827', linespacing=0.95, zorder=6,
        bbox=dict(boxstyle='round,pad=0.04', facecolor='white', edgecolor='none', alpha=0.92),
    )

ax.set_yticks(ys)
ax.set_yticklabels(y_labels, fontsize=12.2, fontweight='normal', linespacing=0.95)
ax.set_xlim(0, 1.20)
ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.tick_params(axis='x', labelsize=11.4)
ax.set_xlabel('Normalized Step Latency (HiSparse DP8×EP8 = 1.0)', fontsize=13.5, labelpad=4)
ax.grid(axis='x', linestyle=':', linewidth=0.6, color='#cbd5e1', alpha=0.9, zorder=0)
ax.set_axisbelow(True)

leg = fig.legend(
    handles, labels,
    loc='upper center', bbox_to_anchor=(0.505, 1.00),
    ncol=2, frameon=False, fontsize=13.0,
    columnspacing=1.0, handletextpad=0.38, handlelength=1.30, labelspacing=0.25,
)

p_png = OUT_DIR / 'glm51_128k_bs8_breakdown_paper_simple_20261203.png'
p_pdf = OUT_DIR / 'glm51_128k_bs8_breakdown_paper_simple_20261203.pdf'
fig.savefig(p_png, dpi=300, bbox_inches='tight', bbox_extra_artists=(leg,), pad_inches=0.03)
fig.savefig(p_pdf, bbox_inches='tight', bbox_extra_artists=(leg,), pad_inches=0.03)
plt.close(fig)
print(f'Saved {p_png} and {p_pdf}')
