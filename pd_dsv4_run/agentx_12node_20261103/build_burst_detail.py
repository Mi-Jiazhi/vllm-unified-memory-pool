#!/usr/bin/env python3
"""Render report_agentx_64card_burst_detail.html: the burst rounds of the four MTP + Humming D
layouts at p128 / p192 / p256 / p320 / p384 (PLAN_agentx_64card_burst_p256_p384.md §10-§12,
2026-11-08/09), with the analyses of report_agentx_12node_main_detail.html (trend charts,
decomposition, bottleneck timelines, comparison, per-instance tables, summary tables).

Inputs: data/main_formal/{summary,bn,steptime}_<label>_b_p<level>.json (WINDOW_SKIP=900),
the spread cases of build_main_detail.load() for the 5P3D / 4P4D direction, and
data/burst45_smoke/ (group Q's PP2 x TP4 check-only smoke in data/burst45_smoke/q/).
Page text and charts.js live in report_burst_detail/; the other page parts are shared
with report_main_detail/.
The PR #53592 tree series (group S, PLAN_hisparse_dsv4_flash_1p1d.md §10: P -> D over NIXL,
HiSparse on / off, P with Humming or Marlin, plus one Mooncake case) sit next to the four layouts
in every table and chart; the P MoE A/B comes from data/pbench/, the D-side HiSparse segments
from data/main_formal/hstl_<label>_p<level>.json (scripts12n/hs_timeline_12n.py).
"""

import json

import build_main_detail as M

HERE = M.HERE
PARTS = HERE / 'report_burst_detail'
LEVELS = [128, 192, 256, 320, 384]
SKIP_MIN = 15  # statistics span: minutes 15-45 of the 2700 s window
_PR = 'PR #53592 树'
# key -> placement of the layout's instances on its eight hosts (and, for the PR tree, its setup).
DESC = {
    'A8mb': 'P₀–P₃、D₀–D₃ 各占一台，TP8 / EP8',
    'B8mb': 'P₀–P₄、D₀–D₂ 各占一台，TP8 / EP8',
    'E8mb': '四对主机各一个跨机 PP2×TP4 P 与 D',
    'H8mb': '三对主机各一个跨机 PP2×TP4 P 与 D + 2 × 单机 PP2×TP4 P',
    'A8x': f'同 TP8 4P4D 的摆放；{_PR}，NIXL 交接，P 用 Humming（该树默认）',
    'A8xh': f'同上，D 加 HiSparseConnector（256 GiB 主机池）',
    'B8x': f'同 TP8 5P3D 的摆放；{_PR}，NIXL 交接，P 用 Humming（该树默认）',
    'B8xh': f'同上，D 加 HiSparseConnector（256 GiB 主机池）',
    'A8xm': f'同 TP8 4P4D 的摆放；{_PR}，NIXL 交接，P 用 Marlin（与本报告一致）',
    'A8xmh': f'同上，D 加 HiSparseConnector（256 GiB 主机池）',
    'B8xm': f'同 TP8 5P3D 的摆放；{_PR}，NIXL 交接，P 用 Marlin（与本报告一致）',
    'B8xmh': f'同上，D 加 HiSparseConnector（256 GiB 主机池）',
    'A8mc': f'同 TP8 4P4D 的摆放；{_PR}，Mooncake 推送交接（同本报告），P 用 Humming，不扩展 KV cache',
}
# key -> (case label, short name, long name, color, GPUs); key / label as in build_main_detail.LAYOUTS.
LAYOUTS = {key: (label, name, f'{name}（{DESC[key]}）', color, 64) for key, label, name, color in (
    ('A8mb', 'A8m_4p4d_b', 'TP8 4P4D', '#0057e7'),
    ('B8mb', 'B8m_5p3d_b', 'TP8 5P3D', '#00a884'),
    ('E8mb', 'E8m_4p4d_b', 'PP2×TP4 4P4D', '#ff5a00'),
    ('H8mb', 'H8m_5p3d_b', 'PP2×TP4 5P3D', '#c2008a'),
    ('A8x', 'A8m_4p4d_nx_b', 'PR·TP8 4P4D NIXL', '#7fa8f0'),
    ('A8xh', 'A8m_4p4d_hs_b', 'PR·TP8 4P4D NIXL + HiSparse', '#0b2f8a'),
    ('B8x', 'B8m_5p3d_nx_b', 'PR·TP8 5P3D NIXL', '#7fd6c0'),
    ('B8xh', 'B8m_5p3d_hs_b', 'PR·TP8 5P3D NIXL + HiSparse', '#005c45'),
    ('A8xm', 'A8m_4p4d_nx_pm', 'PR·TP8 4P4D NIXL P-Marlin', '#c4a6e6'),
    ('A8xmh', 'A8m_4p4d_hs_pm', 'PR·TP8 4P4D NIXL P-Marlin + HiSparse', '#55248a'),
    ('B8xm', 'B8m_5p3d_nx_pm', 'PR·TP8 5P3D NIXL P-Marlin', '#dcc36a'),
    ('B8xmh', 'B8m_5p3d_hs_pm', 'PR·TP8 5P3D NIXL P-Marlin + HiSparse', '#7a5a00'),
    ('A8mc', 'A8m_4p4d_mc_b', 'PR·TP8 4P4D Mooncake', '#8c8c8c'),
)}
# Cases whose label differs from the series label at one level (rerun after a failed first run).
CASE_LABEL = {('B8x', 128): 'B8m_5p3d_nx_b_r2'}
NATIVE = ('A8mb', 'B8mb', 'E8mb', 'H8mb')
# key -> (host group label, parallel mode, P : D ratio, two-word label for stacked bars, tree, HiSparse, P MoE)
EXTRA = {
    'A8mb': ('组 Q', 'TP8', '4P4D', 'TP8·4P4D', 'native', False, 'Marlin'),
    'B8mb': ('组 Q', 'TP8', '5P3D', 'TP8·5P3D', 'native', False, 'Marlin'),
    'E8mb': ('组 Q / R', 'PP2×TP4', '4P4D', 'PP·4P4D', 'native', False, 'Marlin'),
    'H8mb': ('组 Q / R', 'PP2×TP4', '5P3D', 'PP·5P3D', 'native', False, 'Marlin'),
    'A8x': ('组 S', 'TP8', '4P4D', 'NX·4P4D', 'pr', False, 'Humming'),
    'A8xh': ('组 S', 'TP8', '4P4D', 'HS·4P4D', 'pr', True, 'Humming'),
    'B8x': ('组 S', 'TP8', '5P3D', 'NX·5P3D', 'pr', False, 'Humming'),
    'B8xh': ('组 S', 'TP8', '5P3D', 'HS·5P3D', 'pr', True, 'Humming'),
    'A8xm': ('组 S', 'TP8', '4P4D', 'NXm·4P4D', 'pr', False, 'Marlin'),
    'A8xmh': ('组 S', 'TP8', '4P4D', 'HSm·4P4D', 'pr', True, 'Marlin'),
    'B8xm': ('组 S', 'TP8', '5P3D', 'NXm·5P3D', 'pr', False, 'Marlin'),
    'B8xmh': ('组 S', 'TP8', '5P3D', 'HSm·5P3D', 'pr', True, 'Marlin'),
    'A8mc': ('组 S', 'TP8', '4P4D', 'MC·4P4D', 'pr', False, 'Humming'),
}
# PP2 x TP4 at p256 / p384 ran on group R (11-08); the PR tree series on group S; the rest on group Q.
GROUP_R = {('E8mb', 256), ('E8mb', 384), ('H8mb', 256), ('H8mb', 384)}
PAIRS = [('TP8', 'A8mb', 'B8mb'), ('PP2×TP4', 'E8mb', 'H8mb'),
         ('PR·TP8 NIXL', 'A8x', 'B8x'), ('PR·TP8 NIXL + HiSparse', 'A8xh', 'B8xh'),
         ('PR·TP8 NIXL P-Marlin', 'A8xm', 'B8xm'), ('PR·TP8 NIXL P-Marlin + HiSparse', 'A8xmh', 'B8xmh')]
# HiSparse on -> off of the same setup.
HS_PAIRS = [('A8xh', 'A8x'), ('B8xh', 'B8x'), ('A8xmh', 'A8xm'), ('B8xmh', 'B8xm')]
SPREAD = {'A8mb': 'A8m', 'B8mb': 'B8m', 'E8mb': 'E8m', 'H8mb': 'H8m'}
STEP_BINS = ('1-10', '10-20', '20-30', '30-40', '40-50', '50-1000')
SMOKE_SPECS = [
    ('TP8 4P4D（组 Q 八台：四条 P→D 路径覆盖全部主机；AgentX 用 burst 起步）', M.SMOKE_BURST, 'A8m_smoke_p16', 'A8m_smoke_p16'),
    ('PP2×TP4 4P4D（组 R 八台：四对 PP2×TP4 P / D 覆盖全部主机；AgentX 用 burst 起步）',
     M.SMOKE_BURST, 'E8m_smoke_p16', 'E8m_smoke_p16'),
]
# Check-only smoke (SMOKE_CASE=16:0, no AgentX phase) before the p128-p320 PP2 x TP4 cases on group Q.
SMOKE_CHECK = ('PP2×TP4 4P4D（组 Q 八台，p128–p320 前；只做检查、无 AgentX 阶段）', M.SMOKE_BURST / 'q', 'E8m_smoke_p16')


def group(key, lv):
    if EXTRA[key][4] == 'pr':
        return '组 S'
    return '组 R' if (key, lv) in GROUP_R else '组 Q'


def load():
    summ, bn = {}, {}
    for key, (label, *_rest) in LAYOUTS.items():
        for lv in LEVELS:
            path = M.DATA / f'summary_{CASE_LABEL.get((key, lv), label)}_p{lv}.json'
            if path.exists():
                summ[(key, lv)] = M._load1(path)
                bn[(key, lv)] = M._load1(path.with_name(path.name.replace('summary_', 'bn_')))
    spread, _ = M.load()
    return summ, bn, spread


def _rel(a, b):
    return 100 * (M._thr(a) / M._thr(b) - 1)


def concl_rows(summ):
    """Headline table: one row per series, window tok/s at every level (best of the four layouts in bold)."""
    thr = {k_lv: M._thr(r) for k_lv, r in summ.items()}
    best = {lv: max(thr[(k, lv)] for k in NATIVE if (k, lv) in thr) for lv in LEVELS}
    out = []
    for key, (_label, name, *_rest) in LAYOUTS.items():
        have = [lv for lv in LEVELS if (key, lv) in summ]
        if not have:
            continue
        peak = max(have, key=lambda lv: thr[(key, lv)])

        def every(f, n=1, key=key):
            return ' / '.join(M.fmt(f(summ[(key, lv)]), n) if (key, lv) in summ else '—' for lv in LEVELS)

        def tok(lv, key=key):
            if (key, lv) not in thr:
                return '—'
            v = M.fmt(thr[(key, lv)])
            return f'<span class="best">{v}</span>' if key in NATIVE and thr[(key, lv)] == best[lv] else v
        if EXTRA[key][4] == 'pr':
            machines = '组 S'
        else:
            machines = '组 Q' if key in ('A8mb', 'B8mb') else '组 Q（p256 / p384 组 R）'
        cls = ' class="hl"' if EXTRA[key][5] else ''
        out.append(
            f'<tr{cls}><td>{name}</td><td>{machines}</td>{"".join(f"<td>{tok(lv)}</td>" for lv in LEVELS)}'
            f'<td>p{peak}</td>'
            f'<td>{every(lambda r: r["ttft_ms"]["mean"] / 1000)}</td><td>{every(lambda r: r["itl_ms"]["mean"])}</td>'
            f'<td>{every(lambda r: 100 * M.mean(r, "d", lambda x: x["kv_usage"]["mean"]), 0)}</td>'
            f'<td>{every(lambda r: sum(x["preemptions"] for x in M.insts(r, "d")), 0)}</td>'
            f'<td>{every(lambda r: r["send_window"]["prefill"]["waiting_sum"]["mean"], 0)}</td></tr>')
    return ''.join(out)


# 5P3D -> 4P4D of the same setup; HiSparse on -> off of the same setup.
REL = {five: (four, '比 4P4D') for _mode, four, five in PAIRS}
REL.update({on: (off, '比关') for on, off in HS_PAIRS})


def _hs_cell(r):
    """HiSparse hot-buffer hit rate (mean over Ds) / host -> GPU GB/s (sum over Ds)."""
    hs = [x['hisparse'] for x in M.insts(r, 'd') if x.get('hisparse')]
    if not hs:
        return '—'
    return f'{100 * sum(h["hit_rate"] or 0 for h in hs) / len(hs):.1f}% / {M.fmt(sum(h["h2d_gb_s"] for h in hs))}'


def burst_rows(summ, bn):
    """One row per case, levels in order, series in LAYOUTS order; HiSparse-on rows highlighted."""
    out = []
    for lv in LEVELS:
        for key in LAYOUTS:
            r, b = summ.get((key, lv)), bn.get((key, lv))
            if r is None:
                continue
            w, d = r['send_window'], M.insts(r, 'd')
            base = REL.get(key)
            rel = (f' <span class="small">（{base[1]} {_rel(r, summ[(base[0], lv)]):+.1f}%）</span>'
                   if base and (base[0], lv) in summ else '')
            win = sum(b['win5']) / len(b['win5'])
            dev = max(abs(x / win - 1) for x in b['win5'])
            cls = ' class="hl"' if EXTRA[key][5] else ''
            out.append(
                f'<tr{cls}><td>{LAYOUTS[key][1]}</td><td>p{lv}</td><td>{group(key, lv)}</td>'
                f'<td><b>{M.fmt(M._thr(r))}</b>{rel}</td>'
                f'<td>{M.fmt(r["profile_requests"] / w["seconds"], 2)}</td>'
                f'<td>{M.fmt(r["ttft_ms"]["mean"] / 1000)} s / {M.fmt(r["itl_ms"]["mean"])} ms</td>'
                f'<td>{M.fmt(w["client_inflight"]["mean"], 0)}</td>'
                f'<td>{r["profile_requests"]:,} / {r["lanes"]["profiling_cancelled"]} / {r["error_records"]}</td>'
                f'<td>{M.fmt(M.mean(r, "d", lambda x: x["running"]["mean"]))}</td>'
                f'<td>{M.fmt(100 * M.mean(r, "d", lambda x: x["kv_usage"]["mean"]), 0)}%</td>'
                f'<td>{M.fmt(sum(x["capacity_wait"]["mean"] for x in d))} / '
                f'{M.fmt(sum(x["deferred_wait"]["mean"] for x in d))}</td>'
                f'<td>{M.fmt(sum(x["preemptions"] for x in d), 0)}</td><td>{M.fmt(M._accept_len(r), 2)}</td>'
                f'<td>{M.fmt(w["prefill"]["waiting_sum"]["mean"])}</td>'
                f'<td>{M.fmt(M.mean(r, "p", lambda x: x["gpu_util"]["mean"]), 0)}%</td>'
                f'<td>{"/".join(f"{v:.0f}" for v in (M._prefix_split(r) or []))}</td>'
                f'<td>{"/".join(f"{v:.0f}" for v in b["share"])}</td>'
                f'<td>{M.fmt(min(b["win5"]), 0)}–{M.fmt(max(b["win5"]), 0)}（{100 * dev:.1f}%）</td>'
                f'<td>{M.fmt(r["lanes"]["warmup_seconds"], 0)}</td><td>{_hs_cell(r)}</td></tr>')
    return ''.join(out)


def rank_rows(summ, spread):
    """5P3D against 4P4D of the same setup and level: spread (11-07, minutes 0-30) next to burst."""
    out = []
    for mode, four, five in PAIRS:
        for lv in LEVELS:
            b4, b5 = summ.get((four, lv)), summ.get((five, lv))
            if b4 is None or b5 is None:
                continue
            s4, s5 = spread.get((SPREAD.get(four), lv)), spread.get((SPREAD.get(five), lv))
            sp = f'{M.fmt(M._thr(s4))} → {M.fmt(M._thr(s5))}（{_rel(s5, s4):+.1f}%）' if s4 and s5 else '—'
            out.append(
                f'<tr><td>{mode}</td><td>p{lv}</td><td>{group(four, lv)}</td><td>{sp}</td>'
                f'<td>{M.fmt(M._thr(b4))} → {M.fmt(M._thr(b5))}（<b>{_rel(b5, b4):+.1f}%</b>）</td>'
                f'<td>{M.fmt(b4["ttft_ms"]["mean"] / 1000)} → {M.fmt(b5["ttft_ms"]["mean"] / 1000)} s</td>'
                f'<td>{M.fmt(b4["itl_ms"]["mean"])} → {M.fmt(b5["itl_ms"]["mean"])} ms</td>'
                f'<td>{M.fmt(b4["send_window"]["prefill"]["waiting_sum"]["mean"])} → '
                f'{M.fmt(b5["send_window"]["prefill"]["waiting_sum"]["mean"])}</td>'
                f'<td>{M.fmt(100 * M.mean(b4, "d", lambda x: x["kv_usage"]["mean"]), 0)}% → '
                f'{M.fmt(100 * M.mean(b5, "d", lambda x: x["kv_usage"]["mean"]), 0)}%</td></tr>')
    return ''.join(out)


def hs_onoff_rows(summ):
    """HiSparse on against off of the same PR tree setup and level."""
    out = []
    for on, off in HS_PAIRS:
        for lv in LEVELS:
            a, b = summ.get((off, lv)), summ.get((on, lv))
            if a is None or b is None:
                continue
            da, db = M.insts(a, 'd'), M.insts(b, 'd')
            run_a = M.mean(a, 'd', lambda x: x['running']['mean'])
            run_b = M.mean(b, 'd', lambda x: x['running']['mean'])
            kv_a = M.mean(a, 'd', lambda x: x['kv_usage']['mean'])
            kv_b = M.mean(b, 'd', lambda x: x['kv_usage']['mean'])
            out.append(
                f'<tr><td>{LAYOUTS[off][1]}</td><td>p{lv}</td>'
                f'<td>{M.fmt(M._thr(a))} → {M.fmt(M._thr(b))}（<b>{_rel(b, a):+.1f}%</b>）</td>'
                f'<td>{M.fmt(a["profile_requests"] / a["send_window"]["seconds"], 2)} → '
                f'{M.fmt(b["profile_requests"] / b["send_window"]["seconds"], 2)}</td>'
                f'<td>{M.fmt(a["ttft_ms"]["mean"] / 1000)} → {M.fmt(b["ttft_ms"]["mean"] / 1000)} s</td>'
                f'<td>{M.fmt(a["itl_ms"]["mean"])} → {M.fmt(b["itl_ms"]["mean"])} ms</td>'
                f'<td>{M.fmt(run_a)} → {M.fmt(run_b)}</td><td>{100 * kv_a:.0f}% → {100 * kv_b:.0f}%</td>'
                f'<td>{100 * kv_a / run_a:.2f}% → {100 * kv_b / run_b:.2f}%</td>'
                f'<td>{M.fmt(sum(x["capacity_wait"]["mean"] for x in da))} → {M.fmt(sum(x["capacity_wait"]["mean"] for x in db))}</td>'
                f'<td>{M.fmt(sum(x["preemptions"] for x in da), 0)} → {M.fmt(sum(x["preemptions"] for x in db), 0)}</td>'
                f'<td>{M.fmt(run_a / a["itl_ms"]["mean"] * 1000, 0)} → {M.fmt(run_b / b["itl_ms"]["mean"] * 1000, 0)}</td>'
                f'<td>{_hs_cell(b)}</td></tr>')
    return ''.join(out)


def steptime_rows():
    """Pooled per-D verify-round time by running count (step_time_12n.py) of every case."""
    out = []
    for key, (label, name, *_rest) in LAYOUTS.items():
        for lv in LEVELS:
            path = M.DATA / f'steptime_{CASE_LABEL.get((key, lv), label)}_p{lv}.json'
            if not path.exists():
                continue
            pooled = M._load1(path)['pooled']
            cells = ''.join(
                f'<td>{M.fmt(c["round_ms"], 0)} / {M.fmt(c["accept_len"], 2)} / <b>{M.fmt(c["token_ms"], 1)}</b> '
                f'<span class="small">({c["windows"]})</span></td>' if (c := pooled.get(b)) else '<td>—</td>'
                for b in STEP_BINS)
            out.append(f'<tr><td>{name}</td><td>p{lv}</td><td>{group(key, lv)}</td>{cells}</tr>')
    return ''.join(out)


def smoke_check_row(name, base, case):
    """A smoke_rows() row for a check-only smoke: the AgentX columns stay empty."""
    checks = [json.loads(p.read_text()) for p in sorted(base.glob(f'smoke_{case}_p[0-9].json'))]
    s = checks[0]
    failures = [f for c in checks for f in c['failures']]
    verdict = failures or f'通过（{len(checks)} 个 P 各一遍）'
    st = M._load1(base / f'summary_{case}.json')['startup']
    kv = {k: min(v['kv_tokens']) for k, v in st.items() if v['kv_tokens']}
    kvg = {k: min(v['kv_gib']) for k, v in st.items() if v['kv_gib']}
    wt = {k: max(v['weights_gib']) for k, v in st.items() if v['weights_gib']}
    return (f'<tr><td>{name}</td><td>{verdict}</td>'
            f'<td>{M.fmt(s["store_hit"]["P_delta"]["external_prefix_cache_hits_total"], 0)} / {s["store_hit"]["prompt_tokens"]:,}</td>'
            f'<td>{M.fmt(wt.get("p0"), 1)}</td><td>{M.fmt(kvg["p0"], 2)} / {M.fmt(kvg["d0"], 2)}</td>'
            f'<td>{M.fmt(kv["p0"] / 1e6, 2)}M / {M.fmt(kv["d0"] / 1e6, 2)}M</td>'
            + '<td>—</td>' * 6 + '</tr>')


# 4P4D p256 with HiSparse off: this report's TP8 case, then the PR tree with each transport / P MoE backend.
HS_SPLIT = [
    ('本报告：cc1d020 + ①–⑪，Mooncake 推送', 'Marlin', 'A8m_4p4d_b_p256'),
    ('PR 树，Mooncake 推送', 'Humming', 'A8m_4p4d_mc_b_p256'),
    ('PR 树，NIXL 拉取', 'Humming', 'A8m_4p4d_nx_b_p256'),
    ('PR 树，NIXL 拉取', 'Marlin', 'A8m_4p4d_nx_pm_p256'),
]
# Little's law for D at p256 with HiSparse off.
HS_LITTLE = [
    ('本报告（Mooncake 推送，P Marlin）', '4P4D', 'A8m_4p4d_b_p256'),
    ('本报告（Mooncake 推送，P Marlin）', '5P3D', 'B8m_5p3d_b_p256'),
    ('PR 树，Mooncake 推送，P Humming', '4P4D', 'A8m_4p4d_mc_b_p256'),
    ('PR 树，NIXL 拉取，P Humming', '4P4D', 'A8m_4p4d_nx_b_p256'),
    ('PR 树，NIXL 拉取，P Humming', '5P3D', 'B8m_5p3d_nx_b_p256'),
    ('PR 树，NIXL 拉取，P Marlin', '4P4D', 'A8m_4p4d_nx_pm_p256'),
    ('PR 树，NIXL 拉取，P Marlin', '5P3D', 'B8m_5p3d_nx_pm_p256'),
]
# TP8 5P3D NIXL (P Humming): D-side segments, minutes of the statistics span; the p320 HiSparse
# D crosses the 90% KV watermark at minute 26.
HS_REGIME = [
    ('B8m_5p3d_nx_b_p320', 'p320', False, 20, 26),
    ('B8m_5p3d_nx_b_p320', 'p320', False, 26, 30),
    ('B8m_5p3d_hs_b_p320', 'p320', True, 20, 26),
    ('B8m_5p3d_hs_b_p320', 'p320', True, 26, 30),
    ('B8m_5p3d_hs_b_p256', 'p256', True, 0, 30),
    ('B8m_5p3d_hs_b_p384', 'p384', True, 0, 30),
]


def _phase(d, key):
    return sum(x['phase_mean_s'].get(key) or 0 for x in d) / len(d)


def hs_split_rows():
    out = []
    for name, p_moe, case in HS_SPLIT:
        r = M._load1(M.DATA / f'summary_{case}.json')
        w, d, p = r['send_window'], M.insts(r, 'd'), M.insts(r, 'p')
        sec = w['seconds']
        out.append(
            f'<tr><td>{name}</td><td>{p_moe}</td><td><b>{M.fmt(M._thr(r))}</b></td>'
            f'<td>{M.fmt(r["profile_requests"] / sec, 2)}</td>'
            f'<td>{M.fmt(r["ttft_ms"]["mean"] / 1000)} s / {M.fmt(r["itl_ms"]["mean"])} ms</td>'
            f'<td>{M.fmt(M.mean(r, "d", lambda x: x["running"]["mean"]))}</td>'
            f'<td>{M.fmt(100 * M.mean(r, "d", lambda x: x["kv_usage"]["mean"]), 0)}%</td>'
            f'<td>{M.fmt(sum(x["deferred_wait"]["mean"] for x in d))} / {M.fmt(sum(x["capacity_wait"]["mean"] for x in d))}</td>'
            f'<td>{M.fmt(sum(x["preemptions"] for x in d), 0)}</td><td>{M.fmt(_phase(d, "request_queue_time"))} s</td>'
            f'<td>{M.fmt(_phase(p, "request_prefill_time"), 2)} s</td>'
            f'<td>{M.fmt(r["profile_requests"] / sec / len(p), 2)}</td><td>{M.fmt(M._accept_len(r), 2)}</td></tr>')
    return ''.join(out)


def hs_pbench_rows():
    """Serial P prefill (bench_prefill_chunk.py): PR tree Humming / Marlin, and this report's tree with Marlin."""
    runs = [json.loads((M.HERE / 'data' / 'pbench' / f'{arm}.json').read_text()) for arm in ('humming', 'marlin')]
    runs.append(json.loads((M.HERE / 'data' / 'main_smoke' / 'chunk_bench_A2p2d_base_p16.json').read_text()))
    rows = [('冷启动 16K', lambda b: b['cold']['16384']['median_s']),
            ('冷启动 64K', lambda b: b['cold']['65536']['median_s']),
            ('冷启动 128K', lambda b: b['cold']['131072']['median_s']),
            ('64K 前缀命中 + 6,000 新 token', lambda b: b['warm_prefix']['median_s'])]
    out = []
    for name, f in rows:
        hum, mar, ref = (f(b) for b in runs)
        out.append(f'<tr><td>{name}</td><td>{M.fmt(hum, 2)} s</td><td>{M.fmt(mar, 2)} s</td>'
                   f'<td>{mar / hum:.2f}×</td><td>{M.fmt(ref, 2)} s</td></tr>')
    return ''.join(out)


def hs_little_rows():
    out = []
    for name, layout, case in HS_LITTLE:
        r = M._load1(M.DATA / f'summary_{case}.json')
        w, d = r['send_window'], M.insts(r, 'd')
        rate = _phase(d, 'finished') / w['seconds']
        dec = _phase(d, 'request_decode_time')
        run = M.mean(r, 'd', lambda x: x['running']['mean'])
        kv = M.mean(r, 'd', lambda x: x['kv_usage']['mean'])
        out.append(
            f'<tr><td>{name}</td><td>{layout}</td><td>{M.fmt(rate, 2)}</td><td>{M.fmt(dec)} s</td>'
            f'<td>{M.fmt(rate * dec)} / {M.fmt(run)}</td><td>{100 * kv:.0f}%</td><td>{100 * kv / run:.2f}%</td>'
            f'<td>{M.fmt(sum(x["deferred_wait"]["mean"] for x in d) / len(d))} / '
            f'{M.fmt(sum(x["capacity_wait"]["mean"] for x in d) / len(d))}</td>'
            f'<td>{M.fmt(sum(x["preemptions"] for x in d), 0)}</td></tr>')
    return ''.join(out)


def hs_regime_rows():
    """D before / after the p320 HiSparse D crosses its KV watermark (scripts12n/hs_timeline_12n.py)."""
    out = []
    for case, lv, hs, a, b in HS_REGIME:
        tl = json.loads((M.DATA / f'hstl_{case}.json').read_text())
        rows = [x for x in tl['bins'] if a <= x['min'] < b]
        nd, sec = len(tl['decode']), sum(x['seconds'] for x in rows)
        tot = {k: sum(x[k] for x in rows) for k in ('hit', 'miss', 'h2d_bytes', 'gen', 'preempt')}
        g = {k: sum(x[k] for x in rows) / len(rows) for k in ('run', 'kv', 'cap', 'pending')}
        run, gen = g['run'] / nd, tot['gen'] / sec / nd
        hs_cells = (f'<td>{M.fmt(g["pending"])}</td><td>{100 * tot["hit"] / (tot["hit"] + tot["miss"]):.1f}%</td>'
                    f'<td>{M.fmt(tot["h2d_bytes"] / sec / 1e9)}</td><td>{M.fmt(tot["h2d_bytes"] / tot["gen"] / 1e6)}</td>'
                    if hs else '<td>—</td>' * 4)
        cls = ' class="hl"' if hs else ''
        out.append(
            f'<tr{cls}><td>PR·TP8 5P3D NIXL{" + HiSparse" if hs else ""}</td><td>{lv}</td>'
            f'<td>第 {a}–{b} 分钟</td><td>{M.fmt(run)}</td><td>{100 * g["kv"] / nd:.0f}%</td>'
            f'<td>{M.fmt(g["cap"])}</td>{hs_cells}<td>{M.fmt(1000 * run / gen)}</td>'
            f'<td><b>{M.fmt(gen, 0)}</b></td><td>{M.fmt(tot["preempt"], 0)}</td></tr>')
    return ''.join(out)


def inst_tables(summ):
    blocks = []
    for key, (label, name, _long, color, gpus) in LAYOUTS.items():
        for lv in LEVELS:
            one = {key: (label, name, f'{name}（{group(key, lv)}：{DESC[key]}）', color, gpus)}
            blocks.append(M.inst_tables(summ, one, [lv]))
    return ''.join(blocks)


def main():
    summ, bn, spread = load()
    cdata = M.chart_data(summ, bn, series=LAYOUTS, refs={}, levels=LEVELS)
    for layout in cdata['LAYOUTS']:
        (layout['group'], layout['mode'], layout['ratio'], layout['tag'],
         layout['tree'], layout['hs'], layout['pmoe']) = EXTRA[layout['key']]
    cdata['CMP_START'] = [['E8mb', 256], ['H8mb', 256]]
    bdata, meta = M.bn_data(bn, LAYOUTS, LEVELS, offset=SKIP_MIN)
    meta['view'] = [SKIP_MIN, SKIP_MIN + 30]
    meta['start'] = ['cfg_A8mb', 256]
    meta['cmpStart'] = [['cfg_E8mb', 256], ['cfg_H8mb', 256]]
    body = (PARTS / 'body.html').read_text(encoding='utf-8')
    body = (body.replace('{{concl_rows}}', concl_rows(summ))
            .replace('{{burst_rows}}', burst_rows(summ, bn)).replace('{{burst_rank_rows}}', rank_rows(summ, spread))
            .replace('{{burst_repro_rows}}', M.burst_repro_rows())
            .replace('{{steptime_rows}}', steptime_rows())
            .replace('{{smoke_rows}}', M.smoke_rows(SMOKE_SPECS) + smoke_check_row(*SMOKE_CHECK))
            .replace('{{inst_tables}}', inst_tables(summ))
            .replace('{{hs_onoff_rows}}', hs_onoff_rows(summ))
            .replace('{{hs_split_rows}}', hs_split_rows()).replace('{{hs_pbench_rows}}', hs_pbench_rows())
            .replace('{{hs_little_rows}}', hs_little_rows()).replace('{{hs_regime_rows}}', hs_regime_rows()))
    assert '{{' not in body, 'unfilled placeholder in body.html'
    shared = M.PARTS
    page = (
        '<!DOCTYPE html>\n<html lang="zh-CN"><head><meta charset="utf-8">\n'
        '<title>AgentX 256K：DSv4 Pro 8 节点 64 卡 · MTP + Humming D 四布局 · burst 起步 p128–p384</title>\n'
        f'<style>{(shared / "style.css").read_text()}\n{(shared / "extra.css").read_text()}</style></head><body>\n'
        f'{body}\n'
        f'<script>window.DATA = {json.dumps(cdata, ensure_ascii=False)};\n'
        f'{(shared / "charts_lib.js").read_text()}\n{(PARTS / "charts.js").read_text()}</script>\n'
        f'<script>window.BN = {json.dumps(bdata, ensure_ascii=False)};\nwindow.BN_META = {json.dumps(meta, ensure_ascii=False)};\n'
        f'{(shared / "bn.js").read_text()}\n{(shared / "cmp.js").read_text()}\n{(shared / "cmp_tl.js").read_text()}</script>\n'
        '</body></html>\n')
    out = HERE / 'report_agentx_64card_burst_detail.html'
    out.write_text(page, encoding='utf-8')
    print('wrote', out, len(page), 'cases', len(summ))


if __name__ == '__main__':
    main()
