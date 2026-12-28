#!/usr/bin/env python3
"""Render report_agentx_64card_pr53592_nixl_4p4d_p320_detail.html:
Standalone interactive visualization report modeled directly on
report_agentx_64card_burst_detail.html for the newly completed 64-card
`PR #53592 + NIXL 4P4D Baseline` p320 experiment (`pr53592_nixl_4p4d_base_p320`,
PP1xTP8, MAIN_EP=0, util=0.90, Runner V2, Humming W4A8, 1800s send window),
alongside reference series for rich multi-level trends, latency decompositions,
10-second bottleneck timelines, heatmaps, and per-instance breakdowns.
"""

import json
from pathlib import Path

import build_main_detail as M

HERE = M.HERE
PARTS = HERE / 'report_pr53592_4p4d_p320'
NEW_DATA = HERE / 'data' / 'pr53592_4p4d_p320_u90'
LEVELS = [128, 256, 320, 384]
STEP_BINS = ('1-10', '10-20', '20-30', '30-40', '40-50', '50-1000')

DESC = {
    'PR4D_u90': '本轮核心：P₀–P₃、D₀–D₃ 各占一台，PP1×TP8，MAIN_EP=0，P/D Humming W4A8，显存统一 0.90，NIXL 拉取（1800s 窗 skip 900s）',
    'PR4D_S': '前序组 S：P₀–P₃、D₀–D₃ 各占一台，TP8 / EP8，P/D Humming，D 显存 0.93，NIXL 拉取（2700s 窗 skip 900s）',
    'PR5P3D_S': '前序组 S：P₀–P₄、D₀–D₂ 各占一台，TP8 / EP8，P/D Humming，D 显存 0.93，NIXL 拉取（2700s 窗 skip 900s）',
    'E8u90': 'UKV 公平基线：四对主机跨机 PP2×TP4 4P4D，MAIN_EP=0，P/D Humming W4A8，显存统一 0.90，Mooncake 推送（1800s 窗 skip 900s）',
    'A8mb': '原生组 Q：TP8 / EP8 4P4D，P Marlin + D Humming，D 显存 0.93，Mooncake 推送（2700s 窗 skip 900s）',
}

# key -> (case label, short name, long name, color, GPUs)
LAYOUTS = {key: (label, name, f'{name}（{DESC[key]}）', color, 64) for key, label, name, color in (
    ('PR4D_u90', 'pr53592_nixl_4p4d_base', '★ PR·TP8 4P4D NIXL (u90, EP=0)', '#0f9d58'),
    ('PR4D_S', 'A8m_4p4d_nx_b', 'PR·TP8 4P4D NIXL (组S u93)', '#5b8ff9'),
    ('PR5P3D_S', 'B8m_5p3d_nx_b', 'PR·TP8 5P3D NIXL (组S u93)', '#00a884'),
    ('E8u90', 'E8m_u90_4p4d', 'PP2×TP4 4P4D Mooncake (u90)', '#ff5a00'),
    ('A8mb', 'A8m_4p4d_b', '原生 TP8 4P4D Mooncake (P-Marlin)', '#6b7280'),
)}

EXTRA = {
    'PR4D_u90': ('Group 2 (27.89)', 'TP8', '4P4D', 'PR4D·u90', 'pr', True),
    'PR4D_S': ('组 S', 'TP8', '4P4D', 'PR4D·S', 'pr', False),
    'PR5P3D_S': ('组 S', 'TP8', '5P3D', 'PR5P3D·S', 'pr', False),
    'E8u90': ('组 Y (u90)', 'PP2×TP4', '4P4D', 'PP4D·u90', 'native', False),
    'A8mb': ('组 Q', 'TP8', '4P4D', 'TP8·Q', 'native', False),
}

CASE_LABEL = {('PR5P3D_S', 128): 'B8m_5p3d_nx_b_r2'}


def load_series():
    """Load skip=900 steady-state summaries, bn, and steptime across all 5 comparison series."""
    summ, bn, st = {}, {}, {}

    # 1. Focal run: PR4D_u90 p320 (skip=900)
    summ[('PR4D_u90', 320)] = M._load1(NEW_DATA / 'summary_skip900.json')
    bn[('PR4D_u90', 320)] = M._load1(NEW_DATA / 'bn_skip900.json')
    st[('PR4D_u90', 320)] = M._load1(NEW_DATA / 'steptime_skip900.json')

    # 2. E8u90: p256, p320, p384 (skip=900)
    summ[('E8u90', 256)] = M._load1(NEW_DATA / 'e8u90_p256_summary_skip900.json')
    bn[('E8u90', 256)] = M._load1(NEW_DATA / 'e8u90_p256_bn_skip900.json')
    st[('E8u90', 256)] = M._load1(NEW_DATA / 'e8u90_p256_steptime_skip900.json')

    summ[('E8u90', 320)] = M._load1(NEW_DATA / 'e8u90_summary_skip900.json')
    bn[('E8u90', 320)] = M._load1(NEW_DATA / 'e8u90_bn_skip900.json')
    st[('E8u90', 320)] = M._load1(NEW_DATA / 'e8u90_steptime_skip900.json')

    summ[('E8u90', 384)] = M._load1(NEW_DATA / 'e8u90_p384_summary_skip900.json')
    bn[('E8u90', 384)] = M._load1(NEW_DATA / 'e8u90_p384_bn_skip900.json')
    st[('E8u90', 384)] = M._load1(NEW_DATA / 'e8u90_p384_steptime_skip900.json')

    # 3. Historical series from data/main_formal
    for key in ('PR4D_S', 'PR5P3D_S', 'A8mb'):
        label = LAYOUTS[key][0]
        for lv in LEVELS:
            stem = CASE_LABEL.get((key, lv), label)
            sp = M.DATA / f'summary_{stem}_p{lv}.json'
            if sp.exists():
                summ[(key, lv)] = M._load1(sp)
                bn[(key, lv)] = M._load1(M.DATA / f'bn_{stem}_p{lv}.json')
                stp = M.DATA / f'steptime_{stem}_p{lv}.json'
                if stp.exists():
                    st[(key, lv)] = M._load1(stp)
    return summ, bn, st


def concl_rows(summ):
    thr = {k_lv: r['send_window']['output_tok_s_est'] for k_lv, r in summ.items()}
    best = {lv: max(thr[(k, lv)] for k in LAYOUTS if (k, lv) in thr) for lv in LEVELS}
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
            return f'<span class="best">{v}</span>' if thr[(key, lv)] == best[lv] else v

        cls = ' class="hl"' if EXTRA[key][5] else ''
        out.append(
            f'<tr{cls}><td><b>{name}</b></td><td>{EXTRA[key][0]}</td>'
            f'{"".join(f"<td>{tok(lv)}</td>" for lv in LEVELS)}<td>p{peak}</td>'
            f'<td>{every(lambda r: r["ttft_ms"]["mean"] / 1000)}</td>'
            f'<td>{every(lambda r: r["itl_ms"]["mean"])}</td>'
            f'<td>{every(lambda r: 100 * M.mean(r, "d", lambda x: x["kv_usage"]["mean"]), 0)}</td>'
            f'<td>{every(lambda r: sum(x["preemptions"] for x in M.insts(r, "d")), 0)}</td>'
            f'<td>{every(lambda r: r["send_window"]["prefill"]["waiting_sum"]["mean"], 0)}</td></tr>'
        )
    return ''.join(out)


def window_rows():
    specs = [
        ('后半稳态窗口 [900, 1800)s（主对标口径）', 900, True),
        ('稳态发压窗口 [300, 1800)s', 300, False),
        ('全发送窗口 [0, 1800)s', 0, False),
    ]
    out = []
    for label, skip, hl in specs:
        r = M._load1(NEW_DATA / f'summary_skip{skip}.json')
        b = M._load1(NEW_DATA / f'bn_skip{skip}.json')
        w = r['send_window']
        ps, ds = M.insts(r, 'p'), M.insts(r, 'd')
        sec = w['seconds']
        ttft, itl, lat = r['ttft_ms'], r['itl_ms'], r['latency_ms']
        p_run = sum(x['running']['mean'] for x in ps)
        p_wait = w['prefill']['waiting_sum']['mean']
        p_gpu = M.mean(r, 'p', lambda x: x['gpu_util']['mean'])
        p_kv = 100 * M.mean(r, 'p', lambda x: x['kv_usage']['mean'])
        p_comp = w['prefill_computed_tok_s']
        store_hit = 100 * w['prefill']['prefill_tokens'].get('store_hits_ratio', 0.0)
        d_run_sum = sum(x['running']['mean'] for x in ds)
        d_gpu = M.mean(r, 'd', lambda x: x['gpu_util']['mean'])
        d_kv = 100 * M.mean(r, 'd', lambda x: x['kv_usage']['mean'])
        d_pre = sum(x['preemptions'] for x in ds)
        hwait = (w['handoff_wait'].get('d_first_after_p_done_s') or {}).get('mean')
        cls = ' class="hl"' if hl else ''
        out.append(
            f'<tr{cls}><td><b>{label}</b></td><td>{sec:.0f} s</td>'
            f'<td><b>{M.fmt(w["output_tok_s_est"])}</b></td>'
            f'<td>{M.fmt(w["prefilled_input_tok_s"], 0)}</td>'
            f'<td>{M.fmt(r["profile_requests"] / sec, 2)}</td>'
            f'<td>{r["profile_requests"]:,} / {r["lanes"]["profiling_cancelled"]} / {r["error_records"]}</td>'
            f'<td>{ttft["mean"]/1000:.2f} / {ttft["p50"]/1000:.2f} / {ttft["p90"]/1000:.2f}</td>'
            f'<td><b>{itl["mean"]:.1f}</b> / {itl["p50"]:.1f} / {itl["p90"]:.1f}</td>'
            f'<td>{lat["p99"]/1000:.1f}</td>'
            f'<td>{p_run:.1f} / {p_wait:.1f}</td>'
            f'<td>{p_gpu:.0f}% / {p_kv:.1f}%</td>'
            f'<td>{p_comp:,.0f} / {store_hit:.2f}%</td>'
            f'<td>{d_run_sum:.1f}（{d_run_sum/4:.2f}/D）</td>'
            f'<td>{d_gpu:.0f}% / <b>{d_kv:.1f}%</b></td>'
            f'<td><b>{d_pre:.0f}</b></td>'
            f'<td>{M.fmt(b["xfer_gib"], 0)} / {M.fmt(hwait, 2)}</td>'
            f'<td>{"/".join(f"{v:.1f}" for v in b["share"])}</td></tr>'
        )
    return ''.join(out)


def burst_rows(summ, bn):
    out = []
    for lv in LEVELS:
        for key in LAYOUTS:
            r, b = summ.get((key, lv)), bn.get((key, lv))
            if r is None:
                continue
            w, d = r['send_window'], M.insts(r, 'd')
            win = sum(b['win5']) / len(b['win5'])
            dev = max(abs(x / win - 1) for x in b['win5']) if win else 0.0
            cls = ' class="hl"' if key == 'PR4D_u90' else ''
            out.append(
                f'<tr{cls}><td>{LAYOUTS[key][1]}</td><td>p{lv}</td><td>{EXTRA[key][0]}</td>'
                f'<td><b>{M.fmt(w["output_tok_s_est"])}</b></td>'
                f'<td>{M.fmt(r["profile_requests"] / w["seconds"], 2)}</td>'
                f'<td>{M.fmt(r["ttft_ms"]["mean"] / 1000)} s / {M.fmt(r["itl_ms"]["mean"])} ms</td>'
                f'<td>{M.fmt(w["client_inflight"]["mean"], 0)}</td>'
                f'<td>{r["profile_requests"]:,} / {r["lanes"]["profiling_cancelled"]} / {r["error_records"]}</td>'
                f'<td>{M.fmt(M.mean(r, "d", lambda x: x["running"]["mean"]))}</td>'
                f'<td>{M.fmt(100 * M.mean(r, "d", lambda x: x["kv_usage"]["mean"]), 0)}%</td>'
                f'<td>{M.fmt(sum(x["capacity_wait"]["mean"] for x in d))} / '
                f'{M.fmt(sum(x["deferred_wait"]["mean"] for x in d))}</td>'
                f'<td>{M.fmt(sum(x["preemptions"] for x in d), 0)}</td>'
                f'<td>{M.fmt(M._accept_len(r), 2)}</td>'
                f'<td>{M.fmt(w["prefill"]["waiting_sum"]["mean"])}</td>'
                f'<td>{M.fmt(M.mean(r, "p", lambda x: x["gpu_util"]["mean"]), 0)}%</td>'
                f'<td>{"/".join(f"{v:.0f}" for v in (M._prefix_split(r) or []))}</td>'
                f'<td>{"/".join(f"{v:.0f}" for v in b["share"])}</td>'
                f'<td>{M.fmt(min(b["win5"]), 0)}–{M.fmt(max(b["win5"]), 0)}（{100 * dev:.1f}%）</td>'
                f'<td>{M.fmt(r["lanes"]["warmup_seconds"], 0)}</td></tr>'
            )
    return ''.join(out)


def p320_cmp_rows(summ):
    items = [
        ('PR4D_u90', 'PP1×TP8 (EP=0), P/D Humming', 'NIXL 拉取', '0.90 / 1.21M', '4P 满载封顶（P 排队 340 条），D 极度空闲零抢占', True),
        ('PR5P3D_S', 'PP1×TP8 (EP=8), P/D Humming', 'NIXL 拉取', '0.93 / 1.51M', '5P 提升供给 +23%，3D 接近显存上限（90% KV，259 次抢占）', False),
        ('E8u90', 'PP2×TP4 (EP=0), P/D Humming', 'Mooncake 推送', '0.90 / 4.20M', 'P 本地缓存大出货快，4D 提前预留撞死 98.9% 墙（391 次抢占）', False),
        ('A8mb', 'PP1×TP8 (EP=8), P Marlin / D Humming', 'Mooncake 推送', '0.93 / 2.51M', 'P Marlin 算力慢 + Mooncake 预留锁死 D 98% KV（455 次抢占）', False),
    ]
    out = []
    for key, arch, proto, dpool, note, hl in items:
        r = summ[(key, 320)]
        w, ps, ds = r['send_window'], M.insts(r, 'p'), M.insts(r, 'd')
        p_pref = sum((x['phase_mean_s']['request_prefill_time'] or 0) for x in ps) / len(ps)
        d_run = M.mean(r, 'd', lambda x: x['running']['mean'])
        d_kv = 100 * M.mean(r, 'd', lambda x: x['kv_usage']['mean'])
        d_pre = sum(x['preemptions'] for x in ds)
        cls = ' class="hl"' if hl else ''
        out.append(
            f'<tr{cls}><td><b>{LAYOUTS[key][1]}</b></td><td>{arch}</td><td>{proto}</td><td>{dpool}</td>'
            f'<td><b>{M.fmt(w["output_tok_s_est"])}</b></td>'
            f'<td>{r["ttft_ms"]["mean"]/1000:.1f} / {r["ttft_ms"]["p90"]/1000:.1f}</td>'
            f'<td><b>{r["itl_ms"]["mean"]:.1f}</b></td>'
            f'<td>{r["latency_ms"]["p99"]/1000:.1f}</td>'
            f'<td>{w["prefill"]["waiting_sum"]["mean"]:.1f} / {p_pref:.2f} s</td>'
            f'<td>{d_run:.1f} / {d_kv:.1f}%</td>'
            f'<td>{d_pre:.0f}</td><td style="text-align:left;white-space:normal">{note}</td></tr>'
        )
    return ''.join(out)


def steptime_rows(st):
    out = []
    # First: per-D rows of the focal PR4D_u90 p320 run
    focal = st[('PR4D_u90', 320)]
    for dname in ('d0', 'd1', 'd2', 'd3'):
        bins = focal['per_instance'].get(dname, {}) if 'per_instance' in focal else focal.get('by_instance', {}).get(dname, {})
        if bins:
            cells = ''.join(
                f'<td>{M.fmt(c["round_ms"], 0)} / {M.fmt(c["accept_len"], 2)} / <b>{M.fmt(c["token_ms"], 1)}</b> '
                f'<span class="small">({c["windows"]})</span></td>' if (c := bins.get(b)) else '<td>—</td>'
                for b in STEP_BINS
            )
            out.append(f'<tr class="hl"><td>★ PR·TP8 4P4D NIXL (u90, EP=0)</td><td>p320</td><td><b>{dname}</b></td>{cells}</tr>')
    # Pooled rows across all series & levels
    for key, (_label, name, *_rest) in LAYOUTS.items():
        for lv in LEVELS:
            if (key, lv) not in st:
                continue
            pooled = st[(key, lv)]['pooled']
            cells = ''.join(
                f'<td>{M.fmt(c["round_ms"], 0)} / {M.fmt(c["accept_len"], 2)} / <b>{M.fmt(c["token_ms"], 1)}</b> '
                f'<span class="small">({c["windows"]})</span></td>' if (c := pooled.get(b)) else '<td>—</td>'
                for b in STEP_BINS
            )
            cls = ' class="hl"' if key == 'PR4D_u90' else ''
            out.append(f'<tr{cls}><td>{name}</td><td>p{lv}</td><td>4D/3D 合并</td>{cells}</tr>')
    return ''.join(out)


def little_rows(summ):
    cases = [
        ('★ 本轮 PR·TP8 4P4D NIXL (u90, EP=0) · p320 [15–30m]', 'NIXL 拉取', summ[('PR4D_u90', 320)], '1.21M (u90)', True),
        ('PR·TP8 4P4D NIXL (组S, EP=8) · p256 [15–45m]', 'NIXL 拉取', summ[('PR4D_S', 256)], '1.51M (u93)', False),
        ('PR·TP8 5P3D NIXL (组S, EP=8) · p320 [15–45m]', 'NIXL 拉取', summ[('PR5P3D_S', 320)], '1.51M (u93)', False),
        ('PP2×TP4 4P4D Mooncake (u90, EP=0) · p320 [15–30m]', 'Mooncake 推送', summ[('E8u90', 320)], '4.20M (u90)', False),
        ('原生 TP8 4P4D Mooncake (P-Marlin) · p320 [15–45m]', 'Mooncake 推送', summ[('A8mb', 320)], '2.51M (u93)', False),
    ]
    out = []
    for title, proto, r, pool, hl in cases:
        w, ds = r['send_window'], M.insts(r, 'd')
        rate = (sum(x['phase_mean_s']['finished'] for x in ds) / len(ds)) / w['seconds']
        dec = sum((x['phase_mean_s']['request_decode_time'] or 0) for x in ds) / len(ds)
        run = M.mean(r, 'd', lambda x: x['running']['mean'])
        kv = 100 * M.mean(r, 'd', lambda x: x['kv_usage']['mean'])
        def_w = sum(x['deferred_wait']['mean'] for x in ds) / len(ds)
        cap_w = sum(x['capacity_wait']['mean'] for x in ds) / len(ds)
        pre = sum(x['preemptions'] for x in ds)
        cls = ' class="hl"' if hl else ''
        out.append(
            f'<tr{cls}><td><b>{title}</b></td><td>{proto}</td><td>{rate:.2f}</td><td>{dec:.1f} s</td>'
            f'<td><b>{rate * dec:.1f}</b> vs <b>{run:.1f}</b></td><td>{pool}</td><td>{kv:.1f}%</td>'
            f'<td>{kv / run:.2f}%</td><td>{def_w:.2f} / {cap_w:.2f}</td><td>{pre:.0f}</td></tr>'
        )
    return ''.join(out)


def build_bn_section(bn_steady):
    """Build BN timeline data featuring the full 0-30m timeline of the focal run first,
    plus steady-state and reference timelines for interactive comparison."""
    bn_map = {}
    bn_layouts = {
        'PR4D_full': ('pr53592_full', '★ PR·TP8 4P4D NIXL (u90) [0–30m 全窗]', '', '#0f9d58', 64),
        'PR4D_u90': ('pr53592_steady', '★ PR·TP8 4P4D NIXL (u90) [15–30m 稳态]', '', '#0b8043', 64),
        'E8u90_full': ('e8u90_full', 'PP2×TP4 4P4D Mooncake (u90) [0–30m 全窗]', '', '#ff5a00', 64),
        'E8u90': ('e8u90_steady', 'PP2×TP4 4P4D Mooncake (u90) [15–30m 稳态]', '', '#d9480f', 64),
        'PR4D_S': ('pr4d_s', 'PR·TP8 4P4D NIXL (组S u93) [15–45m]', '', '#5b8ff9', 64),
        'PR5P3D_S': ('pr5p3d_s', 'PR·TP8 5P3D NIXL (组S u93) [15–45m]', '', '#00a884', 64),
        'A8mb': ('a8mb_q', '原生 TP8 4P4D Mooncake (组Q) [15–45m]', '', '#6b7280', 64),
    }

    def shift_bn(c, off):
        if off == 0:
            return c
        out = dict(c)
        out['t0'] = round(c['t0'] + off, 3)
        out['t1'] = round(c['t1'] + off, 3)
        out['bands'] = [[round(b0 + off, 3), round(b1 + off, 3), k] for b0, b1, k in c['bands']]
        out['preempt_t'] = [round(t + off, 3) for t in c['preempt_t']]
        return out

    bn_map[('PR4D_full', 320)] = M._load1(NEW_DATA / 'bn_skip0.json')
    bn_map[('PR4D_u90', 320)] = shift_bn(bn_steady[('PR4D_u90', 320)], 15)
    bn_map[('E8u90_full', 320)] = M._load1(NEW_DATA / 'e8u90_bn_skip0.json')
    for lv in (256, 320, 384):
        bn_map[('E8u90', lv)] = shift_bn(bn_steady[('E8u90', lv)], 15)
    for key in ('PR4D_S', 'PR5P3D_S', 'A8mb'):
        for lv in LEVELS:
            if (key, lv) in bn_steady:
                bn_map[(key, lv)] = shift_bn(bn_steady[(key, lv)], 15)

    bdata, meta = M.bn_data(bn_map, bn_layouts, LEVELS, offset=0)
    # Fix heatmap text labels per actual case start minute
    meta['view'] = [0, 30]
    meta['start'] = ['cfg_PR4D_full', 320]
    meta['cmpStart'] = [['cfg_PR4D_full', 320], ['cfg_E8u90_full', 320]]
    return bdata, meta


def inst_tables_section(summ):
    blocks = []
    # 1. Focal run: show both [15-30m] steady-state and [0-30m] full-window per-instance tables
    r900 = summ[('PR4D_u90', 320)]
    r0 = M._load1(NEW_DATA / 'summary_skip0.json')
    blocks.append(M.inst_tables(
        {('PR4D_u90', 320): r900},
        {'PR4D_u90': ('', '', '★ 本轮核心：PR·TP8 4P4D NIXL（Group 2 27.89：u90, EP=0, Humming）· 后半稳态窗 [15–30 min]', '#0f9d58', 64)},
        [320],
    ))
    blocks.append(M.inst_tables(
        {('PR4D_full', 320): r0},
        {'PR4D_full': ('', '', '★ 本轮核心：PR·TP8 4P4D NIXL（Group 2 27.89：u90, EP=0, Humming）· 全发送窗 [0–30 min]', '#0f9d58', 64)},
        [320],
    ))
    # 2. Direct p320 counterparts for side-by-side inspection
    for key in ('PR5P3D_S', 'E8u90', 'A8mb'):
        one = {key: LAYOUTS[key]}
        blocks.append(M.inst_tables(summ, one, [320]))
    # 3. Same-tree 4P4D p128 / p256
    blocks.append(M.inst_tables(summ, {'PR4D_S': LAYOUTS['PR4D_S']}, [128, 256]))
    return ''.join(blocks)


def main():
    summ, bn, st = load_series()
    cdata = M.chart_data(summ, bn, series=LAYOUTS, refs={}, levels=LEVELS)
    for layout in cdata['LAYOUTS']:
        (layout['group'], layout['mode'], layout['ratio'], layout['tag'],
         layout['tree'], layout['focal']) = EXTRA[layout['key']]
    cdata['CMP_START'] = [['PR4D_u90', 320], ['E8u90', 320]]
    cdata['W5_FULL_P320'] = [
        {
            'key': 'PR4D_u90',
            'name': '★ PR·TP8 4P4D NIXL (u90, EP=0) p320',
            'color': '#0f9d58',
            'v': M._load1(NEW_DATA / 'bn_skip0.json')['win5'],
        },
        {
            'key': 'E8u90',
            'name': 'PP2×TP4 4P4D Mooncake (u90, EP=0) p320',
            'color': '#ff5a00',
            'v': M._load1(NEW_DATA / 'e8u90_bn_skip0.json')['win5'],
        },
    ]

    bdata, meta = build_bn_section(bn)

    body = (PARTS / 'body.html').read_text(encoding='utf-8')
    body = (body.replace('{{concl_rows}}', concl_rows(summ))
            .replace('{{window_rows}}', window_rows())
            .replace('{{burst_rows}}', burst_rows(summ, bn))
            .replace('{{p320_cmp_rows}}', p320_cmp_rows(summ))
            .replace('{{steptime_rows}}', steptime_rows(st))
            .replace('{{little_rows}}', little_rows(summ))
            .replace('{{inst_tables}}', inst_tables_section(summ)))
    assert '{{' not in body, 'unfilled placeholder in body.html'

    shared = M.PARTS
    bn_js = (shared / 'bn.js').read_text(encoding='utf-8').replace(
        'P→D 交接的 KV（MooncakeConnector，P 日志，GB / 10 s）',
        'P→D 交接的 KV（NIXL 拉取 / Mooncake 推送，GB / 10 s）',
    )
    page = (
        '<!DOCTYPE html>\n<html lang="zh-CN"><head><meta charset="utf-8">\n'
        '<title>AgentX 256K：DSv4 Pro 64 卡 · PR #53592 + NIXL 4P4D Baseline (p320, u90) 深度可视化报告</title>\n'
        f'<style>{(shared / "style.css").read_text()}\n{(shared / "extra.css").read_text()}</style></head><body>\n'
        f'{body}\n'
        f'<script>window.DATA = {json.dumps(cdata, ensure_ascii=False)};\n'
        f'{(shared / "charts_lib.js").read_text()}\n{(PARTS / "charts.js").read_text()}</script>\n'
        f'<script>window.BN = {json.dumps(bdata, ensure_ascii=False)};\nwindow.BN_META = {json.dumps(meta, ensure_ascii=False)};\n'
        f'{bn_js}\n{(shared / "cmp.js").read_text()}\n{(shared / "cmp_tl.js").read_text()}</script>\n'
        '</body></html>\n'
    )
    out = HERE / 'report_agentx_64card_pr53592_nixl_4p4d_p320_detail.html'
    out.write_text(page, encoding='utf-8')
    print('wrote', out, f'{len(page):,} bytes', 'cases', len(summ))


if __name__ == '__main__':
    main()
