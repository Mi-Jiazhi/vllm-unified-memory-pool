#!/usr/bin/env python3
"""Render report_agentx_64card_hisparse_humming_detail.html:
Standalone detailed performance report for the PR #53592 experiments using
Humming MoE as the Prefill backend (NIXL / NIXL + HiSparse across 4P4D / 5P3D
at p128 / p256 / p320 / p384, plus the same-tree Mooncake p256 control),
excluding P-Marlin and native cc1d020 series, and adding full GPU Hot Buffer
sizing and Miss Rate metrics across tables, charts, timelines, and per-instance details.
"""

import html
import json
from pathlib import Path

import build_main_detail as M
import hs_table

HERE = M.HERE
PARTS = HERE / 'report_hisparse_humming_detail'
SHARED = M.PARTS
LEVELS = [128, 256, 320, 384]
SKIP_MIN = 15

# Per-request DSv4-Pro GPU Hot Buffer constants (MTP k=2, index_topk=1024, 30 C4 layers, block_size=256)
HOT_ROWS_PER_REQ = 4096
C4_LAYERS = 30
ROW_BYTES = 584
GPU_PAGE_BYTES = 37440  # 64 rows * 584 = 37,376 B aligned to 576 B -> 37,440 B
HOT_BLOCKS_PER_GROUP = 64  # 4096 / 64 rows per block
HOT_GROUPS = 4  # 30 C4 layers split into 9 + 9 + 9 + 3
SHARED_BLOCK_BYTES = 336960  # 9 * 37,440 B
SHARED_POOL_GIB = 23.21
HOT_EFF_MIB_PER_REQ = C4_LAYERS * HOT_BLOCKS_PER_GROUP * GPU_PAGE_BYTES / (1024 ** 2)  # 68.55 MiB
HOT_QUOTA_MIB_PER_REQ = HOT_GROUPS * HOT_BLOCKS_PER_GROUP * SHARED_BLOCK_BYTES / (1024 ** 2)  # 82.27 MiB

DESC = {
    'A8x': 'P₀–P₃、D₀–D₃ 各占一台，TP8 / EP8，P 用 Humming，NIXL 拉取',
    'A8xh': '同上，D 加 HiSparseConnector（256 GiB 主机池，4,096 行热缓冲）',
    'B8x': 'P₀–P₄、D₀–D₂ 各占一台，TP8 / EP8，P 用 Humming，NIXL 拉取',
    'B8xh': '同上，D 加 HiSparseConnector（256 GiB 主机池，4,096 行热缓冲）',
    'A8mc': 'P₀–P₃、D₀–D₃ 各占一台，TP8 / EP8，P 用 Humming，Mooncake 推送对照',
}

LAYOUTS = {key: (label, name, f'{name}（{DESC[key]}）', color, 64) for key, label, name, color in (
    ('A8x', 'A8m_4p4d_nx_b', 'PR·TP8 4P4D NIXL', '#5b8ff9'),
    ('A8xh', 'A8m_4p4d_hs_b', 'PR·TP8 4P4D NIXL + HiSparse', '#0b2f8a'),
    ('B8x', 'B8m_5p3d_nx_b', 'PR·TP8 5P3D NIXL', '#5ad8a6'),
    ('B8xh', 'B8m_5p3d_hs_b', 'PR·TP8 5P3D NIXL + HiSparse', '#005c45'),
    ('A8mc', 'A8m_4p4d_mc_b', '对照：PR·TP8 4P4D Mooncake', '#8c8c8c'),
)}

CASE_LABEL = {('B8x', 128): 'B8m_5p3d_nx_b_r2'}
NIXL_SERIES = ('A8x', 'A8xh', 'B8x', 'B8xh')
EXTRA = {
    'A8x': ('组 S', 'TP8', '4P4D', 'NX·4P4D', 'nixl', False),
    'A8xh': ('组 S', 'TP8', '4P4D', 'HS·4P4D', 'nixl', True),
    'B8x': ('组 S', 'TP8', '5P3D', 'NX·5P3D', 'nixl', False),
    'B8xh': ('组 S', 'TP8', '5P3D', 'HS·5P3D', 'nixl', True),
    'A8mc': ('组 S', 'TP8', '4P4D', 'MC·4P4D', 'mooncake', False),
}

PAIRS = [('PR·TP8 NIXL', 'A8x', 'B8x'), ('PR·TP8 NIXL + HiSparse', 'A8xh', 'B8xh')]
HS_PAIRS = [('A8xh', 'A8x'), ('B8xh', 'B8x')]
REL = {five: (four, '比 4P4D') for _mode, four, five in PAIRS}
REL.update({on: (off, '比关') for on, off in HS_PAIRS})
STEP_BINS = ('1-10', '10-20', '20-30', '30-40', '40-50', '50-1000')

HS_REGIME = [
    ('B8m_5p3d_nx_b_p320', 'p320', False, 20, 26),
    ('B8m_5p3d_nx_b_p320', 'p320', False, 26, 30),
    ('B8m_5p3d_hs_b_p320', 'p320', True, 20, 26),
    ('B8m_5p3d_hs_b_p320', 'p320', True, 26, 30),
    ('B8m_5p3d_hs_b_p256', 'p256', True, 0, 30),
    ('B8m_5p3d_hs_b_p384', 'p384', True, 0, 30),
]

MC_SPLIT = [
    ('PR 树，Mooncake 推送（协议对照）', 'A8m_4p4d_mc_b_p256'),
    ('PR 树，NIXL 拉取（HiSparse 关）', 'A8m_4p4d_nx_b_p256'),
    ('PR 树，NIXL 拉取（HiSparse 开）', 'A8m_4p4d_hs_b_p256'),
]


def load():
    summ, bn = {}, {}
    for key, (label, *_rest) in LAYOUTS.items():
        for lv in LEVELS:
            path = M.DATA / f'summary_{CASE_LABEL.get((key, lv), label)}_p{lv}.json'
            if path.exists():
                summ[(key, lv)] = M._load1(path)
                bn[(key, lv)] = M._load1(path.with_name(path.name.replace('summary_', 'bn_')))
    return summ, bn


def _rel(a, b):
    return 100 * (M._thr(a) / M._thr(b) - 1)


def _hs_stats(r):
    ds = M.insts(r, 'd')
    hs = [x['hisparse'] for x in ds if x.get('hisparse')]
    if not hs:
        return None
    hits = sum(h['hits'] for h in hs)
    misses = sum(h['misses'] for h in hs)
    total = hits + misses
    miss_rate = (100 * misses / total) if total else None
    hit_rate = (100 * hits / total) if total else None
    d_run = M.mean(r, 'd', lambda x: x['running']['mean'])
    hot_eff_gib = d_run * HOT_EFF_MIB_PER_REQ / 1024
    hot_quota_gib = d_run * HOT_QUOTA_MIB_PER_REQ / 1024
    h2d_gbs = sum(h['h2d_gb_s'] for h in hs)
    h2d_gb = sum(h['h2d_gb'] for h in hs)
    num_d = len(ds)
    h2d_per_d = h2d_gbs / num_d
    h2d_per_gpu = h2d_per_d / 8
    host_mean = 100 * sum(h['host_usage']['mean'] for h in hs) / num_d
    host_max = 100 * max(h['host_usage']['max'] for h in hs)
    pend_mean = sum(h['pending_page_transfers']['mean'] for h in hs)
    pend_max = max(h['pending_page_transfers']['max'] for h in hs)
    return {
        'hits': hits,
        'misses': misses,
        'miss_rate': miss_rate,
        'hit_rate': hit_rate,
        'd_run': d_run,
        'hot_eff_gib': hot_eff_gib,
        'hot_quota_gib': hot_quota_gib,
        'h2d_gbs': h2d_gbs,
        'h2d_gb': h2d_gb,
        'h2d_per_d': h2d_per_d,
        'h2d_per_gpu': h2d_per_gpu,
        'host_mean': host_mean,
        'host_max': host_max,
        'pend_mean': pend_mean,
        'pend_max': pend_max,
        'num_d': num_d,
    }


def concl_rows(summ):
    thr = {k_lv: M._thr(r) for k_lv, r in summ.items()}
    best = {lv: max(thr[(k, lv)] for k in NIXL_SERIES if (k, lv) in thr) for lv in LEVELS}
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
            return f'<span class="best">{v}</span>' if key in NIXL_SERIES and thr[(key, lv)] == best[lv] else v

        def miss_every(key=key):
            if not EXTRA[key][5]:
                return '—'
            return ' / '.join(
                f'{_hs_stats(summ[(key, lv)])["miss_rate"]:.2f}%' if (key, lv) in summ else '—'
                for lv in LEVELS
            )

        def hot_every(key=key):
            if not EXTRA[key][5]:
                return '—'
            return ' / '.join(
                f'{_hs_stats(summ[(key, lv)])["hot_eff_gib"]:.2f}' if (key, lv) in summ else '—'
                for lv in LEVELS
            )

        cls = ' class="hl"' if EXTRA[key][5] else ''
        out.append(
            f'<tr{cls}><td>{name}</td><td>组 S</td>{"".join(f"<td>{tok(lv)}</td>" for lv in LEVELS)}'
            f'<td>p{peak}</td>'
            f'<td>{every(lambda r: r["ttft_ms"]["mean"] / 1000)}</td><td>{every(lambda r: r["itl_ms"]["mean"])}</td>'
            f'<td>{every(lambda r: 100 * M.mean(r, "d", lambda x: x["kv_usage"]["mean"]), 0)}</td>'
            f'<td>{every(lambda r: sum(x["preemptions"] for x in M.insts(r, "d")), 0)}</td>'
            f'<td>{every(lambda r: r["send_window"]["prefill"]["waiting_sum"]["mean"], 0)}</td>'
            f'<td>{miss_every()}</td><td>{hot_every()}</td></tr>'
        )
    return ''.join(out)


def hotbuf_rows(summ):
    out = []
    for lv in LEVELS:
        for key in ('A8xh', 'B8xh'):
            r = summ.get((key, lv))
            if r is None:
                continue
            hs = _hs_stats(r)
            quota_pct = 100 * hs['hot_quota_gib'] / SHARED_POOL_GIB
            out.append(
                f'<tr class="hl"><td>{LAYOUTS[key][1]}</td><td>p{lv}</td><td>{hs["d_run"]:.1f}</td>'
                f'<td>{hs["hot_eff_gib"]:.2f} GiB</td><td>{hs["hot_quota_gib"]:.2f} GiB（{quota_pct:.1f}%）</td>'
                f'<td><b>{hs["miss_rate"]:.2f}%</b></td><td>{hs["hit_rate"]:.2f}%</td>'
                f'<td>{hs["hits"] / 1e12:.3f} T</td><td>{hs["misses"] / 1e9:.2f} B</td>'
                f'<td>{hs["h2d_gb"]:,.0f}</td>'
                f'<td>{hs["h2d_gbs"]:.1f} / {hs["h2d_per_d"]:.2f} / <b>{hs["h2d_per_gpu"]:.2f}</b></td>'
                f'<td>{hs["host_mean"]:.1f}% / {hs["host_max"]:.1f}%</td>'
                f'<td>{hs["pend_mean"]:.1f} / {hs["pend_max"]:.0f}</td></tr>'
            )
    return ''.join(out)


def hotbuf_per_d_rows(summ):
    out = []
    for lv in LEVELS:
        for key in ('A8xh', 'B8xh'):
            r = summ.get((key, lv))
            if r is None:
                continue
            for dname, x in sorted(r['send_window']['instances'].items()):
                if not dname.startswith('d'):
                    continue
                h = x['hisparse']
                hits, misses = h['hits'], h['misses']
                mr = 100 * misses / (hits + misses)
                hr = 100 * hits / (hits + misses)
                d_run = x['running']['mean']
                eff_gib = d_run * HOT_EFF_MIB_PER_REQ / 1024
                out.append(
                    f'<tr><td>{LAYOUTS[key][1]}</td><td>p{lv}</td><td>{dname}</td>'
                    f'<td>{d_run:.1f} / {x["running"]["max"]:.0f}</td>'
                    f'<td>{eff_gib:.2f}</td><td><b>{mr:.2f}%</b></td><td>{hr:.2f}%</td>'
                    f'<td>{hits / 1e12:.3f}</td><td>{misses / 1e9:.2f}</td>'
                    f'<td>{h["h2d_gb"]:,.0f} / {h["h2d_gb_s"]:.2f} · {h["h2d_gb_s"] / 8:.2f}</td>'
                    f'<td>{100 * h["host_usage"]["mean"]:.1f}% / {100 * h["host_usage"]["max"]:.1f}%</td>'
                    f'<td>{h["pending_page_transfers"]["mean"]:.2f} / {h["pending_page_transfers"]["max"]:.0f}</td></tr>'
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
            base = REL.get(key)
            rel = (f' <span class="small">（{base[1]} {_rel(r, summ[(base[0], lv)]):+.1f}%）</span>'
                   if base and (base[0], lv) in summ else '')
            win = sum(b['win5']) / len(b['win5'])
            dev = max(abs(x / win - 1) for x in b['win5'])
            hs = _hs_stats(r)
            miss_col = f'<b>{hs["miss_rate"]:.2f}%</b> / {hs["hit_rate"]:.2f}%' if hs else '—'
            hot_col = f'{hs["hot_eff_gib"]:.2f} / {hs["h2d_gbs"]:.1f}' if hs else '—'
            cls = ' class="hl"' if EXTRA[key][5] else ''
            out.append(
                f'<tr{cls}><td>{LAYOUTS[key][1]}</td><td>p{lv}</td>'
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
                f'<td>{M.fmt(r["lanes"]["warmup_seconds"], 0)}</td>'
                f'<td>{miss_col}</td><td>{hot_col}</td></tr>'
            )
    return ''.join(out)


def hs_onoff_rows(summ):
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
            hs = _hs_stats(b)
            out.append(
                f'<tr><td>{EXTRA[off][2]}</td><td>p{lv}</td>'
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
                f'<td><b>{hs["miss_rate"]:.2f}%</b> / {hs["hot_eff_gib"]:.2f} GiB</td>'
                f'<td>{hs["h2d_gbs"]:.1f} / {hs["h2d_per_gpu"]:.2f}</td></tr>'
            )
    return ''.join(out)


def rank_rows(summ):
    out = []
    for mode, four, five in PAIRS:
        for lv in LEVELS:
            b4, b5 = summ.get((four, lv)), summ.get((five, lv))
            if b4 is None or b5 is None:
                continue
            out.append(
                f'<tr><td>{mode}</td><td>p{lv}</td>'
                f'<td>{M.fmt(M._thr(b4))} → {M.fmt(M._thr(b5))}（<b>{_rel(b5, b4):+.1f}%</b>）</td>'
                f'<td>{M.fmt(b4["ttft_ms"]["mean"] / 1000)} → {M.fmt(b5["ttft_ms"]["mean"] / 1000)} s</td>'
                f'<td>{M.fmt(b4["itl_ms"]["mean"])} → {M.fmt(b5["itl_ms"]["mean"])} ms</td>'
                f'<td>{M.fmt(b4["send_window"]["prefill"]["waiting_sum"]["mean"])} → '
                f'{M.fmt(b5["send_window"]["prefill"]["waiting_sum"]["mean"])}</td>'
                f'<td>{M.fmt(100 * M.mean(b4, "d", lambda x: x["kv_usage"]["mean"]), 0)}% → '
                f'{M.fmt(100 * M.mean(b5, "d", lambda x: x["kv_usage"]["mean"]), 0)}%</td></tr>'
            )
    return ''.join(out)


def hs_regime_rows():
    out = []
    for case, lv, hs, a, b in HS_REGIME:
        tl = json.loads((M.DATA / f'hstl_{case}.json').read_text())
        rows = [x for x in tl['bins'] if a <= x['min'] < b]
        nd, sec = len(tl['decode']), sum(x['seconds'] for x in rows)
        tot = {k: sum(x[k] for x in rows) for k in ('hit', 'miss', 'h2d_bytes', 'gen', 'preempt')}
        g = {k: sum(x[k] for x in rows) / len(rows) for k in ('run', 'kv', 'cap', 'pending')}
        run, gen = g['run'] / nd, tot['gen'] / sec / nd
        if hs:
            total_hm = tot['hit'] + tot['miss']
            mr = 100 * tot['miss'] / total_hm if total_hm else 0.0
            hr = 100 * tot['hit'] / total_hm if total_hm else 0.0
            hs_cells = (
                f'<td>{M.fmt(g["pending"])}</td><td><b>{mr:.2f}%</b></td><td>{hr:.2f}%</td>'
                f'<td>{M.fmt(tot["h2d_bytes"] / sec / 1e9)}</td><td>{M.fmt(tot["h2d_bytes"] / tot["gen"] / 1e6, 2)}</td>'
            )
        else:
            hs_cells = '<td>—</td>' * 5
        cls = ' class="hl"' if hs else ''
        out.append(
            f'<tr{cls}><td>PR·TP8 5P3D NIXL{" + HiSparse" if hs else ""}</td><td>{lv}</td>'
            f'<td>第 {a}–{b} 分钟</td><td>{M.fmt(run)}</td><td>{100 * g["kv"] / nd:.0f}%</td>'
            f'<td>{M.fmt(g["cap"])}</td>{hs_cells}<td>{M.fmt(1000 * run / gen)}</td>'
            f'<td><b>{M.fmt(gen, 0)}</b></td><td>{M.fmt(tot["preempt"], 0)}</td></tr>'
        )
    return ''.join(out)


def _phase(d, key):
    return sum(x['phase_mean_s'].get(key) or 0 for x in d) / len(d)


def mc_split_rows():
    out = []
    for name, case in MC_SPLIT:
        r = M._load1(M.DATA / f'summary_{case}.json')
        w, d, p = r['send_window'], M.insts(r, 'd'), M.insts(r, 'p')
        sec = w['seconds']
        out.append(
            f'<tr><td>{name}</td><td><b>{M.fmt(M._thr(r))}</b></td>'
            f'<td>{M.fmt(r["profile_requests"] / sec, 2)}</td>'
            f'<td>{M.fmt(r["ttft_ms"]["mean"] / 1000)} s / {M.fmt(r["itl_ms"]["mean"])} ms</td>'
            f'<td>{M.fmt(M.mean(r, "d", lambda x: x["running"]["mean"]))}</td>'
            f'<td>{M.fmt(100 * M.mean(r, "d", lambda x: x["kv_usage"]["mean"]), 0)}%</td>'
            f'<td>{M.fmt(sum(x["deferred_wait"]["mean"] for x in d))} / {M.fmt(sum(x["capacity_wait"]["mean"] for x in d))}</td>'
            f'<td>{M.fmt(sum(x["preemptions"] for x in d), 0)}</td><td>{M.fmt(_phase(d, "request_queue_time"))} s</td>'
            f'<td>{M.fmt(_phase(p, "request_prefill_time"), 2)} s</td>'
            f'<td>{M.fmt(r["profile_requests"] / sec / len(p), 2)}</td><td>{M.fmt(M._accept_len(r), 2)}</td></tr>'
        )
    return ''.join(out)


def steptime_rows():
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
                for b in STEP_BINS
            )
            cls = ' class="hl"' if EXTRA[key][5] else ''
            out.append(f'<tr{cls}><td>{name}</td><td>p{lv}</td>{cells}</tr>')
    return ''.join(out)


def smoke_rows():
    pb = json.loads((HERE / 'data' / 'pbench' / 'humming.json').read_text())
    c16 = pb['cold']['16384']['median_s']
    c64 = pb['cold']['65536']['median_s']
    c128 = pb['cold']['131072']['median_s']
    warm = pb['warm_prefix']['median_s']
    pbench_cells = f'<td>{c16:.2f} / {c64:.2f} / {c128:.2f} s</td><td>{warm:.2f} s</td>'
    rows = [
        ('PR·TP8 4P4D NIXL + HiSparse（<code>on3_S</code>，16 并发 180 s）', '通过（4 个 P 各一遍）', '21,760 / 21,900',
         '104.8 / 105.1', '16.59 / 23.21（+255.8 主机）', '399,271', '7.63x（稳态 7.67x）', pbench_cells,
         '453.2', '8.93 s / 7.9 ms', '命中 93.7–95.5%（Miss 4.5–6.3%，180 s 内 0 失败）'),
        ('PR·TP8 4P4D NIXL 关（<code>off_S</code>，<code>16:0</code> 只检查）', '通过（4 个 P 各一遍）', '21,760 / 21,900',
         '104.8 / 105.1', '16.59 / 23.74', '399,271', '5.77x（1,512,012 token）', pbench_cells,
         '—', '—', '—'),
        ('对照：PR·TP8 4P4D Mooncake（<code>mc2_S</code>，<code>16:0</code>，无扩展 KV）', '通过（4 个 P 各一遍）', '通过',
         '—', '16.59 / 21.10', '422,029', '5.81x（1,523,796 token）', '—',
         '—', '—', '—'),
    ]
    return ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)


def hstl_data():
    titles = {
        'B8m_5p3d_hs_b_p256': 'PR·TP8 5P3D NIXL + HiSparse · p256',
        'B8m_5p3d_hs_b_p320': 'PR·TP8 5P3D NIXL + HiSparse · p320（第 41 min 越过 90% 水位）',
        'B8m_5p3d_hs_b_p384': 'PR·TP8 5P3D NIXL + HiSparse · p384',
        'B8m_5p3d_nx_b_p320': 'PR·TP8 5P3D NIXL 关 · p320（无 HiSparse 对照）',
    }
    out = []
    for case, title in titles.items():
        tl = json.loads((M.DATA / f'hstl_{case}.json').read_text())
        nd = len(tl['decode'])
        bins = []
        for x in tl['bins']:
            sec = max(x['seconds'], 1e-6)
            hm = x['hit'] + x['miss']
            miss_pct = (100 * x['miss'] / hm) if hm > 0 else None
            bins.append({
                'min': x['min'],
                'kv': round(100 * x['kv'] / nd, 2),
                'run': round(x['run'] / nd, 2),
                'miss': round(miss_pct, 3) if miss_pct is not None else None,
                'pending': round(x['pending'], 2),
                'h2d_gbs': round(x['h2d_bytes'] / sec / 1e9, 2),
                'gen_d': round(x['gen'] / sec / nd, 1),
            })
        out.append({'case': case, 'title': title, 'bins': bins})
    return out


def inst_tables(summ):
    blocks = []
    for key, (label, name, long, *_rest) in LAYOUTS.items():
        for lv in LEVELS:
            r = summ.get((key, lv))
            if r is None:
                continue
            w = r['send_window']
            trs = []
            for iname, x in w['instances'].items():
                inst = next(i for i in r['instances'] if i['name'] == iname)
                st = r['startup'][iname]
                ph = x['phase_mean_s']
                rates = w['engine_rates'].get(iname, {})
                src = x.get('prompt_tokens_by_source') or {}
                ops = x.get('store_ops')
                role = 'P' if inst['role'] == 'prefill' else 'D'
                hs = x.get('hisparse')
                if hs:
                    hm = hs['hits'] + hs['misses']
                    mr = f'{100 * hs["misses"] / hm:.2f}%' if hm else '—'
                    eff = x['running']['mean'] * HOT_EFF_MIB_PER_REQ / 1024
                    hs_td = (
                        f'<td>{eff:.2f} GiB · <b>{mr}</b> · {hs["h2d_gb_s"]:.2f} GB/s ({hs["h2d_gb"]:,.0f} GB) · '
                        f'主机 {100 * hs["host_usage"]["mean"]:.1f}%/{100 * hs["host_usage"]["max"]:.1f}% · '
                        f'pend {hs["pending_page_transfers"]["mean"]:.1f}/{hs["pending_page_transfers"]["max"]:.0f}</td>'
                    )
                else:
                    hs_td = '<td>—</td>'
                trs.append(
                    f'<tr><td>{iname}</td><td>{role} TP{inst["tp"]}×PP{inst.get("pp") or len(inst["hosts"])}</td>'
                    f'<td>{" + ".join(h.split(".", 2)[2] for h in inst["hosts"])} · GPU {inst["gpus"]}</td>'
                    f'<td>{M.fmt(min(st["kv_tokens"]) / 1e6, 2) + "M" if st["kv_tokens"] else "—"}</td>'
                    f'<td>{M.fmt(x["running"].get("mean"))} / {M.fmt(x["running"].get("max"), 0)}</td>'
                    f'<td>{M.fmt(x["capacity_wait"].get("mean"))} / {M.fmt(x["deferred_wait"].get("mean"))}</td>'
                    f'<td>{M.fmt(100 * (x["kv_usage"].get("mean") or 0), 0)}% / {M.fmt(100 * (x["kv_usage"].get("max") or 0), 0)}%</td>'
                    f'<td>{M.fmt(x["gpu_util"].get("mean"), 0)}%</td><td>{M.fmt(x["preemptions"], 0)}</td>'
                    f'<td>{M.fmt(ph["request_queue_time"])}</td><td>{M.fmt(ph["request_prefill_time"])}</td>'
                    f'<td>{M.fmt(ph["request_decode_time"])}</td><td>{M.fmt(ph["finished"], 0)}</td>'
                    f'<td>{M.fmt(rates.get("computed_prompt_tok_s"), 0)}</td><td>{M.fmt(rates.get("generated_tok_s"), 0)}</td>'
                    f'<td>{M.fmt(src.get("external_kv_transfer", 0) / 1e6, 1)}M</td>'
                    f'<td>{M.fmt(M.store_op(ops, "load_get", "total"), 0)} / {M.fmt(M.store_op(ops, "load_get", "bytes_total") / 1e9, 0)}</td>'
                    f'{hs_td}</tr>'
                )
            route = {
                k: ' / '.join(
                    f'{"PD"[k == "by_decode"]}{"₀₁₂₃₄₅₆₇₈₉"[int(i)]} {r["routing"][k][i]:,}'
                    for i in sorted(r['routing'][k])
                )
                for k in ('by_prefill_send_window', 'sessions_by_prefill', 'by_decode')
            }
            mc = r['kv_transfer_log']['prefill'].get('MooncakeConnector', {})
            nixl = [x['nixl'] for n, x in w['instances'].items() if n.startswith('d') and x.get('nixl')]
            if mc or not nixl:
                handoff = f'P→D 交接 {M.fmt(mc.get("transfers", 0) / 8, 0)} 次请求、{M.fmt(mc.get("gb"), 0)} GB'
            else:
                handoff = (
                    f'P→D 交接（NIXL，统计段内）{M.fmt(sum(x["transfers"] for x in nixl), 0)} 次读取、'
                    f'{M.fmt(sum(x["gb"] for x in nixl), 0)} GB'
                )
            hw = w.get('handoff_wait', {})
            proxy_fail = r['kv_handoff'].get('proxy_prefill_failures', 0)
            fails = (
                sum(r['kv_handoff'].values()) - proxy_fail
                + mc.get('failed_transfers', 0) + mc.get('failed_recvs', 0)
            )
            blocks.append(
                f'<h3>{long} · p{lv}</h3><table><thead><tr><th>实例</th><th>并行</th><th>主机 · GPU</th><th>KV token</th>'
                f'<th>运行 均值/峰值</th><th>capacity / deferred</th><th>KV 均值/峰值</th><th>GPU</th><th>抢占</th>'
                f'<th>排队 s</th><th>prefill s</th><th>decode s</th><th>完成</th><th>新计算 tok/s</th><th>生成 tok/s</th>'
                f'<th>外部 KV token</th><th>store load 次 / GB</th>'
                f'<th>HiSparse（热缓冲 · Miss Rate · H2D · 主机池 · pend）</th></tr></thead>'
                f'<tbody>{"".join(trs)}</tbody></table>'
                f'<p class="small">路由：窗口内请求 {route["by_prefill_send_window"]}；会话 {route["sessions_by_prefill"]}；'
                f'全程请求 {route["by_decode"]}。{handoff}、失败 {M.fmt(fails, 0)}；'
                f'P 返回距收到 {M.fmt((hw.get("p_done_after_recv_s") or {}).get("mean"))} s、'
                f'D 首块距 P 返回 {M.fmt((hw.get("d_first_after_p_done_s") or {}).get("mean"), 2)} s（均值）。'
                f'store 峰值 {M.fmt(r["store"].get("peak_gb"), 0)} GB、{r["store"].get("final_keys", 0):,} 个 key。</p>'
            )
    return ''.join(blocks)


REPRO_FILES = [
    ('主机组与公共配置：scripts12n/common12n.env', HERE / 'scripts12n' / 'common12n.env'),
    ('P/D 实例启动器：scripts12n/start_main.sh', HERE / 'scripts12n' / 'start_main.sh'),
    ('Mooncake Store 启停脚本：scripts12n/store_12n.sh', HERE / 'scripts12n' / 'store_12n.sh'),
    ('两阶段 NIXL / Mooncake 代理：scripts12n/mc_proxy.py', HERE / 'scripts12n' / 'mc_proxy.py'),
    ('全生命周期压测编排：scripts12n/run_case_12n.py', HERE / 'scripts12n' / 'run_case_12n.py'),
    ('批次串行脚本：scripts12n/run_group.sh', HERE / 'scripts12n' / 'run_group.sh'),
    ('正式批启动入口：setup/launch_main_formal.sh', HERE / 'setup' / 'launch_main_formal.sh'),
    ('冒烟启动入口：setup/smoke8.sh', HERE / 'setup' / 'smoke8.sh'),
    ('冒烟三项检查脚本：scripts12n/smoke_3m.py', HERE / 'scripts12n' / 'smoke_3m.py'),
    ('P 端微基准启动器：setup/p_bench_hisparse.sh', HERE / 'setup' / 'p_bench_hisparse.sh'),
    ('P 端串行 prefill 测速：scripts12n/bench_prefill_chunk.py', HERE / 'scripts12n' / 'bench_prefill_chunk.py'),
    ('1 Hz 指标采样入口：scripts12n/kv_sampler_12n.py', HERE / 'scripts12n' / 'kv_sampler_12n.py'),
    ('1 Hz 指标基础库：scripts12n/kv_sampler.py', HERE / 'scripts12n' / 'kv_sampler.py'),
    ('单档聚合分析：scripts12n/analyze_12n.py', HERE / 'scripts12n' / 'analyze_12n.py'),
    ('分析基础库：scripts12n/analyze.py', HERE / 'scripts12n' / 'analyze.py'),
    ('Store 统计辅助库：scripts12n/store_report.py', HERE / 'scripts12n' / 'store_report.py'),
    ('瓶颈时间线提取：scripts12n/extract_bn_12n.py', HERE / 'scripts12n' / 'extract_bn_12n.py'),
    ('D 单轮验证耗时提取：scripts12n/step_time_12n.py', HERE / 'scripts12n' / 'step_time_12n.py'),
    ('HiSparse 30 s 演化提取：scripts12n/hs_timeline_12n.py', HERE / 'scripts12n' / 'hs_timeline_12n.py'),
    ('批量收集入口：setup/collect_main.sh', HERE / 'setup' / 'collect_main.sh'),
    ('PR #53592 源码补丁：pd_dsv4_run/hisparse_nixl_pd_fix.patch', HERE.parent / 'hisparse_nixl_pd_fix.patch'),
]


def repro_scripts():
    blocks = []
    for title, path in REPRO_FILES:
        text = path.read_text(encoding='utf-8')
        lines = text.count('\n') + (1 if text and not text.endswith('\n') else 0)
        blocks.append(
            f'<details class="codebox"><summary>{html.escape(title)} '
            f'<span class="small">（{lines} 行 · {len(text):,} B）</span></summary>'
            f'<pre class="mono">{html.escape(text)}</pre></details>'
        )
    return ''.join(blocks)


def chart_data(summ, bn):
    cdata = M.chart_data(summ, bn, series=LAYOUTS, refs={}, levels=LEVELS)
    for layout in cdata['LAYOUTS']:
        key = layout['key']
        rows = [summ.get((key, lv)) for lv in LEVELS]
        (layout['group'], layout['mode'], layout['ratio'], layout['tag'],
         layout['transport'], layout['hs']) = EXTRA[key]

        def per_hs(fn, rows=rows):
            out = []
            for r in rows:
                if r is None:
                    out.append(None)
                else:
                    hs = _hs_stats(r)
                    out.append(M.r1(fn(hs), 2) if hs else None)
            return out

        layout['drun'] = [M.r1(M.mean(r, 'd', lambda x: x['running']['mean']), 2) if r else None for r in rows]
        layout['missRate'] = per_hs(lambda h: h['miss_rate'])
        layout['hotBufGib'] = per_hs(lambda h: h['hot_eff_gib'])
        layout['hotQuotaGib'] = per_hs(lambda h: h['hot_quota_gib'])
        layout['h2dGbs'] = per_hs(lambda h: h['h2d_gbs'])
        layout['h2dPerGpuGbs'] = per_hs(lambda h: h['h2d_per_gpu'])
        layout['h2dGib'] = [M.r1(_hs_stats(r)['h2d_gb'], 0) if (r and _hs_stats(r)) else None for r in rows]
        layout['hostMean'] = per_hs(lambda h: h['host_mean'])
        layout['hostMax'] = per_hs(lambda h: h['host_max'])
        layout['pendMean'] = per_hs(lambda h: h['pend_mean'])
    cdata['CMP_START'] = [['B8x', 256], ['B8xh', 256]]
    return cdata


def main():
    summ, bn = load()
    cdata = chart_data(summ, bn)
    bdata, meta = M.bn_data(bn, LAYOUTS, LEVELS, offset=SKIP_MIN)
    meta['view'] = [SKIP_MIN, SKIP_MIN + 30]
    meta['start'] = ['cfg_B8xh', 256]
    meta['cmpStart'] = [['cfg_B8x', 256], ['cfg_B8xh', 256], ['cfg_B8x', 320], ['cfg_B8xh', 320]]

    body = (PARTS / 'body.html').read_text(encoding='utf-8')
    body = (
        body.replace('{{concl_rows}}', concl_rows(summ))
            .replace('{{hotbuf_rows}}', hotbuf_rows(summ))
            .replace('{{hotbuf_per_d_rows}}', hotbuf_per_d_rows(summ))
            .replace('{{burst_rows}}', burst_rows(summ, bn))
            .replace('{{hs_onoff_rows}}', hs_onoff_rows(summ))
            .replace('{{burst_rank_rows}}', rank_rows(summ))
            .replace('{{hs_regime_rows}}', hs_regime_rows())
            .replace('{{mc_split_rows}}', mc_split_rows())
            .replace('{{steptime_rows}}', steptime_rows())
            .replace('{{smoke_rows}}', smoke_rows())
            .replace('{{inst_tables}}', inst_tables(summ))
    )
    assert body.count('{{') == 1 and '{{repro_scripts}}' in body, 'unfilled placeholder in body.html'
    body = body.replace('{{repro_scripts}}', repro_scripts())

    repro_css = (
        '\ndetails.codebox { border: 1px solid #d9dee7; border-radius: 8px; margin: 6px 0; background: #fff; }\n'
        'details.codebox summary { cursor: pointer; padding: 7px 12px; font-size: 13px; font-weight: 600; color: #22304a; user-select: none; }\n'
        'details.codebox[open] summary { border-bottom: 1px solid #e4e7ec; background: #f6f8fb; border-radius: 8px 8px 0 0; }\n'
        'details.codebox pre.mono { margin: 0; border-radius: 0 0 8px 8px; max-height: 520px; overflow: auto; }\n'
    )
    page = (
        '<!DOCTYPE html>\n<html lang="zh-CN"><head><meta charset="utf-8">\n'
        '<title>AgentX 256K：DSv4 Pro 64 卡 · PR #53592（P Humming MoE + NIXL / HiSparse）实验报告</title>\n'
        f'<style>{(SHARED / "style.css").read_text()}\n{(SHARED / "extra.css").read_text()}{repro_css}</style></head><body>\n'
        f'{body}\n'
        f'<script>window.DATA = {json.dumps(cdata, ensure_ascii=False)};\n'
        f'window.HSTL = {json.dumps(hstl_data(), ensure_ascii=False)};\n'
        f'{(SHARED / "charts_lib.js").read_text()}\n{(PARTS / "charts.js").read_text()}\n'
        f'{(PARTS / "hstl_chart.js").read_text()}</script>\n'
        f'<script>window.BN = {json.dumps(bdata, ensure_ascii=False)};\n'
        f'window.BN_META = {json.dumps(meta, ensure_ascii=False)};\n'
        f'{(SHARED / "bn.js").read_text()}\n{(PARTS / "cmp.js").read_text()}\n'
        f'{(SHARED / "cmp_tl.js").read_text()}</script>\n'
        '</body></html>\n'
    )
    out = HERE / 'report_agentx_64card_hisparse_humming_detail.html'
    out.write_text(page, encoding='utf-8')
    print('wrote', out, len(page), 'cases', len(summ))


if __name__ == '__main__':
    main()
