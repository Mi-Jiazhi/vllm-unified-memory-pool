#!/usr/bin/env python3
"""Render report_agentx_12node_main_detail.html, the detailed report of the
4-node and 8-node main-baseline runs (PLAN_agentx_12node_main_baseline.md
§6.6-6.11) in the layout of report_agentx_pd_store_pro_layouts_xnode.html.

Inputs: data/main_formal/{summary,bn}_<case>.json (analyze_12n.py /
extract_bn_12n.py via setup/collect_main.sh), data/main{4,8}_smoke/ (smokes),
the reference numbers of report_agentx_pd_store_pro_layouts_xnode
(mooncake_ref/), page parts in report_main_detail/ (charts_lib.js / bn.js /
style.css from report_detail/, text in body.html, charts in charts.js);
the p384 stationarity check (steady.js): data/main_formal/steady_<case>.json
(steady_12n.py) and data/main_formal/skip900/ (the 30 min p384 cases with
--skip-seconds 900); the burst p256 / p384 round: data/main_formal/{summary,bn}_<label>_b_p<level>.json
(WINDOW_SKIP=900).
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS = HERE / 'report_main_detail'
DATA = HERE / 'data' / 'main_formal'
SMOKE = HERE / 'data' / 'main4_smoke'
SMOKE8 = HERE / 'data' / 'main8_smoke'
SMOKE_MTP = HERE / 'data' / 'mtp64_smoke'
SMOKE_BURST = HERE / 'data' / 'burst45_smoke'
# Unified KV PP2 x TP4 4P4D without MTP on group V's 8 hosts (scripts12n/ukv_import_12n.py).
UKV = HERE / 'data' / 'ukv64'
UKV_TAG = 'nomtp4p4d_p128_11072239'
# p384 only for the PP2 x TP4 MTP + Humming D pair (group U, 2026-11-07) and the burst round.
LEVELS = [128, 256, 384]
# key -> (case label, short name, long name, color, GPUs); missing levels are skipped.
LAYOUTS = {
    'T8X': ('A_base_fix4', 'TP8 2P2D', 'TP8 2P2D（+ #49675 + 队首阻塞修复）', '#4e79a7', 32),
    'P24': ('E_pp2tp4', 'PP2×TP4 2P2D', 'PP2×TP4 2P2D（+ #49675 + 队首阻塞修复）', '#59a14f', 32),
    'P2V': ('E_pp2tp4_v2', 'PP2×TP4 2P2D V2', 'PP2×TP4 2P2D（同上 + Model Runner V2）', '#f28e2b', 32),
    'T31': ('B_3p1d', 'TP8 3P1D', 'TP8 3P1D（3 × TP8 P + 1 × TP8 D，同 TP8 2P2D 代码）', '#76b7b2', 32),
    'H31': ('H_3p1d', '混合 3P1D V2',
            '混合 3P1D（PP2×TP4 P + D 同占两台，另两台各一个 TP8 P；V2 + #56033，store 按布局分命名空间）', '#b07aa1', 32),
    'A8': ('A8_4p4d', 'TP8 4P4D', 'TP8 4P4D（8 台 64 卡：4 × TP8 P + 4 × TP8 D，同 TP8 2P2D 代码，V1）', '#1b3a6b', 64),
    'B8': ('B8_5p3d', 'TP8 5P3D', 'TP8 5P3D（8 台 64 卡：5 × TP8 P + 3 × TP8 D，同 TP8 2P2D 代码，V1）', '#1f6f68', 64),
    'E8': ('E8_4p4d_v2', 'PP2×TP4 4P4D V2',
           'PP2×TP4 4P4D V2（8 台 64 卡：四对主机各一个 PP2×TP4 P 与 D，同 PP2×TP4 2P2D V2）', '#b34700', 64),
    'H8': ('H8_5p3d_v2', '混合 5P3D V2',
           '混合 5P3D V2（8 台 64 卡：三对 PP2×TP4 1P1D + 2 × TP8 P，同混合 3P1D）', '#6a2c70', 64),
    'A8m': ('A8m_4p4d', 'TP8 4P4D MTP',
            'TP8 4P4D · MTP + Humming D（D：MTP k=2 + Humming W4A8 indexed、chunk 2048；P：Marlin + MTP；V2）', '#6f9ad8', 64),
    'B8m': ('B8m_5p3d', 'TP8 5P3D MTP',
            'TP8 5P3D · MTP + Humming D（同上）', '#5bb8ae', 64),
    'E8m': ('E8m_4p4d', 'PP2×TP4 4P4D MTP',
            'PP2×TP4 4P4D · MTP + Humming D（同上，V2 + ⑫）', '#f59a5c', 64),
    'H8m': ('H8m_5p3d', 'PP2×TP4 5P3D MTP',
            'PP2×TP4 5P3D · MTP + Humming D（三对 PP2×TP4 1P1D + 2 × 单机 PP2×TP4 P；V2 + ⑫）', '#b57ab9', 64),
    # 3600 s window analyzed with --skip-seconds 1800, AIPerf --burst-phase-starts (2026-11-07/08).
    'H8m1h': ('H8m_5p3d_1h', 'PP2×TP4 5P3D MTP 1h burst（后 30 min）',
              'PP2×TP4 5P3D · MTP + Humming D · 1 h 窗口只统计第 30–60 分钟（AIPerf --burst-phase-starts：'
              '所有 lane 同时起步，负载点重于 spread 档，不与之直接比较）', '#4a1d52', 64),
    # Burst p256 / p384 round (PLAN_agentx_64card_burst_p256_p384.md, 2026-11-08): AIPerf
    # --burst-phase-starts, 2700 s window analyzed with --skip-seconds 900 (minutes 15-45).
    'A8mb': ('A8m_4p4d_b', 'TP8 4P4D MTP burst',
             'TP8 4P4D · MTP + Humming D · burst 起步（组 Q；2700 s 窗口只统计第 15–45 分钟，负载点重于 spread 档，不与之直接比较）',
             '#0057e7', 64),
    'B8mb': ('B8m_5p3d_b', 'TP8 5P3D MTP burst', 'TP8 5P3D · MTP + Humming D · burst 起步（同上，组 Q）', '#00a884', 64),
    'E8mb': ('E8m_4p4d_b', 'PP2×TP4 4P4D MTP burst', 'PP2×TP4 4P4D · MTP + Humming D · burst 起步（同上，组 R）', '#ff5a00', 64),
    'H8mb': ('H8m_5p3d_b', 'PP2×TP4 5P3D MTP burst', 'PP2×TP4 5P3D · MTP + Humming D · burst 起步（同上，组 R）', '#c2008a', 64),
}
# MTP + Humming D series -> the Marlin series of the previous 64-card round it replaces.
MTP_PAIRS = {'A8m': 'A8', 'B8m': 'B8', 'E8m': 'E8', 'H8m': 'H8'}
# Humming-only controls (p256 only): same as the MTP round without MTP on P and D.
CONTROLS = {
    'A8h': ('A8h_4p4d', 'TP8 4P4D Humming', 'TP8 4P4D · 只开 Humming 的 D（无 MTP，其余同 MTP 轮）', '#9db8e0', 64),
    'E8h': ('E8h_4p4d', 'PP2×TP4 4P4D Humming', 'PP2×TP4 4P4D · 只开 Humming 的 D（无 MTP，其余同 MTP 轮）', '#f7bf94', 64),
}
CONTROL_TRIPLES = [('A8', 'A8h', 'A8m'), ('E8', 'E8h', 'E8m')]
# Levels that were not rerun on the fix-4 tree; the run they fall back to must
# not have triggered fix 4 (TP8 p128: no deadlock, 0 stall evictions).
FALLBACK = {('T8X', 128): 'A_base_pr49675'}
# report_agentx_pd_store_pro_layouts_xnode.md §3 / §3.5 (window estimate, with grace,
# TTFT mean s, ITL ms, cancelled) at p128 / p256; vLLM bbc4ddeca, Model Runner V2.
REFS = {
    '1P1D': (16, [452, 450], [397.2, 421.0], [145.1, 362.9], [47.2, 45.1], [1, 10], '#b0b0b0'),
    '2P1D': (24, [518, 509], [446.3, 479.5], [106.5, 304.8], [54.0, 90.5], [3, 3], '#c9a878'),
    '1P2D': (24, [585, 552], [491.0, 513.1], [148.0, 351.2], [30.2, 30.2], [1, 2], '#8c8c8c'),
    'PP2 D': (24, [559, 515], [496.6, 485.2], [140.7, 350.8], [38.2, 34.7], [0, 3], '#a0a0c8'),
}
SERIES_META = [
    ('p_run', 'P 运行（各 P 之和）', '#1f77b4', False), ('p_wait', 'P 排队（各 P 之和）', '#d62728', False),
    ('p_gpu', 'P GPU %（各 P 平均）', '#2ca02c', False), ('d_gpu', 'D GPU %（各 D 平均）', '#1f77b4', False),
    ('d_run', 'D 运行', '#1f77b4', False),
    ('d_cap', 'D capacity（未被 D 接纳）', '#d62728', False), ('d_def', 'D deferred（已预留、等 KV）', '#ff7f0e', False),
    ('d_kv_avg', 'D KV 均值', '#1f77b4', False), ('d_kv_max', 'D KV 最大', '#1f77b4', True),
    ('p_kv', 'P KV（各 P 平均）', '#2ca02c', False),
    ('wait_d', 'P 已完成 prefill、在等 D（下界；本设计下不敏感）', '#d62728', False),
    ('p_stall_d', 'P 因 D 反压停摆（台）', '#1f77b4', False), ('p_store_idle', 'P 等 store 加载空转（台）', '#9467bd', False),
    ('d_gen', 'D 生成 tok/s', '#8c564b', False), ('d_xfer_gb', 'P→D 交接 GB / 10 s', '#17becf', False),
]
CLS = ['P 瓶颈', 'D 瓶颈', 'P、D 同受限', '负载节奏限制']


def fmt(v, n=1):
    return '—' if v is None else f'{v:,.{n}f}'


def r1(v, n=1):
    return None if v is None else round(v, n)


def weighted(insts, key):
    total = sum(i['phase_mean_s']['finished'] for i in insts)
    return sum((i['phase_mean_s'][key] or 0) * i['phase_mean_s']['finished'] for i in insts) / total if total else None


def load():
    summ, bn = {}, {}
    for key, (label, *_rest) in {**LAYOUTS, **CONTROLS}.items():
        for lv in LEVELS:
            path = DATA / f'summary_{FALLBACK.get((key, lv), label)}_p{lv}.json'
            if path.exists():
                summ[(key, lv)] = json.loads(path.read_text())[0]
                bn[(key, lv)] = json.loads(path.with_name(path.name.replace('summary_', 'bn_')).read_text())[0]
    return summ, bn


def insts(r, role):
    return [v for k, v in r['send_window']['instances'].items() if k.startswith(role[0])]


def mean(r, role, f):
    xs = insts(r, role)
    return sum(f(x) for x in xs) / len(xs)


def skipped(r):
    return bool((r.get('profiling_window') or {}).get('skip_s'))


def chart_data(summ, bn, series=None, refs=None, levels=LEVELS):
    # the Humming-only controls (p256 only) join the trend / comparison pool too
    series = {**LAYOUTS, **CONTROLS} if series is None else series
    refs = REFS if refs is None else refs
    layouts = []
    for key, (_label, name, long, color, gpus) in series.items():
        rows = [summ.get((key, lv)) for lv in levels]
        bns = [bn.get((key, lv)) for lv in levels]

        def per(f, rows=rows):
            return [f(r) if r else None for r in rows]

        layouts.append({
            'key': key, 'name': name, 'long': long, 'gpus': gpus, 'color': color,
            'skip': any(r and skipped(r) for r in rows),
            'thr': per(lambda r: r1(r['aiperf']['output_token_throughput'])),
            'thrWin': per(lambda r: r1(r['send_window']['output_tok_s_est'])),
            'perGpu': per(lambda r, gpus=gpus: r1(r['send_window']['output_tok_s_est'] / gpus, 2)),
            'ttft': per(lambda r: r1(r['ttft_ms']['mean'] / 1000)),
            'ttftP90': per(lambda r: r1(r['ttft_ms']['p90'] / 1000)),
            'itl': per(lambda r: r1(r['itl_ms']['mean'])),
            'pgpu': per(lambda r: r1(mean(r, 'p', lambda x: x['gpu_util']['mean']), 0)),
            'dgpu': per(lambda r: r1(mean(r, 'd', lambda x: x['gpu_util']['mean']), 0)),
            'dkv': per(lambda r: r1(100 * mean(r, 'd', lambda x: x['kv_usage']['mean']), 0)),
            'pkv': per(lambda r: r1(100 * mean(r, 'p', lambda x: x['kv_usage']['mean']), 0)),
            'dpre': per(lambda r: int(sum(x['preemptions'] for x in insts(r, 'd')))),
            # With a skipped head: requests sent inside the window (cancelled ones are not exported).
            'done': per(lambda r: r['profile_requests'] if skipped(r) else r['lanes']['profiling_completed']),
            'cancel': per(lambda r: r['lanes']['profiling_cancelled']),
            'errors': per(lambda r: r['error_records'] if skipped(r) else r['lanes']['profiling_errors']),
            'pcomp': per(lambda r: r1(r['send_window']['prefill_computed_tok_s'], 0)),
            'reuse': per(lambda r: r['send_window'].get('prefix_reuse_est')),
            'hwait': per(lambda r: r1((r['send_window']['handoff_wait'].get('d_first_after_p_done_s') or {}).get('mean'), 2)),
            'xfer': [c['xfer_gib'] if c else None for c in bns],
            'lat': per(lambda r: [r1(weighted(insts(r, 'p'), 'request_queue_time'), 2),
                                  r1(weighted(insts(r, 'p'), 'request_prefill_time'), 2),
                                  r1(weighted(insts(r, 'd'), 'request_queue_time'), 2),
                                  r1(weighted(insts(r, 'd'), 'request_decode_time'), 2)]),
            'win5': [c['win5'] if c else None for c in bns],
        })
    def pad(xs):  # the reference report has p128 / p256 only
        return list(xs) + [None] * (len(levels) - len(xs))

    for name, (gpus, win, thr, ttft, itl, cancel, color) in refs.items():
        layouts.append({
            'key': name, 'name': f'参考 {name}', 'gpus': gpus, 'color': color, 'ref': True,
            'thrWin': pad(win), 'thr': pad(thr), 'perGpu': pad([r1(v / gpus, 2) for v in win]), 'ttft': pad(ttft),
            'ttftP90': pad([]), 'itl': pad(itl), 'cancel': pad(cancel),
        })
    return {'LEVELS': levels, 'LAYOUTS': layouts}


def bn_data(bn, layouts=LAYOUTS, levels=LEVELS, offset=0):
    """offset (minutes) is added to every timeline time and heatmap label."""
    cases, summary, rows, z, text = [], [], [], [], []
    for key, (_label, name, *_rest) in layouts.items():
        for lv in levels:
            c = bn.get((key, lv))
            if c is None:
                continue
            cfg = f'cfg_{key}'
            cases.append({
                'cfg': cfg, 'level': lv, 't0': c['t0'] + offset, 't1': c['t1'] + offset,
                'bands': [[b0 + offset, b1 + offset, k] for b0, b1, k in c['bands']],
                'preempt_t': [t + offset for t in c['preempt_t']],
                'series': [{'key': k, 'name': n, 'color': col, 'dash': dash, 'v': c['series'][k]}
                           for k, n, col, dash in SERIES_META],
            })
            p, d, both, pace = c['share']
            summary.append({'cfg': cfg, 'level': lv, 'p': p, 'd': d, 'both': both, 'pace': pace})
            rows.append(f'{cfg} {lv}')
            heat = (c['heat'] + [3] * 15)[:15]
            z += heat
            text.append([f'{name} p{lv}<br>{offset + 2 * i}-{offset + 2 * i + 2} 分钟<br>{CLS[k]}'
                         for i, k in enumerate(heat)])
    num_p = {f'cfg_{key}': c['p_count'] for (key, _lv), c in bn.items()}
    meta = {'names': {f'cfg_{k}': v[1] for k, v in layouts.items()},
            'colors': {f'cfg_{k}': v[3] for k, v in layouts.items()},
            'gpus': {f'cfg_{k}': v[4] for k, v in layouts.items()},
            'order': [f'cfg_{k}' for k in layouts], 'numP': num_p,
            'start': [f'cfg_{next(iter(layouts))}', levels[0]]}
    return {'cases': cases, 'summary': summary,
            'heatmap': {'xlabels': [str(offset + 2 * i) for i in range(15)], 'rows': rows, 'z': z, 'text': text}}, meta


def store_op(ops, name, field):
    return sum(v.get(field, 0.0) for k, v in (ops or {}).items() if k.startswith(f'{name}:'))


def inst_tables(summ, layouts=LAYOUTS, levels=LEVELS):
    blocks = []
    for key, (_label, _name, long, *_rest) in layouts.items():
        for lv in levels:
            r = summ.get((key, lv))
            if r is None:
                continue
            w = r['send_window']
            trs = []
            for name, x in w['instances'].items():
                inst = next(i for i in r['instances'] if i['name'] == name)
                st = r['startup'][name]
                ph = x['phase_mean_s']
                rates = w['engine_rates'].get(name, {})
                src = x.get('prompt_tokens_by_source') or {}
                ops = x.get('store_ops')
                role = 'P' if inst['role'] == 'prefill' else 'D'
                trs.append(
                    f'<tr><td>{name}</td><td>{role} TP{inst["tp"]}×PP{inst.get("pp") or len(inst["hosts"])}</td>'
                    f'<td>{" + ".join(h.split(".", 2)[2] for h in inst["hosts"])} · GPU {inst["gpus"]}</td>'
                    f'<td>{fmt(min(st["kv_tokens"]) / 1e6, 2) + "M" if st["kv_tokens"] else "—"}</td>'
                    f'<td>{fmt(x["running"].get("mean"))} / {fmt(x["running"].get("max"), 0)}</td>'
                    f'<td>{fmt(x["capacity_wait"].get("mean"))} / {fmt(x["deferred_wait"].get("mean"))}</td>'
                    f'<td>{fmt(100 * (x["kv_usage"].get("mean") or 0), 0)}% / {fmt(100 * (x["kv_usage"].get("max") or 0), 0)}%</td>'
                    f'<td>{fmt(x["gpu_util"].get("mean"), 0)}%</td><td>{fmt(x["preemptions"], 0)}</td>'
                    f'<td>{fmt(ph["request_queue_time"])}</td><td>{fmt(ph["request_prefill_time"])}</td>'
                    f'<td>{fmt(ph["request_decode_time"])}</td><td>{fmt(ph["finished"], 0)}</td>'
                    f'<td>{fmt(rates.get("computed_prompt_tok_s"), 0)}</td><td>{fmt(rates.get("generated_tok_s"), 0)}</td>'
                    f'<td>{fmt(src.get("external_kv_transfer", 0) / 1e6, 1)}M</td>'
                    f'<td>{fmt(store_op(ops, "load_get", "total"), 0)} / {fmt(store_op(ops, "load_get", "bytes_total") / 1e9, 0)}</td></tr>')
            route = {k: ' / '.join(f'{"PD"[k == "by_decode"]}{"₀₁₂₃₄₅₆₇₈₉"[int(i)]} {r["routing"][k][i]:,}'
                                   for i in sorted(r['routing'][k]))
                     for k in ('by_prefill_send_window', 'sessions_by_prefill', 'by_decode')}
            mc = r['kv_transfer_log']['prefill'].get('MooncakeConnector', {})
            nixl = [x['nixl'] for n, x in w['instances'].items() if n.startswith('d') and x.get('nixl')]
            if mc or not nixl:
                handoff = f'P→D 交接 {fmt(mc.get("transfers", 0) / 8, 0)} 次请求、{fmt(mc.get("gb"), 0)} GB'
            else:
                handoff = (f'P→D 交接（NIXL，统计段内）{fmt(sum(x["transfers"] for x in nixl), 0)} 次读取、'
                           f'{fmt(sum(x["gb"] for x in nixl), 0)} GB')
            hw = w.get('handoff_wait', {})
            proxy_fail = r['kv_handoff'].get('proxy_prefill_failures', 0)
            fails = (sum(r['kv_handoff'].values()) - proxy_fail
                     + mc.get('failed_transfers', 0) + mc.get('failed_recvs', 0))
            teardown = f'（另有 {proxy_fail} 条 P 请求在收尾关停代理时被断开）' if proxy_fail else ''
            blocks.append(
                f'<h3>{long} · p{lv}</h3><table><thead><tr><th>实例</th><th>并行</th><th>主机 · GPU</th><th>KV token</th>'
                f'<th>运行 均值/峰值</th><th>capacity / deferred</th><th>KV 均值/峰值</th><th>GPU</th><th>抢占</th>'
                f'<th>排队 s</th><th>prefill s</th><th>decode s</th><th>完成</th><th>新计算 tok/s</th><th>生成 tok/s</th>'
                f'<th>外部 KV token</th><th>store load 次 / GB</th></tr></thead>'
                f'<tbody>{"".join(trs)}</tbody></table>'
                f'<p class="small">路由：窗口内请求 {route["by_prefill_send_window"]}；会话 {route["sessions_by_prefill"]}；'
                f'全程请求 {route["by_decode"]}。{handoff}、'
                f'失败 {fmt(fails, 0)}{teardown}；P 返回距收到 {fmt((hw.get("p_done_after_recv_s") or {}).get("mean"))} s、'
                f'D 首块距 P 返回 {fmt((hw.get("d_first_after_p_done_s") or {}).get("mean"), 2)} s（均值）。'
                f'store 峰值 {fmt(r["store"].get("peak_gb"), 0)} GB、{r["store"].get("final_keys", 0):,} 个 key。'
                f'外部 KV token 在 P 上为 store 命中、在 D 上为 P→D 交接 + store 重载。</p>')
    return ''.join(blocks)


def _accept_len(r):
    sds = [x['spec_decode'] for x in insts(r, 'd') if x.get('spec_decode')]
    drafts = sum(s['drafts'] for s in sds)
    return 1 + sum(s['accepted_tokens'] for s in sds) / drafts if drafts else None


def _prefix_split(r):
    # prompt_tokens_by_source counts each request's first prefill once; prefix_cache_queries
    # also counts re-checks of requests that wait in P's queue, which inflates queries - hits.
    srcs = [x.get('prompt_tokens_by_source') or {} for x in insts(r, 'p')]
    keys = ('local_cache_hit', 'external_kv_transfer', 'local_compute')
    total = sum(s.get(k, 0) for s in srcs for k in keys)
    return [100 * sum(s.get(k, 0) for s in srcs) / total for k in keys] if total else None


def mtp_rows(summ, bn):
    """Two tables: each MTP + Humming D case next to the Marlin case it replaces."""
    head, inner = [], []
    for new, old in MTP_PAIRS.items():
        for lv in LEVELS:
            r, o = summ.get((new, lv)), summ.get((old, lv))
            if r is None:
                continue
            b, ob = bn.get((new, lv)), bn.get((old, lv))

            def pair(f, n=1, r=r, o=o):
                return f'{fmt(f(o), n) if o else "—"} → <b>{fmt(f(r), n)}</b>'
            thr = lambda x: x['send_window']['output_tok_s_est']  # noqa: E731
            ratio = f'×{thr(r) / thr(o):.2f}' if o else '—'
            head.append(
                f'<tr><td>{LAYOUTS[new][1]}</td><td>p{lv}</td><td>{pair(thr)}</td><td>{ratio}</td>'
                f'<td>{pair(lambda x: x["ttft_ms"]["mean"] / 1000)} s</td><td>{pair(lambda x: x["itl_ms"]["mean"])} ms</td>'
                f'<td>{pair(lambda x: x["lanes"]["profiling_completed"], 0)}</td>'
                f'<td>{fmt(_accept_len(r), 2)}</td>'
                f'<td>{" → ".join("/".join(str(v) for v in c["share"]) for c in (ob, b) if c)}</td></tr>')
            split = lambda x: '/'.join(f'{v:.0f}' for v in (_prefix_split(x) or []))  # noqa: E731
            inner.append(
                f'<tr><td>{LAYOUTS[new][1]}</td><td>p{lv}</td>'
                f'<td>{pair(lambda x: mean(x, "d", lambda i: i["running"]["mean"]))}</td>'
                f'<td>{pair(lambda x: 100 * mean(x, "d", lambda i: i["kv_usage"]["mean"]), 0)}%</td>'
                f'<td>{pair(lambda x: sum(i["preemptions"] for i in insts(x, "d")), 0)}</td>'
                f'<td>{pair(lambda x: mean(x, "d", lambda i: i["gpu_util"]["mean"]), 0)}%</td>'
                f'<td>{pair(lambda x: x["send_window"]["prefill"]["waiting_sum"]["mean"])}</td>'
                f'<td>{pair(lambda x: mean(x, "p", lambda i: i["gpu_util"]["mean"]), 0)}%</td>'
                f'<td>{split(o) if o else "—"} → <b>{split(r)}</b></td>'
                f'<td>{pair(lambda x: x["send_window"]["prefill_computed_tok_s"], 0)}</td></tr>')
    return ''.join(head), ''.join(inner)


def control_rows(summ, bn):
    """p256: Marlin D (previous round) / Humming-only D / MTP + Humming D on the same layout."""
    names = {**LAYOUTS, **CONTROLS}
    out = []
    for keys in CONTROL_TRIPLES:
        rows = [(k, summ.get((k, 256)), bn.get((k, 256))) for k in keys]
        if rows[1][1] is None:
            continue
        for k, r, b in rows:
            if r is None:
                continue
            out.append(
                f'<tr><td>{names[k][1]}</td><td>{fmt(r["send_window"]["output_tok_s_est"])}</td>'
                f'<td>{fmt(r["ttft_ms"]["mean"] / 1000)} s</td><td>{fmt(r["itl_ms"]["mean"])} ms</td>'
                f'<td>{r["lanes"]["profiling_completed"]:,}</td>'
                f'<td>{fmt(mean(r, "d", lambda i: i["running"]["mean"]))}</td>'
                f'<td>{fmt(100 * mean(r, "d", lambda i: i["kv_usage"]["mean"]), 0)}%</td>'
                f'<td>{fmt(sum(i["preemptions"] for i in insts(r, "d")), 0)}</td>'
                f'<td>{fmt(r["send_window"]["prefill"]["waiting_sum"]["mean"])}</td>'
                f'<td>{"/".join(f"{v:.0f}" for v in (_prefix_split(r) or []))}</td>'
                f'<td>{"/".join(str(v) for v in b["share"]) if b else "—"}</td></tr>')
    return ''.join(out)


def _ukv(kind):
    return json.loads((UKV / f'{kind}_{UKV_TAG}.json').read_text())


def ukv_rows(summ):
    """Native E8 / E8m p128 next to the Unified KV run without MTP (same layout and load)."""
    out = []
    for key, hosts in (('E8', '组 Y'), ('E8m', '组 V')):
        r = summ[(key, 128)]
        kv = {k: min(v['kv_tokens']) for k, v in r['startup'].items() if v['kv_tokens']}
        step = DATA / f'steptime_{LAYOUTS[key][0]}_p128.json'
        cell = json.loads(step.read_text())[0]['pooled'].get('10-20') if step.exists() else None
        out.append(
            f'<tr><td>原生 {LAYOUTS[key][1]}</td><td>{hosts}</td><td>{fmt(r["send_window"]["output_tok_s_est"])}</td>'
            f'<td>{fmt(r["ttft_ms"]["mean"] / 1000)} / {fmt(r["ttft_ms"]["p90"] / 1000)} s</td>'
            f'<td>{fmt(r["itl_ms"]["mean"])} / {fmt(r["itl_ms"]["p90"])} ms</td>'
            f'<td>{r["lanes"]["profiling_completed"]:,} / {r["lanes"]["profiling_errors"]}</td>'
            f'<td>{fmt(mean(r, "d", lambda i: i["running"]["mean"]))}</td>'
            f'<td>{fmt(cell["token_ms"]) if cell else "—"}</td>'
            f'<td>{fmt(100 * mean(r, "d", lambda i: i["kv_usage"]["mean"]), 0)}%</td>'
            f'<td>{fmt(sum(i["preemptions"] for i in insts(r, "d")), 0)}</td>'
            f'<td>{fmt(sum(i["running"]["mean"] for i in insts(r, "p")))} / '
            f'{fmt(r["send_window"]["prefill"]["waiting_sum"]["mean"])}</td>'
            f'<td>{"/".join(f"{v:.0f}" for v in (_prefix_split(r) or []))}</td>'
            f'<td>{fmt(kv["p0"] / 1e6, 2)}M / {fmt(kv["d0"] / 1e6, 2)}M</td></tr>')
    s, kv = _ukv('summary'), _ukv('meta')['kv_tokens']
    a = s['all_pairs']
    cell = _ukv('steptime')[0]['pooled'].get('10-20')
    out.append(
        f'<tr><td><b>Unified KV 无 MTP</b></td><td>组 V（同 E8m）</td><td><b>{fmt(s["window_output_tok_s"])}</b></td>'
        f'<td>{fmt(s["ttft_ms"]["mean"] / 1000)} / {fmt(s["ttft_ms"]["p90"] / 1000)} s</td>'
        f'<td>{fmt(s["itl_ms"]["mean"])} / {fmt(s["itl_ms"]["p90"])} ms</td>'
        f'<td>{s["lanes"]["profiling_completed"]:,} / {s["lanes"]["profiling_errors"]}</td>'
        f'<td>{fmt(a["d_running_per_d"])}</td><td>{fmt(cell["token_ms"]) if cell else "—"} ‡</td>'
        f'<td>{fmt(100 * a["d_kv_mean"], 0)}% †</td><td>{fmt(a["d_preemptions"], 0)}</td>'
        f'<td>{fmt(a["p_running_sum"])} / {fmt(a["p_waiting_sum"])}</td>'
        f'<td>{fmt(100 * a["p_gpu_hit_ratio"], 0)}/{fmt(100 * a["p_store_hit_ratio"], 0)}/— *</td>'
        f'<td>{fmt(kv["prefill"] / 1e6, 2)}M / {fmt(kv["decode"] / 1e6, 2)}M †</td></tr>')
    return ''.join(out)


def ukv_step_rows():
    """D time per token by running count: native Humming-only, native MTP + Humming, Unified KV without MTP."""
    rows = [('原生 PP2×TP4 4P4D Humming（无 MTP）', 'p256', json.loads((DATA / 'steptime_E8h_4p4d_p256.json').read_text())),
            ('原生 PP2×TP4 4P4D MTP + Humming', 'p128', json.loads((DATA / 'steptime_E8m_4p4d_p128.json').read_text())),
            ('Unified KV 无 MTP（Humming）‡', 'p128', _ukv('steptime'))]
    out = []
    for name, lv, data in rows:
        pooled = data[0]['pooled']
        cells = ''.join(f'<td>{fmt(c["token_ms"])} <span class="small">({c["windows"]})</span></td>' if (c := pooled.get(b))
                        else '<td>—</td>' for b in ('1-10', '10-20', '20-30', '30-40'))
        out.append(f'<tr><td>{name}</td><td>{lv}</td>{cells}</tr>')
    return ''.join(out)


def ukv_pair_rows():
    s = _ukv('summary')
    names = ('pa', 'pc', 'pd', 'pe')
    out = []
    for i, name in enumerate(names):
        p = s['pairs'][name]
        out.append(
            f'<tr><td>{name}</td><td>{s["routing"]["requests_by_pair"].get(str(i), 0):,}</td>'
            f'<td>{s["routing"]["sessions_by_pair"].get(str(i), 0)}</td>'
            f'<td>{fmt(p["decode"]["running"]["mean"])}</td><td>{fmt(100 * p["decode"]["kv_usage"]["mean"], 0)}%</td>'
            f'<td>{fmt(p["prefill"]["running"]["mean"])} / {fmt(p["prefill_waiting"]["mean"])}</td>'
            f'<td>{fmt(100 * p["prefill_tokens"]["gpu_hit_ratio"], 1)}% / '
            f'{fmt(100 * p["prefill_tokens"]["store_hit_ratio"], 1)}%</td></tr>')
    return ''.join(out)


STEP_BINS = ('10-20', '20-30', '30-40', '40-50', '50-1000')


def steptime_rows(keys=None, names=None, levels=LEVELS, bins=STEP_BINS):
    """Pooled per-D verify-round time by running count (step_time_12n.py) of every MTP case."""
    out = []
    names = {**LAYOUTS, **CONTROLS} if names is None else names
    keys = [*MTP_PAIRS, *CONTROLS, 'H8m1h', *(v[0] for v in BURST.values())] if keys is None else keys
    for key in keys:
        for lv in levels:
            path = DATA / f'steptime_{names[key][0]}_p{lv}.json'
            if not path.exists():
                continue
            pooled = json.loads(path.read_text())[0]['pooled']
            cells = []
            for b in bins:
                c = pooled.get(b)
                cells.append(f'<td>{fmt(c["round_ms"], 0)} / {fmt(c["accept_len"], 2)} / <b>{fmt(c["token_ms"], 1)}</b> '
                             f'<span class="small">({c["windows"]})</span></td>' if c else '<td>—</td>')
            out.append(f'<tr><td>{names[key][1]}</td><td>p{lv}</td>{"".join(cells)}</tr>')
    return ''.join(out)


# p384 stationarity check: (row label, replay mode, statistics span, summary / bn path stem under DATA).
STEADY_ROWS = [
    ('PP2×TP4 4P4D MTP', 'spread', '第 0–30 min', 'E8m_4p4d_p384'),
    ('PP2×TP4 4P4D MTP', 'spread', '第 15–30 min', 'skip900/E8m_4p4d_p384'),
    ('PP2×TP4 5P3D MTP', 'spread', '第 0–30 min', 'H8m_5p3d_p384'),
    ('PP2×TP4 5P3D MTP', 'spread', '第 15–30 min', 'skip900/H8m_5p3d_p384'),
    ('PP2×TP4 5P3D MTP', 'burst', '1 h 的第 30–60 min', 'H8m_5p3d_1h_p384'),
]
# steady_<case>.json runs: key, name, color, plateau start (minute).
STEADY_RUNS = [
    ('E8m', 'PP2×TP4 4P4D MTP · spread 30 min', '#f59a5c', 'E8m_4p4d_p384', 14),
    ('H8m', 'PP2×TP4 5P3D MTP · spread 30 min', '#b57ab9', 'H8m_5p3d_p384', 14),
    ('H8m1h', 'PP2×TP4 5P3D MTP · burst 1 h', '#4a1d52', 'H8m_5p3d_1h_p384', 30),
]


def _load1(path):
    return json.loads(path.read_text())[0]


def steady_rows():
    out = []
    for name, mode, span, stem in STEADY_ROWS:
        sub, case = stem.rsplit('/', 1) if '/' in stem else ('', stem)
        base = DATA / sub
        r, b = _load1(base / f'summary_{case}.json'), _load1(base / f'bn_{case}.json')
        w = r['send_window']
        p, d = insts(r, 'p'), insts(r, 'd')

        def total(xs, f):
            return sum(f(x) for x in xs)
        split = '/'.join(f'{v:.0f}' for v in (_prefix_split(r) or []))
        out.append(
            f'<tr><td>{name}</td><td>{mode}</td><td>{span}</td><td><b>{fmt(w["output_tok_s_est"])}</b></td>'
            f'<td>{fmt(r["profile_requests"] / w["seconds"], 2)}</td>'
            f'<td>{fmt(r["ttft_ms"]["mean"] / 1000)} s / {fmt(r["itl_ms"]["mean"])} ms</td>'
            f'<td>{fmt(r["latency_ms"]["mean"] / 1000)} s</td><td>{fmt(w["client_inflight"]["mean"], 0)}</td>'
            f'<td>{fmt(total(p, lambda x: x["running"]["mean"]))} / {fmt(total(p, lambda x: x["waiting"]["mean"]))}</td>'
            f'<td>{fmt(mean(r, "p", lambda x: x["gpu_util"]["mean"]), 0)}%</td>'
            f'<td>{fmt(weighted(p, "request_queue_time"))} s</td>'
            f'<td>{fmt(total(d, lambda x: x["running"]["mean"]), 0)} / {fmt(total(d, lambda x: x["capacity_wait"]["mean"]), 0)}'
            f' / {fmt(total(d, lambda x: x["deferred_wait"]["mean"]), 0)}</td>'
            f'<td>{fmt(100 * mean(r, "d", lambda x: x["kv_usage"]["mean"]), 0)}%</td>'
            f'<td>{fmt(total(d, lambda x: x["preemptions"]), 0)}</td>'
            f'<td>{"/".join(str(v) for v in b["share"])}</td><td>{split}</td></tr>')
    return ''.join(out)


def _steady(case):
    return _load1(DATA / f'steady_{case}.json')


def _kv_ratio():
    """D KV in use / in-flight input tokens over the spread bins where no D is full."""
    xs = []
    for _key, _name, _color, case, _p in STEADY_RUNS[:2]:
        s = _steady(case)
        xs += [b['d_kv'] / 100 * s['d_pool_tokens'] / 1e6 / b['ctx_m'] for b in s['bins']
               if b['ctx_m'] and b['d_kv_max'] is not None and b['d_kv_max'] < 95]
    xs.sort()
    return xs[len(xs) // 2]


def steady_lane_rows():
    k = _kv_ratio()
    out = []
    for _key, name, _color, case, start in STEADY_RUNS:
        s = _steady(case)
        r = _load1(DATA / f'summary_{case}.json')
        plateau = [b for b in s['bins'] if b['min'] >= start]
        ctx = sum(b['ctx_m'] for b in plateau) / len(plateau)
        used = sum(b['d_kv'] for b in plateau) / len(plateau) / 100 * s['d_pool_tokens'] / 1e6
        pool = s['d_pool_tokens'] / 1e6
        first = {(f['lo'], f['hi']): f for f in s['first_request']}
        f10, f600 = first[(0, 10)], [f for f in s['first_request'] if f['hi'] <= 600]
        spread = s['first_request_spread_s']
        out.append(
            f'<tr><td>{name}</td><td>{s["warmup_mode"]} · {fmt(s["warmup_s"] / 60, 0)} min</td>'
            f'<td>{s["profiling_mode"]} · {fmt(spread, 0) + " s" if spread else "0"}</td>'
            f'<td>{f10["roots"]} / {f10["streams"]}</td>'
            f'<td>{sum(f["roots"] for f in f600)} / {sum(f["streams"] for f in f600)}</td>'
            f'<td>{r["lanes"].get("peak_open_trees", "—")}</td>'
            f'<td>第 {start}–{fmt(s["window_s"] / 60, 0)} min</td>'
            f'<td>{fmt(sum(b["inflight"] for b in plateau) / len(plateau), 0)}</td>'
            f'<td>{fmt(ctx)}M</td><td>{fmt(used)}M / {fmt(pool)}M</td>'
            f'<td>{fmt(k * ctx / pool, 2)}×</td></tr>')
    return ''.join(out), k


def steady_data():
    runs = []
    for key, name, color, case, start in STEADY_RUNS:
        s = _steady(case)
        runs.append({'key': key, 'name': name, 'color': color, 'plateau': start, 'bin': s['bin_s'] / 60,
                     'window': s['window_s'] / 60, 'pool': s['d_pool_tokens'] / 1e6, 'bins': s['bins']})
    return {'runs': runs}


# Spread series key -> (its burst series in LAYOUTS, short name, host group).
BURST = {
    'A8m': ('A8mb', 'TP8 4P4D', '组 Q'),
    'B8m': ('B8mb', 'TP8 5P3D', '组 Q'),
    'E8m': ('E8mb', 'PP2×TP4 4P4D', '组 R'),
    'H8m': ('H8mb', 'PP2×TP4 5P3D', '组 R'),
}
BURST_LEVELS = (256, 384)
BURST_PAIRS = [('TP8', 'A8m', 'B8m'), ('PP2×TP4', 'E8m', 'H8m')]
# mtp_p384_1h_r3_U (group U) over minutes 15-45, the plan's §7 reproduction target:
# window tok/s, TTFT s, ITL ms, client in flight, D capacity wait (sum over D).
BURST_REPRO = (2673, 72.1, 92.8, 480, 231)


def _burst(key, lv):
    path = DATA / f'summary_{LAYOUTS[BURST[key][0]][0]}_p{lv}.json'
    if not path.exists():
        return None, None
    return _load1(path), _load1(path.with_name(path.name.replace('summary_', 'bn_')))


def _thr(r):
    return r['send_window']['output_tok_s_est']


def burst_rows():
    out = []
    for lv in BURST_LEVELS:
        for _mode, four, five in BURST_PAIRS:
            base = _burst(four, lv)[0]
            for key in (four, five):
                r, b = _burst(key, lv)
                if r is None:
                    continue
                w, d = r['send_window'], insts(r, 'd')
                rel = (f' <span class="small">（{100 * (_thr(r) / _thr(base) - 1):+.1f}%）</span>'
                       if key == five and base else '')
                win = sum(b['win5']) / len(b['win5'])
                dev = max(abs(x / win - 1) for x in b['win5'])
                out.append(
                    f'<tr><td>{BURST[key][1]}</td><td>p{lv}</td><td>{BURST[key][2]}</td><td><b>{fmt(_thr(r))}</b>{rel}</td>'
                    f'<td>{fmt(r["profile_requests"] / w["seconds"], 2)}</td>'
                    f'<td>{fmt(r["ttft_ms"]["mean"] / 1000)} s / {fmt(r["itl_ms"]["mean"])} ms</td>'
                    f'<td>{fmt(w["client_inflight"]["mean"], 0)}</td>'
                    f'<td>{r["profile_requests"]:,} / {r["lanes"]["profiling_cancelled"]} / {r["error_records"]}</td>'
                    f'<td>{fmt(mean(r, "d", lambda x: x["running"]["mean"]))}</td>'
                    f'<td>{fmt(100 * mean(r, "d", lambda x: x["kv_usage"]["mean"]), 0)}%</td>'
                    f'<td>{fmt(sum(x["capacity_wait"]["mean"] for x in d))} / {fmt(sum(x["deferred_wait"]["mean"] for x in d))}</td>'
                    f'<td>{fmt(sum(x["preemptions"] for x in d), 0)}</td><td>{fmt(_accept_len(r), 2)}</td>'
                    f'<td>{fmt(w["prefill"]["waiting_sum"]["mean"])}</td>'
                    f'<td>{fmt(mean(r, "p", lambda x: x["gpu_util"]["mean"]), 0)}%</td>'
                    f'<td>{"/".join(f"{v:.0f}" for v in (_prefix_split(r) or []))}</td>'
                    f'<td>{"/".join(str(v) for v in b["share"])}</td>'
                    f'<td>{fmt(min(b["win5"]), 0)}–{fmt(max(b["win5"]), 0)}（{100 * dev:.1f}%）</td>'
                    f'<td>{fmt(r["lanes"]["warmup_seconds"], 0)}</td></tr>')
    return ''.join(out)


def burst_rank_rows(summ):
    """5P3D against 4P4D of the same mode: spread (11-07, minutes 0-30) next to burst (minutes 15-45)."""
    out = []
    for mode, four, five in BURST_PAIRS:
        for lv in BURST_LEVELS:
            s4, s5 = summ.get((four, lv)), summ.get((five, lv))
            b4, b5 = _burst(four, lv)[0], _burst(five, lv)[0]
            if b4 is None or b5 is None:
                continue
            spread = (f'{fmt(_thr(s4))} → {fmt(_thr(s5))}（{100 * (_thr(s5) / _thr(s4) - 1):+.1f}%）'
                      if s4 and s5 else '—')
            out.append(
                f'<tr><td>{mode}</td><td>p{lv}</td><td>{spread}</td>'
                f'<td>{fmt(_thr(b4))} → {fmt(_thr(b5))}（<b>{100 * (_thr(b5) / _thr(b4) - 1):+.1f}%</b>）</td>'
                f'<td>{fmt(b4["ttft_ms"]["mean"] / 1000)} → {fmt(b5["ttft_ms"]["mean"] / 1000)} s</td>'
                f'<td>{fmt(b4["itl_ms"]["mean"])} → {fmt(b5["itl_ms"]["mean"])} ms</td>'
                f'<td>{fmt(b4["send_window"]["prefill"]["waiting_sum"]["mean"])} → '
                f'{fmt(b5["send_window"]["prefill"]["waiting_sum"]["mean"])}</td>'
                f'<td>{fmt(100 * mean(b4, "d", lambda x: x["kv_usage"]["mean"]), 0)}% → '
                f'{fmt(100 * mean(b5, "d", lambda x: x["kv_usage"]["mean"]), 0)}%</td></tr>')
    return ''.join(out)


def burst_repro_rows():
    r = _burst('H8m', 384)[0]
    if r is None:
        return ''
    w = r['send_window']
    now = (_thr(r), r['ttft_ms']['mean'] / 1000, r['itl_ms']['mean'], w['client_inflight']['mean'],
           sum(x['capacity_wait']['mean'] for x in insts(r, 'd')))
    rows = [('1 h burst（组 U，11-07，<code>mtp_p384_1h_r3_U</code> 第 15–45 min）', BURST_REPRO, '—'),
            ('本轮 PP2×TP4 5P3D p384（组 R）', now, f'<b>{100 * (now[0] / BURST_REPRO[0] - 1):+.1f}%</b>')]
    return ''.join(f'<tr><td>{name}</td>' + ''.join(f'<td>{fmt(v, n)}</td>' for v, n in zip(vals, (0, 1, 1, 0, 0)))
                   + f'<td>{diff}</td></tr>' for name, vals, diff in rows)


# (row label, data dir, case of the three checks / store hit / startup, case of the AgentX run)
SMOKE_SPECS = [
    ('TP8 2P2D（4 × TP8，每实例一台）', SMOKE, 'M2p2d_base_p16', 'M2p2d_base_r2_p16'),
    ('PP2×TP4 2P2D（4 × PP2×TP4，每对主机一 P 一 D）', SMOKE, 'E_smoke_p16', 'E_smoke_p16'),
    ('混合 3P1D V2（PP2×TP4 P₀ + D₀，TP8 P₁ / P₂；组 N）', SMOKE, 'H_smoke_p16', 'H_smoke_p16'),
    ('TP8 4P4D（8 × TP8，每实例一台；组 X）', SMOKE8, 'A8_smoke_p16', 'A8_smoke_p16'),
    ('混合 5P3D V2（三对 PP2×TP4 P / D + 2 × TP8 P；组 Y）', SMOKE8, 'H8_smoke_p16', 'H8_smoke_p16'),
    ('TP8 4P4D · MTP + Humming D（组 U）', SMOKE_MTP, 'A8m_smoke_p16', 'A8m_smoke_p16'),
    ('PP2×TP4 4P4D · MTP + Humming D（组 V；AgentX 列取 3 机闸门：一对 PP2×TP4 P / D + 单机 PP2×TP4 P）',
     SMOKE_MTP, 'E8m_smoke_p16', 'G3_smoke_p16'),
    ('TP8 4P4D · MTP + Humming D · burst 轮（组 Q，AgentX 用 burst 起步）', SMOKE_BURST, 'A8m_smoke_p16', 'A8m_smoke_p16'),
    ('PP2×TP4 4P4D · MTP + Humming D · burst 轮（组 R，AgentX 用 burst 起步）', SMOKE_BURST, 'E8m_smoke_p16', 'E8m_smoke_p16'),
]


def smoke_rows(specs=SMOKE_SPECS):
    out = []
    for name, base, check_case, agentx_case in specs:
        single = base / f'smoke_{check_case}.json'
        checks = ([json.loads(single.read_text())] if single.exists()
                  else [json.loads(p.read_text()) for p in sorted(base.glob(f'smoke_{check_case}_p[0-9].json'))])
        s = checks[0]
        failures = [f for c in checks for f in c['failures']]
        verdict = failures or ('通过' if len(checks) == 1 else f'通过（{len(checks)} 个 P 各一遍）')
        bench = base / f'chunk_bench_{check_case}.json'
        b = json.loads(bench.read_text()) if bench.exists() else None
        st = json.loads((base / f'summary_{check_case}.json').read_text())[0]['startup']
        ax = json.loads((base / f'summary_{agentx_case}.json').read_text())[0]
        mc = ax['kv_transfer_log']['prefill'].get('MooncakeConnector', {})
        cold = ' / '.join(fmt(b['cold'][k]['median_s'], 2) for k in ('16384', '65536', '131072')) if b else '—'
        warm = fmt(b['warm_prefix']['median_s'], 2) if b else '—'
        kv = {k: min(v['kv_tokens']) for k, v in st.items() if v['kv_tokens']}
        kvg = {k: (min(v['kv_gib']), max(v['kv_gib'])) for k, v in st.items() if v['kv_gib']}
        wt = {k: max(v['weights_gib']) for k, v in st.items() if v['weights_gib']}
        out.append(
            f'<tr><td>{name}</td><td>{verdict}</td>'
            f'<td>{fmt(s["store_hit"]["P_delta"]["external_prefix_cache_hits_total"], 0)} / {s["store_hit"]["prompt_tokens"]:,}</td>'
            f'<td>{fmt(wt.get("p0"), 1)}</td><td>{fmt(kvg["p0"][0], 2)} / {fmt(kvg["d0"][0], 2)}</td>'
            f'<td>{fmt(kv["p0"] / 1e6, 2)}M / {fmt(kv["d0"] / 1e6, 2)}M</td>'
            f'<td>{cold}</td><td>{warm}</td>'
            f'<td>{fmt(ax["send_window"]["output_tok_s_est"])}</td><td>{fmt(ax["ttft_ms"]["mean"] / 1000, 2)}</td>'
            f'<td>{fmt(ax["itl_ms"]["mean"])}</td>'
            f'<td>{fmt(mc.get("transfers", 0) / 8, 0)} / {fmt(mc.get("gb"), 0)} / {fmt(mc.get("failed_transfers", 0), 0)}</td></tr>')
    return ''.join(out)


def main():
    summ, bn = load()
    cdata = chart_data(summ, bn)
    bdata, meta = bn_data(bn)
    body = (PARTS / 'body.html').read_text(encoding='utf-8')
    mtp_head, mtp_inner = mtp_rows(summ, bn)
    lane_rows, kv_ratio = steady_lane_rows()
    body = (body.replace('{{inst_tables}}', inst_tables(summ)).replace('{{smoke_rows}}', smoke_rows())
            .replace('{{mtp_rows}}', mtp_head).replace('{{mtp_inner_rows}}', mtp_inner)
            .replace('{{steptime_rows}}', steptime_rows()).replace('{{control_rows}}', control_rows(summ, bn))
            .replace('{{steady_rows}}', steady_rows()).replace('{{steady_lane_rows}}', lane_rows)
            .replace('{{steady_kv_ratio}}', f'{kv_ratio:.2f}')
            .replace('{{burst_rows}}', burst_rows()).replace('{{burst_rank_rows}}', burst_rank_rows(summ))
            .replace('{{burst_repro_rows}}', burst_repro_rows())
            .replace('{{ukv_rows}}', ukv_rows(summ)).replace('{{ukv_step_rows}}', ukv_step_rows())
            .replace('{{ukv_pair_rows}}', ukv_pair_rows()))
    page = (
        '<!DOCTYPE html>\n<html lang="zh-CN"><head><meta charset="utf-8">\n'
        '<title>AgentX 256K：DSv4 Pro 4 节点 32 卡 / 8 节点 64 卡 · 原生 vLLM main · P/D 布局</title>\n'
        f'<style>{(PARTS / "style.css").read_text()}\n{(PARTS / "extra.css").read_text()}</style></head><body>\n'
        f'{body}\n'
        f'<script>window.DATA = {json.dumps(cdata, ensure_ascii=False)};\n'
        f'{(PARTS / "charts_lib.js").read_text()}\n{(PARTS / "charts.js").read_text()}</script>\n'
        f'<script>window.STEADY = {json.dumps(steady_data(), ensure_ascii=False)};\n{(PARTS / "steady.js").read_text()}</script>\n'
        f'<script>window.BN = {json.dumps(bdata, ensure_ascii=False)};\nwindow.BN_META = {json.dumps(meta, ensure_ascii=False)};\n'
        f'{(PARTS / "bn.js").read_text()}\n{(PARTS / "cmp.js").read_text()}\n{(PARTS / "cmp_tl.js").read_text()}</script>\n</body></html>\n')
    out = HERE / 'report_agentx_12node_main_detail.html'
    out.write_text(page, encoding='utf-8')
    print('wrote', out, len(page), 'cases', sorted(summ))


if __name__ == '__main__':
    main()
