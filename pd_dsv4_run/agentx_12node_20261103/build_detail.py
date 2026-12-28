#!/usr/bin/env python3
"""Render report_agentx_12node_detail.html, the detailed report in the layout of
report_agentx_pd_store_pro_layouts_xnode.html.

Inputs: data/formal/summary_{A,B,C}.json (analyze_12n.py), data/formal/bn_{A,B,C}.json
(extract_bn_12n.py), data/smoke/*.json, the S1 reference summary; page parts in
report_detail/ (style.css and the reference's chart helpers / bottleneck renderer,
adapted in charts_lib.js / bn.js; text in body.html, charts in charts.js).
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS = HERE / 'report_detail'
GROUPS = ['A', 'B', 'C']
NAMES = {'A': 'A · 2P2D', 'B': 'B · 3P1D', 'C': 'C · 3P1D PP4×TP2'}
LONG = {'A': 'A · 原生 2P2D（4 × TP8，每实例一台）', 'B': 'B · 原生 3P1D（4 × TP8，每实例一台）',
        'C': 'C · 原生 3P1D 同机放置（4 × PP4×TP2，每台各两卡）'}
COLORS = {'A': '#4e79a7', 'B': '#e15759', 'C': '#59a14f', 'S1': '#9c9c9c'}
LEVELS = [32, 64, 128, 256]
SERIES_META = [
    ('p_run', 'P 运行（各 P 之和）', '#1f77b4', False), ('p_wait', 'P 排队（各 P 之和）', '#d62728', False),
    ('p_gpu', 'P GPU %（各 P 平均）', '#2ca02c', False), ('d_run', 'D 运行', '#1f77b4', False),
    ('d_cap', 'D capacity（未被 D 接纳）', '#d62728', False), ('d_def', 'D 等 KV deferred', '#ff7f0e', False),
    ('d_kv_avg', 'D KV 均值', '#1f77b4', False), ('d_kv_max', 'D KV 最大', '#1f77b4', True),
    ('p_kv', 'P KV（各 P 平均）', '#2ca02c', False),
    ('wait_d', 'P 已完成 prefill、在等 D 显存（下界）', '#d62728', False),
    ('p_stall_d', 'P 因 D 反压停摆（台）', '#1f77b4', False), ('p_store_idle', 'P 等 store 加载空转（台）', '#9467bd', False),
    ('d_gen', 'D 生成 tok/s', '#8c564b', False), ('d_xfer_gb', 'D 拉取 NIXL GB / 10 s', '#17becf', False),
]
CLS = ['P 瓶颈', 'D 瓶颈', 'P、D 同受限', '负载节奏限制']


def weighted(instances, key):
    total = sum(i['phase_mean_s']['finished'] for i in instances)
    return sum((i['phase_mean_s'][key] or 0) * i['phase_mean_s']['finished'] for i in instances) / total if total else None


def load():
    summ, bn = {}, {}
    for g in GROUPS:
        for r in json.loads((HERE / 'data' / 'formal' / f'summary_{g}.json').read_text()):
            summ[(g, r['parallel'])] = r
        for c in json.loads((HERE / 'data' / 'formal' / f'bn_{g}.json').read_text()):
            bn[(g, c['level'])] = c
    s1 = {r['case']: r for r in json.loads(
        (HERE.parent / 'agentx_blog_4node_20261101' / 'data' / 's1' / 'summary.json').read_text())}
    smoke = {g: {k: json.loads((HERE / 'data' / 'smoke' / f'{k}_{g}.json').read_text())
                 for k in ('chunk_bench', 'smoke', 'summary')} for g in GROUPS}
    return summ, bn, s1, smoke


def r1(v, n=1):
    return None if v is None else round(v, n)


def chart_data(summ, bn, s1):
    layouts = []
    for g in GROUPS:
        rows = [summ[(g, lv)] for lv in LEVELS]
        bns = [bn[(g, lv)] for lv in LEVELS]

        def inst(r, role):
            return [v for k, v in r['send_window']['instances'].items() if k.startswith(role[0])]

        layouts.append({
            'key': g, 'name': NAMES[g], 'long': LONG[g], 'gpus': 32, 'color': COLORS[g],
            'thr': [r1(r['aiperf']['output_token_throughput']) for r in rows],
            'thrWin': [r1(r['send_window']['output_tok_s_est']) for r in rows],
            'perGpu': [r1(r['send_window']['output_tok_s_est'] / 32, 2) for r in rows],
            'ttft': [r1(r['ttft_ms']['mean'] / 1000) for r in rows],
            'ttftP90': [r1(r['ttft_ms']['p90'] / 1000) for r in rows],
            'itl': [r1(r['itl_ms']['mean']) for r in rows],
            'itlP50': [r1(r['itl_ms']['p50']) for r in rows],
            'pgpu': [r1(sum(x['gpu_util']['mean'] for x in inst(r, 'p')) / len(inst(r, 'p')), 0) for r in rows],
            'dgpu': [r1(sum(x['gpu_util']['mean'] for x in inst(r, 'd')) / len(inst(r, 'd')), 0) for r in rows],
            'dkv': [r1(100 * sum(x['kv_usage']['mean'] for x in inst(r, 'd')) / len(inst(r, 'd')), 0) for r in rows],
            'pkv': [r1(100 * sum(x['kv_usage']['mean'] for x in inst(r, 'p')) / len(inst(r, 'p')), 0) for r in rows],
            'dpre': [sum(x['preemptions'] for x in inst(r, 'd')) for r in rows],
            'done': [r['lanes']['profiling_completed'] for r in rows],
            'cancel': [r['lanes']['profiling_cancelled'] for r in rows],
            'errors': [r['lanes']['profiling_errors'] for r in rows],
            'xfer': [c['xfer_gib'] for c in bns],
            'lat': [[r1(weighted(inst(r, 'p'), 'request_queue_time'), 2), r1(weighted(inst(r, 'p'), 'request_prefill_time'), 2),
                     r1(weighted(inst(r, 'd'), 'request_queue_time'), 2), r1(weighted(inst(r, 'd'), 'request_decode_time'), 2)]
                    for r in rows],
            'win5': [c['win5'] for c in bns],
            'waitd': [r1(sum(c['series']['wait_d']) / len(c['series']['wait_d'])) for c in bns],
        })
    s1r = s1['blog_s1_p256']
    w = s1r['send_window']

    def at256(value):
        return [value if lv == 256 else None for lv in LEVELS]

    layouts.append({
        'key': 'S1', 'name': '参照 S1（1P1D，PP2-TP8 ×2）', 'gpus': 32, 'color': COLORS['S1'], 'ref': True,
        'thr': at256(r1(s1r['aiperf']['output_token_throughput'])), 'thrWin': at256(r1(w['output_tok_s_est'])),
        'perGpu': at256(r1(w['output_tok_s_est'] / 32, 2)),
        'ttft': at256(r1(s1r['ttft_ms']['mean'] / 1000)), 'ttftP90': at256(r1(s1r['ttft_ms']['p90'] / 1000)),
        'itl': at256(r1(s1r['itl_ms']['mean'])), 'pgpu': at256(r1(w['prefill']['gpu_util']['mean'], 0)),
        'dkv': at256(r1(100 * w['decode']['kv_usage']['mean'], 0)),
        'cancel': at256(s1r['lanes']['profiling_cancelled']), 'errors': at256(s1r['lanes']['profiling_errors']),
        'done': at256(s1r['lanes']['profiling_completed']),
    })
    return {'LEVELS': LEVELS, 'LAYOUTS': layouts}


def bn_data(bn):
    cases, summary, rows, z, text = [], [], [], [], []
    for g in GROUPS:
        for lv in LEVELS:
            c = bn[(g, lv)]
            cfg = f'grp_{g}'
            cases.append({
                'cfg': cfg, 'level': lv, 't0': c['t0'], 't1': c['t1'], 'bands': c['bands'], 'preempt_t': c['preempt_t'],
                'series': [{'key': k, 'name': n, 'color': col, 'dash': dash, 'v': c['series'][k]}
                           for k, n, col, dash in SERIES_META],
            })
            p, d, both, pace = c['share']
            summary.append({'cfg': cfg, 'level': lv, 'p': p, 'd': d, 'both': both, 'pace': pace})
            rows.append(f'{cfg} {lv}')
            heat = (c['heat'] + [3] * 15)[:15]
            z += heat
            text.append([f'{NAMES[g]} p{lv}<br>{2 * i}-{2 * i + 2} 分钟<br>{CLS[k]}' for i, k in enumerate(heat)])
    meta = {'names': {f'grp_{g}': NAMES[g] for g in GROUPS}, 'colors': {f'grp_{g}': COLORS[g] for g in GROUPS},
            'order': [f'grp_{g}' for g in GROUPS], 'numP': {'grp_A': 2, 'grp_B': 3, 'grp_C': 3}, 'start': ['grp_A', 128]}
    return {'cases': cases, 'summary': summary,
            'heatmap': {'xlabels': [str(2 * i) for i in range(15)], 'rows': rows, 'z': z, 'text': text}}, meta


def fmt(v, n=1):
    return '—' if v is None else f'{v:,.{n}f}'


def tables(summ, smoke):
    out = {}
    # per-instance detail per case
    blocks = []
    for g in GROUPS:
        for lv in LEVELS:
            r = summ[(g, lv)]
            w = r['send_window']
            trs = []
            for name, x in w['instances'].items():
                inst = next(i for i in r['instances'] if i['name'] == name)
                st = r['startup'][name]
                ph = x['phase_mean_s']
                rates = w['engine_rates'].get(name, {})
                trs.append(
                    f'<tr><td>{name}</td><td>{"P" if inst["role"] == "prefill" else "D"} TP{inst["tp"]}×PP{len(inst["hosts"])}</td>'
                    f'<td>{" ".join(h.split(".", 2)[2] for h in inst["hosts"])} · GPU {inst["gpus"]}</td>'
                    f'<td>{fmt(min(st["kv_tokens"]) / 1e6, 2) if st["kv_tokens"] else "—"}M</td>'
                    f'<td>{fmt(x["running"].get("mean"))} / {fmt(x["running"].get("max"), 0)}</td>'
                    f'<td>{fmt(x["waiting"].get("mean"))} / {fmt(x["waiting"].get("max"), 0)}</td>'
                    f'<td>{fmt(x["capacity_wait"].get("mean"))}</td>'
                    f'<td>{fmt(100 * (x["kv_usage"].get("mean") or 0), 0)}% / {fmt(100 * (x["kv_usage"].get("max") or 0), 0)}%</td>'
                    f'<td>{fmt(x["gpu_util"].get("mean"), 0)}%</td><td>{fmt(x["preemptions"], 0)}</td>'
                    f'<td>{fmt(ph["request_queue_time"])}</td><td>{fmt(ph["request_prefill_time"])}</td>'
                    f'<td>{fmt(ph["request_decode_time"])}</td><td>{fmt(ph["finished"], 0)}</td>'
                    f'<td>{fmt(rates.get("computed_prompt_tok_s"), 0)}</td><td>{fmt(rates.get("generated_tok_s"), 0)}</td></tr>')
            route = r['routing']
            blocks.append(
                f'<h3>{LONG[g]} · p{lv}</h3><table><thead><tr><th>实例</th><th>并行</th><th>主机 · GPU</th><th>KV token</th>'
                f'<th>运行 均值/峰值</th><th>等待 均值/峰值</th><th>capacity 等待</th><th>KV 均值/峰值</th><th>GPU</th><th>抢占</th>'
                f'<th>排队 s</th><th>prefill s</th><th>decode s</th><th>完成</th><th>新计算 tok/s</th><th>生成 tok/s</th></tr></thead>'
                f'<tbody>{"".join(trs)}</tbody></table>'
                f'<p class="small">路由：窗口内请求按 P {route["by_prefill_send_window"]}；会话按 P {route["sessions_by_prefill"]}；'
                f'全程请求按 D {route["by_decode"]}；路由原因 {route["reasons"]}。store 峰值 {fmt(r["store"].get("peak_gb"), 0)} GB、'
                f'{r["store"].get("final_keys", 0):,} 个 key。交接失败 {sum(r["kv_handoff"].values())}。</p>')
    out['inst_tables'] = ''.join(blocks)
    srows = []
    for g in GROUPS:
        b, s, sm = smoke[g]['chunk_bench'], smoke[g]['smoke'], smoke[g]['summary'][0]
        cold = ' / '.join(fmt(b['cold'][k]['median_s'], 2) for k in ('16384', '65536', '131072'))
        kv = {k: min(v['kv_tokens']) for k, v in sm['startup'].items() if v['kv_tokens']}
        wt = {k: max(v['weights_gib']) for k, v in sm['startup'].items() if v['weights_gib']}
        kvg = {k: (min(v['kv_gib']), max(v['kv_gib'])) for k, v in sm['startup'].items() if v['kv_gib']}
        srows.append(
            f'<tr><td>{LONG[g]}</td><td>{"通过" if not s["failures"] else s["failures"]}</td>'
            f'<td>{fmt(s["store_hit"]["P_delta"]["external_prefix_cache_hits_total"], 0)} / {s["store_hit"]["prompt_tokens"]:,}</td>'
            f'<td>{fmt(wt["p0"], 1)}</td><td>{fmt(kvg["p0"][0], 1)}–{fmt(kvg["p0"][1], 1)} / {fmt(kvg["d0"][0], 1)}–{fmt(kvg["d0"][1], 1)}</td>'
            f'<td>{fmt(kv["p0"] / 1e6, 2)}M / {fmt(kv["d0"] / 1e6, 2)}M</td>'
            f'<td>{cold}</td><td>{fmt(b["warm_prefix"]["median_s"], 2)}</td>'
            f'<td>{fmt(sm["ttft_ms"]["mean"] / 1000, 2)}</td><td>{fmt(sm["itl_ms"]["mean"])}</td>'
            f'<td>{fmt(sm["lanes"]["warmup_seconds"] / sm["lanes"]["warmup_requests"])}</td></tr>')
    out['smoke_rows'] = ''.join(srows)
    return out


def main():
    summ, bn, s1, smoke = load()
    cdata = chart_data(summ, bn, s1)
    bdata, meta = bn_data(bn)
    tbl = tables(summ, smoke)
    body = (PARTS / 'body.html').read_text(encoding='utf-8')
    for key, value in tbl.items():
        body = body.replace('{{' + key + '}}', value)
    html = (
        '<!DOCTYPE html>\n<html lang="zh-CN"><head><meta charset="utf-8">\n'
        '<title>AgentX 256K：DSv4 Pro 12 节点三组 32 卡布局 × p128 / p256</title>\n'
        f'<style>{(PARTS / "style.css").read_text()}\n{(PARTS / "extra.css").read_text()}</style></head><body>\n'
        f'{body}\n'
        f'<script>window.DATA = {json.dumps(cdata, ensure_ascii=False)};\n'
        f'{(PARTS / "charts_lib.js").read_text()}\n{(PARTS / "charts.js").read_text()}</script>\n'
        f'<script>window.BN = {json.dumps(bdata, ensure_ascii=False)};\nwindow.BN_META = {json.dumps(meta, ensure_ascii=False)};\n'
        f'{(PARTS / "bn.js").read_text()}</script>\n</body></html>\n')
    out = HERE / 'report_agentx_12node_detail.html'
    out.write_text(html, encoding='utf-8')
    print('wrote', out, len(html))


if __name__ == '__main__':
    main()
