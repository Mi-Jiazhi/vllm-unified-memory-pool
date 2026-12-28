#!/usr/bin/env python3
"""Render report_agentx_12node.html from data/formal/summary_{A,B,C}.json (analyze_12n.py)
and the S1 reference (../agentx_blog_4node_20261101/data/s1/summary.json)."""

import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = {
    'A': 'A · 原生 2P2D（4×TP8）',
    'B': 'B · 原生 3P1D（4×TP8）',
    'C': 'C · 原生 3P1D 同机放置（4×PP4×TP2）',
}
COLORS = {'A': '#2563eb', 'B': '#dc2626', 'C': '#059669', 'S1': '#6b7280'}


def fmt(value, digits=1):
    if value is None:
        return '—'
    if isinstance(value, (int, float)):
        return f'{value:,.{digits}f}'
    return html.escape(str(value))


def weighted(instances, key):
    total = sum(i['phase_mean_s']['finished'] for i in instances)
    if not total:
        return None
    return sum((i['phase_mean_s'][key] or 0) * i['phase_mean_s']['finished'] for i in instances) / total


def load():
    cases = {}
    for group in GROUPS:
        for r in json.loads((HERE / 'data' / 'formal' / f'summary_{group}.json').read_text()):
            cases[(group, r['parallel'])] = r
    s1 = {r['case']: r for r in json.loads(
        (HERE.parent / 'agentx_blog_4node_20261101' / 'data' / 's1' / 'summary.json').read_text())}
    return cases, s1


def row(r):
    w = r['send_window']
    inst = w['instances']
    p = [v for k, v in inst.items() if k.startswith('p')]
    d = [v for k, v in inst.items() if k.startswith('d')]
    healthy = r['lanes']['profiling_cancelled'] < 0.1 * r['lanes']['profiling_completed']
    return {
        'done': r['lanes']['profiling_completed'], 'cancel': r['lanes']['profiling_cancelled'],
        'err': r['lanes']['profiling_errors'],
        'out_win': w['output_tok_s_est'], 'out_grace': r['aiperf']['output_token_throughput'],
        'per_card': w['output_tok_s_est'] / 32,
        'ttft': r['ttft_ms']['mean'] / 1000, 'ttft_p90': r['ttft_ms']['p90'] / 1000,
        'itl': r['itl_ms']['mean'],
        'p_queue': weighted(p, 'request_queue_time'), 'p_prefill': weighted(p, 'request_prefill_time'),
        'd_queue': weighted(d, 'request_queue_time'), 'd_decode': weighted(d, 'request_decode_time'),
        'p_wait': sum(x['waiting'].get('mean') or 0 for x in p),
        'p_kv': max(x['kv_usage'].get('mean') or 0 for x in p),
        'p_gpu': sum(x['gpu_util'].get('mean') or 0 for x in p) / len(p),
        'd_run': [x['running'].get('mean') for x in d], 'd_wait': [x['waiting'].get('mean') for x in d],
        'd_kv': [x['kv_usage'].get('mean') for x in d], 'd_pre': [x['preemptions'] for x in d],
        'd_gpu': [x['gpu_util'].get('mean') for x in d],
        'p_comp': w['prefill_computed_tok_s'],
        'reuse': w['prefix_reuse_est'] if healthy else None,
        'store': r['store'].get('peak_gb'),
        'kv_tokens': {k: min(v['kv_tokens']) for k, v in r['startup'].items() if v['kv_tokens']},
    }


def lst(values, digits=1):
    return ' / '.join(fmt(v, digits) for v in values)


def svg_lines(series, title, ylabel, height=220, width=640):
    """series: [(label, color, [(x_min, y)])]"""
    xs = [x for _, _, pts in series for x, _ in pts]
    ys = [y for _, _, pts in series for _, y in pts if y is not None]
    if not xs or not ys:
        return ''
    x0, x1, y1 = min(xs), max(xs), max(ys) * 1.1 or 1
    left, right, top, bottom = 48, 12, 24, 30

    def px(x):
        return left + (x - x0) / ((x1 - x0) or 1) * (width - left - right)

    def py(y):
        return top + (1 - y / y1) * (height - top - bottom)

    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart"><text x="{left}" y="16" class="ct">{html.escape(title)}</text>']
    for k in range(5):
        y = y1 * k / 4
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{py(y):.1f}" y2="{py(y):.1f}" class="grid"/>'
                     f'<text x="{left - 6}" y="{py(y) + 4:.1f}" class="ax" text-anchor="end">{y:,.0f}</text>')
    for x in sorted(set(xs)):
        parts.append(f'<text x="{px(x):.1f}" y="{height - 10}" class="ax" text-anchor="middle">{x:g}</text>')
    parts.append(f'<text x="{width - right}" y="{height - 10}" class="ax" text-anchor="end">min</text>'
                 f'<text x="8" y="{top + 4}" class="ax">{html.escape(ylabel)}</text>')
    for i, (label, color, pts) in enumerate(series):
        pts = [(x, y) for x, y in pts if y is not None]
        path = ' '.join(f'{"M" if j == 0 else "L"}{px(x):.1f},{py(y):.1f}' for j, (x, y) in enumerate(pts))
        parts.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{width - right - 4}" y="{top + 14 + 14 * i}" class="lg" text-anchor="end" '
                     f'fill="{color}">{html.escape(label)}</text>')
    parts.append('</svg>')
    return ''.join(parts)


def timeline(cases, parallel, key, side, title, ylabel):
    series = []
    for group in GROUPS:
        r = cases[(group, parallel)]
        pts = [((w['from_min'] + w['to_min']) / 2, (w[side][key].get('mean'))) for w in r['windows_5min']]
        series.append((group, COLORS[group], pts))
    return svg_lines(series, title, ylabel)


def main():
    cases, s1 = load()
    rows = {key: row(r) for key, r in cases.items()}
    s1r = s1['blog_s1_p256']
    s1w = s1r['send_window']

    perf = []
    for parallel in (32, 64, 128, 256):
        for group, name in GROUPS.items():
            x = rows[(group, parallel)]
            perf.append(
                f'<tr><td>{name}</td><td>p{parallel}</td><td>{fmt(x["out_win"])}</td><td>{fmt(x["per_card"], 2)}</td>'
                f'<td>{fmt(x["out_grace"])}</td><td>{fmt(x["ttft"])} / {fmt(x["ttft_p90"])}</td><td>{fmt(x["itl"])}</td>'
                f'<td>{x["done"]:,} / {x["cancel"]} / {x["err"]}</td></tr>')
    perf.append(
        f'<tr class="ref"><td>参照 S1 · 1P1D（P、D 各 PP2-TP8，分块 4096）</td><td>p256</td>'
        f'<td>{fmt(s1w["output_tok_s_est"])}</td><td>{fmt(s1w["output_tok_s_est"] / 32, 2)}</td>'
        f'<td>{fmt(s1r["aiperf"]["output_token_throughput"])}</td>'
        f'<td>{fmt(s1r["ttft_ms"]["mean"] / 1000)} / {fmt(s1r["ttft_ms"]["p90"] / 1000)}</td>'
        f'<td>{fmt(s1r["itl_ms"]["mean"])}</td><td>{s1r["lanes"]["profiling_completed"]:,} / '
        f'{s1r["lanes"]["profiling_cancelled"]} / {s1r["lanes"]["profiling_errors"]}</td></tr>')

    where = []
    for parallel in (32, 64, 128, 256):
        for group, name in GROUPS.items():
            x = rows[(group, parallel)]
            where.append(
                f'<tr><td>{name}</td><td>p{parallel}</td><td>{fmt(x["p_queue"])}</td><td>{fmt(x["p_prefill"])}</td>'
                f'<td>{fmt(x["p_wait"])}</td><td>{fmt(x["p_kv"], 2)}</td><td>{fmt(x["p_gpu"], 0)}%</td>'
                f'<td>{fmt(x["d_queue"])}</td><td>{lst(x["d_run"])}</td><td>{lst(x["d_wait"])}</td>'
                f'<td>{lst(x["d_kv"], 2)}</td><td>{lst(x["d_pre"], 0)}</td><td>{lst(x["d_gpu"], 0)}%</td></tr>')

    cap = []
    for group, name in GROUPS.items():
        x = rows[(group, 128)]
        kv = x['kv_tokens']
        p_tok = [v for k, v in kv.items() if k.startswith('p')]
        d_tok = [v for k, v in kv.items() if k.startswith('d')]
        cap.append(f'<tr><td>{name}</td><td>{len(p_tok)} × {fmt(p_tok[0] / 1e6, 2)}M</td>'
                   f'<td>{len(d_tok)} × {fmt(d_tok[0] / 1e6, 2)}M = {fmt(sum(d_tok) / 1e6, 2)}M</td>'
                   f'<td>{fmt(sum(d_tok) / 85000, 0)}</td></tr>')
    cap.append('<tr class="ref"><td>参照 S1（PP2-TP8 D）</td><td>1 × 10.79M</td><td>1 × 10.37M</td><td>122</td></tr>')

    reuse = []
    for parallel in (32, 64, 128, 256):
        for group, name in GROUPS.items():
            x = rows[(group, parallel)]
            reuse.append(f'<tr><td>{name}</td><td>p{parallel}</td><td>{fmt(x["p_comp"], 0)}</td>'
                         f'<td>{fmt(x["reuse"] * 100) + "%" if x["reuse"] is not None else "—"}</td>'
                         f'<td>{fmt(x["store"], 0)} / 700</td></tr>')

    smoke = []
    for group, name in GROUPS.items():
        bench = json.loads((HERE / 'data' / 'smoke' / f'chunk_bench_{group}.json').read_text())
        check = json.loads((HERE / 'data' / 'smoke' / f'smoke_{group}.json').read_text())
        summary = json.loads((HERE / 'data' / 'smoke' / f'summary_{group}.json').read_text())[0]
        cold = [bench['cold'][k]['median_s'] for k in ('16384', '65536', '131072')]
        hit = check['store_hit']
        smoke.append(
            f'<tr><td>{name}</td><td>{"通过" if not check["failures"] else html.escape(str(check["failures"]))}</td>'
            f'<td>{fmt(hit["P_delta"]["external_prefix_cache_hits_total"], 0)} / {fmt(hit["prompt_tokens"], 0)}</td>'
            f'<td>{lst(cold, 2)}</td><td>{fmt(bench["warm_prefix"]["median_s"], 2)}</td>'
            f'<td>{fmt(summary["itl_ms"]["mean"])}</td><td>{fmt(summary["lanes"]["warmup_seconds"] / summary["lanes"]["warmup_requests"])}</td></tr>')

    charts = ''.join([
        timeline(cases, 128, 'waiting_sum', 'decode', 'p128 · D 等待队列（各 D 之和）', 'req'),
        timeline(cases, 128, 'waiting_sum', 'prefill', 'p128 · P 等待队列（各 P 之和）', 'req'),
        timeline(cases, 256, 'waiting_sum', 'decode', 'p256 · D 等待队列（各 D 之和）', 'req'),
        timeline(cases, 128, 'kv_usage_mean', 'decode', 'p128 · D KV 占用（各 D 平均，0–1）', 'ratio'),
    ])
    a = rows[('A', 128)]
    b = rows[('B', 128)]
    c = rows[('C', 128)]
    body = (HERE / 'report_body.html').read_text(encoding='utf-8')
    out = body.format(
        perf=''.join(perf), where=''.join(where), smoke=''.join(smoke), cap=''.join(cap), reuse=''.join(reuse), charts=charts,
        a_pq=fmt(a['p_queue']), a_dq=fmt(a['d_queue']), a_d1pre=fmt(a['d_pre'][1], 0), a_d1wait=fmt(a['d_wait'][1]),
        a_d0kv=fmt(a['d_kv'][0], 2), a_d1kv=fmt(a['d_kv'][1], 2), a_out=fmt(a['out_win']),
        b_pq=fmt(b['p_queue']), b_dq=fmt(b['d_queue']), b_out=fmt(b['out_win']), b_pgpu=fmt(b['p_gpu'], 0),
        b_dpre=fmt(b['d_pre'][0], 0),
        c_out=fmt(c['out_win']), c_ttft=fmt(c['ttft']), c_drun=fmt(c['d_run'][0]), c_itl=fmt(c['itl']),
        a_ttft=fmt(a['ttft']), a_itl=fmt(a['itl']), s1_out=fmt(s1w['output_tok_s_est']),
    )
    (HERE / 'report_agentx_12node.html').write_text(out, encoding='utf-8')
    print('wrote', HERE / 'report_agentx_12node.html')


if __name__ == '__main__':
    main()
