#!/usr/bin/env python3
"""Render report_agentx_12node_main.html for PLAN_agentx_12node_main_baseline.md.

Inputs: data/main_formal/{summary,bn}_<label>_p<level>.json (setup/collect_main.sh),
data/main_smoke/ (smoke checks), the previous round's data/formal/summary_{A,B}.json
(headrb1_fix + NIXL) and the S1 summary as references, and an optional
report_main_notes.html (written conclusions, inserted above the tables).

Usage: build_main_report.py
"""

import glob
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data' / 'main_formal'
SMOKE = HERE / 'data' / 'main_smoke'
CONFIGS = {
    'A_base': ('2P2D baseline', 'EP8 · D 前缀缓存开 · FULL_DECODE_ONLY', '#2563eb'),
    'B_dpc0': ('2P2D · D 前缀缓存关', 'EP8 · D 前缀缓存关 · FULL_DECODE_ONLY', '#dc2626'),
    'C_ep0': ('2P2D · MoE-TP', 'P、D 都关 EP · D 前缀缓存开 · FULL_DECODE_ONLY', '#059669'),
    'A_fap': ('2P2D · FULL_AND_PIECEWISE', 'EP8 · D 前缀缓存开 · D cudagraph FULL_AND_PIECEWISE', '#7c3aed'),
    'B_3p1d': ('3P1D baseline', 'EP8 · D 前缀缓存开 · FULL_DECODE_ONLY', '#ea580c'),
    'C_base': ('2P2D baseline（C 组机器）', '同 A_base，p32 / p64', '#0891b2'),
}
TP = 8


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


def load_cases():
    cases = {}
    for path in sorted(glob.glob(str(DATA / 'summary_*_p*.json'))):
        match = re.search(r'summary_(.+)_p(\d+)\.json$', path)
        label, level = match.group(1), int(match.group(2))
        summary = json.loads(Path(path).read_text())[0]
        bn_path = DATA / f'bn_{label}_p{level}.json'
        bn = json.loads(bn_path.read_text())[0] if bn_path.exists() else None
        cases[(label, level)] = (summary, bn)
    return cases


def store_op(ops, name, field):
    return sum(v.get(field, 0.0) for k, v in (ops or {}).items() if k.startswith(f'{name}:'))


def perf_rows(cases):
    out = []
    for (label, level), (r, _) in cases.items():
        w = r.get('send_window') or {}
        lanes = r['lanes']
        win = w.get('output_tok_s_est')
        out.append(
            f'<tr><td>{CONFIGS.get(label, (label,))[0]}</td><td>p{level}</td><td>{html.escape(r["status"])}</td>'
            f'<td>{fmt(win)}</td><td>{fmt(win / 32 if win else None, 2)}</td>'
            f'<td>{fmt((r.get("aiperf") or {}).get("output_token_throughput"))}</td>'
            f'<td>{fmt((r["ttft_ms"].get("mean") or 0) / 1000)} / {fmt((r["ttft_ms"].get("p90") or 0) / 1000)}</td>'
            f'<td>{fmt(r["itl_ms"].get("mean"))} / {fmt(r["itl_ms"].get("p50"))}</td>'
            f'<td>{lanes.get("profiling_completed", 0):,} / {lanes.get("profiling_cancelled", 0)} / '
            f'{lanes.get("profiling_errors", 0)}</td>'
            f'<td>{fmt(lanes.get("warmup_seconds", 0) / 60, 0)} min</td></tr>')
    return ''.join(out)


def decode_rows(cases):
    out = []
    for (label, level), (r, _) in cases.items():
        w = r.get('send_window') or {}
        for name, x in (w.get('instances') or {}).items():
            if not name.startswith('d'):
                continue
            src = x.get('prompt_tokens_by_source') or {}
            ops = x.get('store_ops')
            kv_tokens = r['startup'][name]['kv_tokens']
            out.append(
                f'<tr><td>{CONFIGS.get(label, (label,))[0]}</td><td>p{level}</td><td>{name}</td>'
                f'<td>{fmt(min(kv_tokens) / 1e6, 2) if kv_tokens else "—"}M</td>'
                f'<td>{fmt(x["running"].get("mean"))} / {fmt(x["running"].get("max"), 0)}</td>'
                f'<td>{fmt(x["capacity_wait"].get("mean"))}</td><td>{fmt(x["deferred_wait"].get("mean"))}</td>'
                f'<td>{fmt(100 * (x["kv_usage"].get("mean") or 0), 0)}% / {fmt(100 * (x["kv_usage"].get("max") or 0), 0)}%</td>'
                f'<td>{fmt(x["gpu_util"].get("mean"), 0)}%</td><td>{fmt(x["preemptions"], 0)}</td>'
                f'<td>{fmt(src.get("local_compute", 0) / 1e3, 1)}K</td>'
                f'<td>{fmt(src.get("external_kv_transfer", 0) / 1e6, 2)}M</td>'
                f'<td>{fmt(src.get("local_cache_hit", 0) / 1e6, 2)}M</td>'
                f'<td>{fmt(store_op(ops, "lookup_exists", "total"), 0)}</td>'
                f'<td>{fmt(store_op(ops, "load_get", "total"), 0)} / {fmt(store_op(ops, "load_get", "bytes_total") / 1e9, 1)} GB</td>'
                f'<td>{fmt(x["generation_tokens"] / (w.get("seconds") or 1), 0)}</td></tr>')
    return ''.join(out)


def prefill_rows(cases):
    out = []
    for (label, level), (r, bn) in cases.items():
        w = r.get('send_window') or {}
        p = [v for k, v in (w.get('instances') or {}).items() if k.startswith('p')]
        if not p:
            continue
        mc = ((w.get('kv_transfer_log') or {}).get('prefill') or {}).get('MooncakeConnector', {})
        hw = w.get('handoff_wait') or {}
        wait_d = bn and sum(bn['series']['wait_d']) / len(bn['series']['wait_d'])
        failures = sum(v for v in r['kv_handoff'].values())
        failures += mc.get('failed_transfers', 0) + mc.get('failed_recvs', 0) + mc.get('expired_reqs', 0)
        p_store = sum(store_op(x.get('store_ops'), 'load_get', 'bytes_total') for x in p)
        out.append(
            f'<tr><td>{CONFIGS.get(label, (label,))[0]}</td><td>p{level}</td>'
            f'<td>{fmt(weighted(p, "request_queue_time"))}</td><td>{fmt(weighted(p, "request_prefill_time"))}</td>'
            f'<td>{" / ".join(fmt(x["waiting"].get("mean")) for x in p)}</td>'
            f'<td>{" / ".join(fmt(x["gpu_util"].get("mean"), 0) + "%" for x in p)}</td>'
            f'<td>{fmt(w.get("prefill_computed_tok_s"), 0)}</td>'
            f'<td>{fmt(100 * w["prefix_reuse_est"], 0) + "%" if w.get("prefix_reuse_est") is not None else "—"}</td>'
            f'<td>{fmt(p_store / 1e9, 0)}</td>'
            f'<td>{fmt(mc.get("transfers", 0) / TP, 0)} / {fmt(mc.get("gb"), 0)}</td><td>{fmt(failures, 0)}</td>'
            f'<td>{fmt((hw.get("p_done_after_recv_s") or {}).get("mean"))} / '
            f'{fmt((hw.get("p_done_after_recv_s") or {}).get("p90"))}</td>'
            f'<td>{fmt((hw.get("d_first_after_p_done_s") or {}).get("mean"), 2)} / '
            f'{fmt((hw.get("d_first_after_p_done_s") or {}).get("p90"), 2)}</td>'
            f'<td>{fmt(wait_d)}</td><td>{fmt(r["store"].get("peak_gb"), 0)}</td></tr>')
    return ''.join(out)


def reference_rows(cases):
    prev = {}
    for group, name in (('A', '上一轮 2P2D（Unified KV 分支 + NIXL，MoE-TP，D 无前缀缓存，D seqs 128）'),
                        ('B', '上一轮 3P1D（同上）')):
        path = HERE / 'data' / 'formal' / f'summary_{group}.json'
        if path.exists():
            for r in json.loads(path.read_text()):
                prev[(name, r['parallel'])] = r
    s1_path = HERE.parent / 'agentx_blog_4node_20261101' / 'data' / 's1' / 'summary.json'
    if s1_path.exists():
        for r in json.loads(s1_path.read_text()):
            if r['case'] == 'blog_s1_p256':
                prev[('参照 S1 · 1P1D（PP2-TP8 ×2，分块 4096）', 256)] = r
    rows = []
    for (name, level), r in sorted(prev.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        w = r['send_window']
        d = [v for k, v in w.get('instances', {}).items() if k.startswith('d')]
        pre = sum(x['preemptions'] for x in d) if d else None
        mine = [f'{CONFIGS[label][0]} {fmt(c[0]["send_window"]["output_tok_s_est"], 0)}'
                for (label, lv), c in cases.items() if lv == level and (c[0].get('send_window') or {}).get('output_tok_s_est')]
        rows.append(
            f'<tr><td>{name}</td><td>p{level}</td><td>{fmt(w["output_tok_s_est"])}</td>'
            f'<td>{fmt(r["ttft_ms"]["mean"] / 1000)}</td><td>{fmt(r["itl_ms"]["mean"])}</td>'
            f'<td>{r["lanes"]["profiling_completed"]:,} / {r["lanes"]["profiling_cancelled"]}</td>'
            f'<td>{fmt(pre, 0)}</td><td class="l">{html.escape("；".join(mine)) or "—"}</td></tr>')
    return ''.join(rows)


def smoke_rows():
    out = []
    for path in sorted(glob.glob(str(SMOKE / 'smoke_*.json'))):
        case = re.search(r'smoke_(.+)\.json$', path).group(1)
        check = json.loads(Path(path).read_text())
        bench = json.loads((SMOKE / f'chunk_bench_{case}.json').read_text())
        summary = json.loads((SMOKE / f'summary_{case}.json').read_text())[0]
        cold = ' / '.join(fmt(bench['cold'][k]['median_s'], 2) for k in ('16384', '65536', '131072'))
        mc = summary['kv_transfer_log']['prefill'].get('MooncakeConnector', {})
        hit = check['store_hit']
        out.append(
            f'<tr><td>{html.escape(case)}</td><td>{"通过" if not check["failures"] else html.escape(str(check["failures"]))}</td>'
            f'<td>{fmt(hit["P_delta"]["external_prefix_cache_hits_total"], 0)} / {hit["prompt_tokens"]:,}</td>'
            f'<td>{cold}</td><td>{fmt(bench["warm_prefix"]["median_s"], 2)}</td>'
            f'<td>{fmt(summary["send_window"]["output_tok_s_est"])}</td><td>{fmt(summary["itl_ms"]["mean"])}</td>'
            f'<td>{fmt(mc.get("transfers", 0) / TP, 0)} / {fmt(mc.get("failed_transfers", 0), 0)}</td></tr>')
    return ''.join(out)


def svg_lines(series, title, ylabel, height=230, width=620):
    """series: [(label, color, [(x, y)])]"""
    xs = [x for _, _, pts in series for x, _ in pts]
    ys = [y for _, _, pts in series for _, y in pts if y is not None]
    if not xs or not ys:
        return ''
    x0, x1, y1 = min(xs), max(xs), (max(ys) * 1.1) or 1
    left, right, top, bottom = 52, 12, 26, 30

    def px(x):
        return left + (x - x0) / ((x1 - x0) or 1) * (width - left - right)

    def py(y):
        return top + (1 - y / y1) * (height - top - bottom)

    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart"><text x="{left}" y="16" class="ct">{html.escape(title)}</text>']
    for k in range(5):
        y = y1 * k / 4
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{py(y):.1f}" y2="{py(y):.1f}" class="gl"/>'
                     f'<text x="{left - 6}" y="{py(y) + 4:.1f}" class="ax" text-anchor="end">{y:,.0f}</text>')
    step = max(1, round((x1 - x0) / 8))
    tick = x0
    while tick <= x1:
        parts.append(f'<text x="{px(tick):.1f}" y="{height - 10}" class="ax" text-anchor="middle">{tick:g}</text>')
        tick += step
    parts.append(f'<text x="{width - right}" y="{height - 10}" class="ax" text-anchor="end">min</text>'
                 f'<text x="6" y="{top - 4}" class="ax">{html.escape(ylabel)}</text>')
    for i, (label, color, pts) in enumerate(series):
        pts = [(x, y) for x, y in pts if y is not None]
        path = ' '.join(f'{"M" if j == 0 else "L"}{px(x):.1f},{py(y):.1f}' for j, (x, y) in enumerate(pts))
        parts.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.8"/>')
        parts.append(f'<text x="{width - right - 4}" y="{top + 12 + 13 * i}" class="lg" text-anchor="end" '
                     f'fill="{color}">{html.escape(label)}</text>')
    parts.append('</svg>')
    return ''.join(parts)


def bn_series(cases, level, key, reduce_cells=6):
    """One line per config at this level, the 10 s bn series averaged over 1-minute cells."""
    series = []
    for (label, lv), (_, bn) in cases.items():
        if lv != level or bn is None:
            continue
        values = bn['series'][key]
        pts = [(i * 10 / 60, sum(values[i:i + reduce_cells]) / len(values[i:i + reduce_cells]))
               for i in range(0, len(values), reduce_cells)]
        series.append((CONFIGS.get(label, (label, '', '#444'))[0], CONFIGS.get(label, ('', '', '#444'))[2], pts))
    return series


def charts(cases):
    levels = sorted({lv for _, lv in cases})
    out = []
    for level in levels:
        for key, title, unit in (('d_gen', 'D 生成 tok/s（各 D 之和）', 'tok/s'),
                                 ('d_kv_max', 'D KV 占用（最满的 D）', '%'),
                                 ('d_recompute', 'D 本地重算 prompt tok/s', 'tok/s'),
                                 ('wait_d', 'P 已完成 prefill、在等 D 的请求数（下界）', 'req'),
                                 ('d_run', 'D 运行请求数（各 D 之和）', 'req'),
                                 ('d_xfer_gb', 'P→D 传输 GB / 10 s', 'GB')):
            svg = svg_lines(bn_series(cases, level, key), f'p{level} · {title}', unit)
            if svg:
                out.append(f'<div class="card">{svg}</div>')
    return ''.join(out)


def main():
    cases = load_cases()
    notes_path = HERE / 'report_main_notes.html'
    notes = notes_path.read_text(encoding='utf-8') if notes_path.exists() else ''
    configs = ''.join(f'<tr><td>{name}</td><td class="l">{html.escape(desc)}</td></tr>'
                      for name, desc, _ in CONFIGS.values())
    page = f'''<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>AgentX 256K · DSv4 Pro 12 节点 · 原生 vLLM main（MooncakeConnector 交接 + store）baseline</title>
<style>
body {{ margin: 0; font-family: "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", system-ui, sans-serif;
       background: #f6f7f9; color: #22262e; line-height: 1.55; }}
header {{ background: #1f2532; color: #eef1f6; padding: 24px 32px 18px; }}
header h1 {{ margin: 0 0 6px; font-size: 20px; }} header .sub {{ color: #aab4c5; font-size: 13px; }}
main {{ max-width: 1320px; margin: 0 auto; padding: 20px 28px 48px; }}
h2 {{ font-size: 17px; margin: 26px 0 6px; }} p, li {{ font-size: 13.5px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; background: #fff; margin: 8px 0 4px; }}
th, td {{ border: 1px solid #e4e7ec; padding: 4px 7px; text-align: right; white-space: nowrap; }}
th {{ background: #f1f3f6; font-weight: 600; }} td:first-child, th:first-child, td.l {{ text-align: left; }}
td.l {{ white-space: normal; }}
.small {{ font-size: 12px; color: #6b7280; }} .scroll {{ overflow-x: auto; }}
.box {{ background: #fff; border: 1px solid #e4e7ec; border-radius: 10px; padding: 12px 16px; margin: 10px 0; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(440px, 1fr)); gap: 14px; }}
.card {{ background: #fff; border: 1px solid #e4e7ec; border-radius: 10px; padding: 8px 10px; }}
.chart {{ width: 100%; height: auto; }} .ct {{ font-size: 13px; font-weight: 600; fill: #22262e; }}
.ax {{ font-size: 10.5px; fill: #6b7280; }} .lg {{ font-size: 11px; font-weight: 600; }} .gl {{ stroke: #eceef2; }}
</style></head><body>
<header><h1>AgentX 256K · DSv4 Pro 12 节点 · 原生 vLLM main baseline（MooncakeConnector 交接 + Mooncake store）</h1>
<div class="sub">计划：PLAN_agentx_12node_main_baseline.md · 代码：本地 main = 上游 cc1d020d01 + 两处修正 ·
每组 4 台 32 卡 · 窗口 1800 s + grace 600 s · 分块 8192 · store 700 GB · D max-num-seqs 256</div></header>
<main>
{notes}
<h2>配置</h2>
<div class="box"><table><thead><tr><th>配置</th><th>说明</th></tr></thead><tbody>{configs}</tbody></table>
<p class="small">所有配置：P TP8 eager、prefix caching、max-num-seqs 128、MultiConnector[MooncakeStore kv_both, Mooncake kv_producer]；
D TP8、FLASHMLA_SPARSE_DSV4、Marlin MoE、MultiConnector[Mooncake kv_consumer, MooncakeStore kv_consumer]；
kv-cache-dtype fp8_ds_mla；代理按会话粘 P、按在途请求字节选 D。D 不写 decode KV（main 不支持）。</p></div>

<h2>吞吐与延迟</h2>
<div class="scroll"><table><thead><tr><th>配置</th><th>档</th><th>状态</th><th>窗口 tok/s</th><th>每卡</th><th>含 grace tok/s</th>
<th>TTFT 均值 / P90 s</th><th>ITL 均值 / P50 ms</th><th>完成 / 取消 / 错误</th><th>warmup</th></tr></thead>
<tbody>{perf_rows(cases)}</tbody></table></div>

<h2>D 侧：容量、抢占与恢复路径</h2>
<p class="small">本地重算 = D 的 <code>prompt_tokens_by_source{{source="local_compute"}}</code> 窗口增量（每个交接请求 D 本身也会算最后几个 token，量级为请求数 × 数个 token）；
KV 交接 = 从 P 收到的 token；store load = D 的 MooncakeStore <code>load_get</code> 次数与字节（被抢占请求的恢复路径）。</p>
<div class="scroll"><table><thead><tr><th>配置</th><th>档</th><th>D</th><th>KV token</th><th>运行 均值/峰值</th><th>capacity 等待</th>
<th>deferred（等 KV）</th><th>KV 均值/峰值</th><th>GPU</th><th>抢占</th><th>本地重算</th><th>KV 交接</th><th>本地前缀命中</th>
<th>store lookup</th><th>store load</th><th>生成 tok/s</th></tr></thead><tbody>{decode_rows(cases)}</tbody></table></div>

<h2>P 侧与 P→D 交接</h2>
<p class="small">P→D 请求数 = MooncakeConnector 成功传输次数 / TP（每个 TP worker 计一次）；P 返回距收到 = 代理收到请求到 P 返回 1 token 响应（P 排队 + prefill）；
D 首块距 P 返回 = P 完成到 D 流出首块（RDMA 写入 + D 调度）；“在等 D”下界 = P 首 token 计数 − D 首 token 计数 − D deferred（窗口均值）。</p>
<div class="scroll"><table><thead><tr><th>配置</th><th>档</th><th>P 排队 s</th><th>P prefill s</th><th>P 等待（各 P）</th><th>P GPU</th>
<th>P 新计算 tok/s</th><th>前缀复用估计</th><th>P store 加载 GB</th><th>P→D 请求 / GB</th><th>交接失败</th>
<th>P 返回距收到 均值/P90 s</th><th>D 首块距 P 返回 均值/P90 s</th><th>在等 D（下界）</th><th>store 峰值 GB</th></tr></thead>
<tbody>{prefill_rows(cases)}</tbody></table></div>

<h2>时间线</h2>
<p class="small">发送窗口内，10 s 采样按 1 分钟平均；x 轴为距窗口开始的分钟数。</p>
<div class="cards">{charts(cases)}</div>

<h2>参照</h2>
<p class="small">上一轮（同 12 台、同负载与窗口）用的是 Unified KV 分支 + NIXL 交接，D 被抢占后只能本地重算；最后一列为本轮同档位的窗口 tok/s。
25.181 参考报告（report_agentx_pd_store_pro_layouts_xnode，1P1D / 2P1D / 1P2D）的数据本机不可达，未列入。</p>
<div class="scroll"><table><thead><tr><th>参照</th><th>档</th><th>窗口 tok/s</th><th>TTFT 均值 s</th><th>ITL ms</th><th>完成 / 取消</th>
<th>D 抢占</th><th>本轮同档</th></tr></thead><tbody>{reference_rows(cases)}</tbody></table></div>

<h2>冒烟（三组并行，2P2D，16 并发 180 s）</h2>
<div class="scroll"><table><thead><tr><th>case</th><th>三项检查</th><th>store reset 后命中</th><th>P 冷 prefill 16K / 64K / 128K s</th>
<th>热前缀 64K+6K s</th><th>窗口 tok/s</th><th>ITL ms</th><th>P→D 请求 / 失败</th></tr></thead><tbody>{smoke_rows()}</tbody></table></div>
<p class="small">原始数据：各组头节点 <code>/dockerdata/ukv3m/agentx_repro/runs12n/main_formal/r{{1,2}}_{{A,B,C}}/</code>、<code>main_smoke/</code>；
汇总 JSON 在 <code>agentx_12node_20261103/data/main_formal/</code>；本页由 <code>build_main_report.py</code> 生成。</p>
</main></body></html>
'''
    out = HERE / 'report_agentx_12node_main.html'
    out.write_text(page, encoding='utf-8')
    print('wrote', out, len(page), 'cases', sorted(cases))


if __name__ == '__main__':
    main()
