#!/usr/bin/env python3
"""Render the four-host blog-layout AgentX report (PLAN_agentx_pro_blog_layouts_4node.md).

Usage: render_report.py DATA_DIR OUTPUT_HTML
DATA_DIR/s1/summary.json + store_report.json (S1 cases), smoke/chunk_bench.json,
ref_m1.json / ref_m2.json (+ *_store.json) and ref_t0_*.json from the 10-31 report,
principles.html / notes.html (hand-written sections).
"""

import html
import json
import sys
from pathlib import Path

# key, label, GPUs, color
SERIES = [
    ('s1', 'S1 · P PP2-TP8 + D PP2-TP8（4 机）', 32, '#e15759'),
    ('m2', 'M2 · 原生 PP2×TP4 1P1D（2 机）', 16, '#59a14f'),
    ('m1', 'M1 · 原生 TP8 1P1D（2 机）', 16, '#4e79a7'),
]
LEVELS = (64, 128, 256, 512)
# No stable working point in the 10-31 report (stall valve releases), reference only.
UNSTABLE = {('m1', 128)}


def load(data: Path) -> dict:
    files = {'s1': ('s1/summary.json', 's1/store_report.json'),
             'm1': ('ref_m1.json', 'ref_m1_store.json'), 'm2': ('ref_m2.json', 'ref_m2_store.json')}
    out = {}
    for key, (summary, store) in files.items():
        stores = {e['case']: e for e in json.loads((data / store).read_text())} if (data / store).exists() else {}
        cases = {}
        if (data / summary).exists():
            for entry in json.loads((data / summary).read_text()):
                entry['store'] = stores.get(entry['case'], {})
                cases[int(entry['case'].rsplit('_p', 1)[1])] = entry
        out[key] = cases
    return out


def g(entry, *path, default=None):
    for key in path:
        if not isinstance(entry, dict) or key not in entry:
            return default
        entry = entry[key]
    return entry


def fmt(value, digits=1, suffix=''):
    if value is None:
        return '—'
    return f'{value:,.{digits}f}{suffix}'


def table(headers: list, rows: list) -> str:
    head = ''.join(f'<th>{h}</th>' for h in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows)
    return f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def bar_chart(title: str, values: dict, unit: str, digits: int = 1) -> str:
    """values: series key -> {level: value}; only levels some series has are drawn."""
    levels = [lv for lv in LEVELS if any(values.get(k, {}).get(lv) is not None for k, *_ in SERIES)]
    width, height, left, top, bottom = 560, 230, 50, 26, 34
    vmax = max((v for vs in values.values() for v in vs.values() if v is not None), default=1) * 1.18 or 1
    group_w = (width - left - 10) / max(1, len(levels))
    bar_w = group_w / (len(SERIES) + 1)
    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart"><text x="{left}" y="16" class="ct">{html.escape(title)}</text>']
    for i in range(5):
        y = top + (height - top - bottom) * i / 4
        parts.append(f'<line x1="{left}" x2="{width - 10}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 6}" y="{y + 4:.1f}" class="ax" text-anchor="end">{vmax * (1 - i / 4):,.0f}</text>')
    for li, level in enumerate(levels):
        x0 = left + li * group_w + bar_w / 2
        parts.append(f'<text x="{x0 + bar_w * len(SERIES) / 2:.1f}" y="{height - 12}" class="ax" '
                     f'text-anchor="middle">p{level}</text>')
        for si, (key, _, _, color) in enumerate(SERIES):
            v = values.get(key, {}).get(level)
            if v is None:
                continue
            h = (height - top - bottom) * v / vmax
            x = x0 + si * bar_w
            y = height - bottom - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w * 0.86:.1f}" height="{h:.1f}" fill="{color}"/>')
            parts.append(f'<text x="{x + bar_w * 0.43:.1f}" y="{y - 4:.1f}" class="bv" '
                         f'text-anchor="middle">{v:,.{digits}f}</text>')
    parts.append(f'<text x="{width - 10}" y="16" class="ax" text-anchor="end">{html.escape(unit)}</text></svg>')
    return ''.join(parts)


def main() -> None:
    data, output = Path(sys.argv[1]), Path(sys.argv[2])
    runs = load(data)
    principles = (data / 'principles.html').read_text() if (data / 'principles.html').exists() else ''
    notes = (data / 'notes.html').read_text() if (data / 'notes.html').exists() else ''
    gpus = {key: n for key, _, n, _ in SERIES}

    def series(*path, scale=1.0, per_gpu=False):
        out = {}
        for key, *_ in SERIES:
            out[key] = {}
            for level, entry in runs[key].items():
                v = g(entry, *path)
                if v is not None:
                    out[key][level] = v * scale / (gpus[key] if per_gpu else 1)
        return out

    charts = ''.join([
        bar_chart('输出吞吐（AIPerf，含 grace）', series('aiperf', 'output_token_throughput'), 'tok/s'),
        bar_chart('每卡输出吞吐（含 grace）', series('aiperf', 'output_token_throughput', per_gpu=True), 'tok/s/GPU', 2),
        bar_chart('TTFT 均值', series('ttft_ms', 'mean', scale=1e-3), 's'),
        bar_chart('ITL 均值', series('itl_ms', 'mean'), 'ms'),
    ])

    main_rows, cap_rows, reuse_rows = [], [], []
    for key, name, n_gpu, _ in SERIES:
        for level in sorted(runs[key]):
            e = runs[key][level]
            lanes = e.get('lanes', {})
            thr = g(e, 'aiperf', 'output_token_throughput')
            win = g(e, 'send_window', 'output_tok_s_est')
            level_cell = f'p{level} †' if (key, level) in UNSTABLE else f'p{level}'
            main_rows.append([
                name, level_cell, fmt(thr), fmt(win), fmt(thr / n_gpu if thr else None, 2),
                fmt(win / n_gpu if win else None, 2),
                f"{fmt(g(e, 'ttft_ms', 'mean', default=0) / 1e3)} / {fmt(g(e, 'ttft_ms', 'p90', default=0) / 1e3)}",
                f"{fmt(g(e, 'itl_ms', 'mean'))} / {fmt(g(e, 'itl_ms', 'p90'))}",
                f"{e['profile_requests']} / {lanes.get('profiling_cancelled', '—')} / {lanes.get('profiling_errors', '—')}",
                fmt(g(e, 'send_window', 'client_inflight', 'mean')),
                fmt(lanes.get('warmup_seconds', 0) / 60, 0, ' min'),
                fmt(g(e, 'input_tokens', 'mean', default=0) / 1e3, 1, 'K'),
            ])
            w = e.get('send_window', {})
            st = e.get('startup', {})
            cap_rows.append([
                name, level_cell,
                f"{'/'.join(fmt(v, 1) for v in st.get('prefill', {}).get('kv_gib', []))} GiB · "
                f"{'/'.join(fmt(v / 1e6, 2) for v in st.get('prefill', {}).get('kv_tokens', []))}M",
                f"{'/'.join(fmt(v, 1) for v in st.get('decode', {}).get('kv_gib', []))} GiB · "
                f"{'/'.join(fmt(v / 1e6, 2) for v in st.get('decode', {}).get('kv_tokens', []))}M",
                f"{fmt(g(w, 'prefill', 'kv_usage', 'mean', default=0) * 100, 0)}% / "
                f"{fmt(g(w, 'prefill', 'kv_usage', 'max', default=0) * 100, 0)}%",
                f"{fmt(g(w, 'decode', 'kv_usage', 'mean', default=0) * 100, 0)}% / "
                f"{fmt(g(w, 'decode', 'kv_usage', 'max', default=0) * 100, 0)}%",
                f"{fmt(g(w, 'prefill', 'running', 'mean'))} / {fmt(g(w, 'prefill', 'capacity_wait', 'mean'))} / "
                f"{fmt(g(w, 'prefill', 'deferred_wait', 'mean'))}",
                f"{fmt(g(w, 'decode', 'running', 'mean'))} / {fmt(g(w, 'decode', 'capacity_wait', 'mean'))} / "
                f"{fmt(g(w, 'decode', 'deferred_wait', 'mean'))}",
                f"{fmt(g(e, 'prefill', 'preemptions'), 0)} / {fmt(g(e, 'decode', 'preemptions'), 0)}",
                f"{fmt(g(w, 'prefill', 'gpu_util', 'mean'), 0)}% / {fmt(g(w, 'decode', 'gpu_util', 'mean'), 0)}%",
            ])
            pt = w.get('prefill_tokens', {})
            ops = g(e, 'store', 'send_window_store_ops', default={}) or {}
            load_gb = sum(v.get('bytes_total', 0) for k, v in ops.items() if k.startswith('load_get')) / 1e9
            put_gb = sum(v.get('bytes_total', 0) for k, v in ops.items() if k.startswith('save_put')) / 1e9
            queries = pt.get('queries') or 0
            reuse_rows.append([
                name, level_cell,
                fmt(100 * (pt.get('gpu_hit_ratio') or 0)), fmt(100 * (pt.get('cpu_hit_ratio') or 0)),
                fmt(100 * pt.get('computed', 0) / queries if queries else None),
                fmt(pt.get('computed_tok_s'), 0),
                fmt(load_gb, 1), fmt(put_gb, 1),
                f"{fmt(g(e, 'store', 'store', 'peak_gb'), 1)} / {fmt(g(e, 'store', 'store', 'capacity_gb'), 0)}",
            ])

    bench = json.loads((data / 'smoke' / 'chunk_bench.json').read_text())
    refs = {name: json.loads((data / f'ref_t0_{name}_8k.json').read_text()) for name in ('tp8', 'pp2')}
    bench_rows = []
    for length in ('16384', '65536', '131072'):
        bench_rows.append([f'冷 prefill {int(length) // 1024}K', fmt(bench['cold'][length]['median_s'], 2),
                           fmt(refs['pp2']['cold'][length]['median_s'], 2), fmt(refs['tp8']['cold'][length]['median_s'], 2)])
    bench_rows.append(['热前缀 64K + 6K', fmt(bench['warm_prefix']['median_s'], 2),
                       fmt(refs['pp2']['warm_prefix']['median_s'], 2), fmt(refs['tp8']['warm_prefix']['median_s'], 2)])

    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>四机 DSv4 Pro：LMSYS H20 博客 P/D 布局（S1）AgentX p256 / p512</title>
<style>
body{{font:14px/1.6 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1240px;margin:24px auto;padding:0 20px;color:#1f2328}}
h1{{font-size:22px}} h2{{font-size:18px;border-bottom:1px solid #d0d7de;padding-bottom:4px;margin-top:32px}} h3{{font-size:15px}}
table{{border-collapse:collapse;margin:10px 0;font-size:13px}} th,td{{border:1px solid #d0d7de;padding:4px 8px;text-align:right}}
th{{background:#f6f8fa}} td:first-child,td:nth-child(2){{text-align:left}}
.charts{{display:grid;grid-template-columns:1fr 1fr;gap:12px}} .chart{{width:100%;background:#fff;border:1px solid #eaeef2}}
.ct{{font-size:13px;font-weight:600}} .ax{{font-size:11px;fill:#57606a}} .bv{{font-size:10px;fill:#1f2328}} .grid{{stroke:#eaeef2}}
.legend span{{display:inline-block;margin-right:16px}} .legend i{{display:inline-block;width:12px;height:12px;margin-right:4px;vertical-align:-1px}}
.box{{background:#f6f8fa;border-left:4px solid #0969da;padding:8px 14px;margin:12px 0}} code{{background:#f6f8fa;padding:1px 4px;border-radius:3px}}
</style></head><body>
<h1>四机 DeepSeek V4 Pro：LMSYS H20 博客 P/D 布局（S1）在 AgentX p256 / p512 下的表现</h1>
<p>AgentX 256K（AIPerf 0.12.0 <code>inferencex-agentx-mvp</code>，seed 42，thinking=high，S1 为 1200 s 发送窗口 + 600 s grace；M1 / M2 为 1800 s + 600 s）·
S1：P、D 各 PP2-TP8（MoE-TP8，无 EP），chunked prefill 4096，store p256 600 GB / p512 2×600 GB · 树 <code>headrb1_fix</code> · 2026-11-01</p>
{principles}
<div class="legend">{''.join(f'<span><i style="background:{c}"></i>{n}</span>' for _, n, _, c in SERIES)}</div>
<div class="charts">{charts}</div>
<h2>主结果</h2>
{table(['部署', '档位', '输出 tok/s（含 grace）', '窗口内估计 tok/s', '每卡 tok/s（含 grace）', '每卡 tok/s（窗口）',
        'TTFT 均值 / p90（s）', 'ITL 均值 / p90（ms）', '完成 / 取消 / 错误', '客户端在途均值', 'warmup', '输入均值'], main_rows)}
<p>每卡吞吐：S1 按 32 张卡（P 16 + D 16），M1 / M2 按 16 张卡。S1 的发送窗口为 1200 s，M1 / M2 为 1800 s，“含 grace”的吞吐受窗口长度影响，
跨部署比较以“窗口内估计”为主。取消数为 grace 结束时仍未完成的请求，不计入 TTFT / ITL。M1 / M2 为 10-31 报告的数据（分块 8192）；
† M1 p128 在该报告中没有稳定工作点，仅作参照。</p>
<h2>容量、占用与瓶颈</h2>
{table(['部署', '档位', 'P 每卡 KV（启动，各阶段）', 'D 每卡 KV（启动，各阶段）', 'P KV 占用 均值/峰值', 'D KV 占用 均值/峰值',
        'P 运行 / 容量排队 / 等 store', 'D 运行 / 容量排队 / 等 KV', '抢占 P / D', 'GPU 利用率 P / D'], cap_rows)}
<p>队列与占用均为发送窗口内的 1 Hz 采样均值；KV token 数取自 vLLM 启动日志的 <code>GPU KV cache size</code>。</p>
<h2>前缀复用与 store</h2>
{table(['部署', '档位', 'P GPU 前缀命中 %', 'P store 命中 %', 'P 新计算 %', 'P 新计算 tok/s', 'store 读 GB（窗口）',
        'store 写 GB（窗口）', 'store 峰值 / 容量 GB'], reuse_rows)}
<h2>单请求 prefill（直发 P，冒烟时测）</h2>
{table(['负载', 'S1 P：PP2-TP8，分块 4096（s）', 'M2 P：PP2×TP4，分块 8192（s）', 'M1 P：TP8，分块 8192（s）'], bench_rows)}
{notes}
</body></html>"""
    output.write_text(page, encoding='utf-8')
    print(f'wrote {output}')


if __name__ == '__main__':
    main()
