#!/usr/bin/env python3
"""Render the three-mode AgentX report (PLAN_agentx_pro_3modes_2node.md) from the collected runs.

Usage: render_report.py DATA_DIR OUTPUT_HTML
DATA_DIR/<mode>/summary.json, store_report.json (one entry per case), t0/*.json.
"""

import html
import json
import sys
from pathlib import Path

MODES = [
    ('m1', '模式 1 · 原生 1P1D TP8', '#4e79a7'),
    ('m2', '模式 2 · 原生 PP2×TP4', '#59a14f'),
    ('m3', '模式 3 · unified KV PP2×TP4', '#e15759'),
]
LEVELS = (64, 128)
GPUS = 16
# Cases that ran but did not reach a stable working point (see notes 3.3).
UNSTABLE = {('m1', 128)}


def load(data: Path) -> dict:
    out = {}
    for key, _, _ in MODES:
        cases = {}
        summary = data / key / 'summary.json'
        stores = {}
        store_path = data / key / 'store_report.json'
        if store_path.exists():
            for entry in json.loads(store_path.read_text()):
                stores[entry['case']] = entry
        if summary.exists():
            for entry in json.loads(summary.read_text()):
                level = int(entry['case'].rsplit('_p', 1)[1])
                entry['store'] = stores.get(entry['case'], {})
                cases[level] = entry
        out[key] = cases
    return out


def g(entry: dict, *path, default=None):
    for key in path:
        if not isinstance(entry, dict) or key not in entry:
            return default
        entry = entry[key]
    return entry


def fmt(value, digits=1, suffix=''):
    if value is None:
        return '—'
    return f'{value:,.{digits}f}{suffix}'


def bar_chart(title: str, values: dict, unit: str, digits: int = 1) -> str:
    """values: mode -> [v_p64, v_p128]."""
    width, height, left, top, bottom = 520, 230, 46, 26, 34
    vmax = max((v for vs in values.values() for v in vs if v is not None), default=1) * 1.18 or 1
    group_w = (width - left - 10) / len(LEVELS)
    bar_w = group_w / (len(MODES) + 1)
    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart"><text x="{left}" y="16" class="ct">{html.escape(title)}</text>']
    for i in range(5):
        y = top + (height - top - bottom) * i / 4
        parts.append(f'<line x1="{left}" x2="{width - 10}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 6}" y="{y + 4:.1f}" class="ax" text-anchor="end">{vmax * (1 - i / 4):,.0f}</text>')
    for li, level in enumerate(LEVELS):
        x0 = left + li * group_w + bar_w / 2
        parts.append(f'<text x="{x0 + bar_w * len(MODES) / 2:.1f}" y="{height - 12}" class="ax" text-anchor="middle">p{level}</text>')
        for mi, (key, _, color) in enumerate(MODES):
            v = values.get(key, [None, None])[li]
            if v is None:
                continue
            h = (height - top - bottom) * v / vmax
            x = x0 + mi * bar_w
            y = height - bottom - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w * 0.86:.1f}" height="{h:.1f}" fill="{color}"/>')
            parts.append(f'<text x="{x + bar_w * 0.43:.1f}" y="{y - 4:.1f}" class="bv" text-anchor="middle">{v:,.{digits}f}</text>')
    parts.append(f'<text x="{width - 10}" y="16" class="ax" text-anchor="end">{html.escape(unit)}</text></svg>')
    return ''.join(parts)


def table(headers: list, rows: list) -> str:
    head = ''.join(f'<th>{h}</th>' for h in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows)
    return f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def main() -> None:
    data, output = Path(sys.argv[1]), Path(sys.argv[2])
    runs = load(data)
    t0 = json.loads((data / 't0.json').read_text()) if (data / 't0.json').exists() else []
    notes = (data / 'notes.html').read_text() if (data / 'notes.html').exists() else ''
    summary_html = (data / 'summary.html').read_text() if (data / 'summary.html').exists() else ''

    def series(*path, scale=1.0):
        return {key: [(g(runs[key].get(level, {}), *path) or 0) * scale if g(runs[key].get(level, {}), *path) is not None else None
                      for level in LEVELS] for key, _, _ in MODES}

    charts = ''.join([
        bar_chart('输出吞吐（AIPerf，含 grace）', series('aiperf', 'output_token_throughput'), 'tok/s'),
        bar_chart('发送窗口内输出吞吐（估计）', series('send_window', 'output_tok_s_est'), 'tok/s'),
        bar_chart('TTFT 均值', series('ttft_ms', 'mean', scale=1e-3), 's'),
        bar_chart('ITL 均值', series('itl_ms', 'mean'), 'ms'),
    ])

    main_rows, cap_rows, reuse_rows = [], [], []
    for key, name, _ in MODES:
        for level in LEVELS:
            e = runs[key].get(level)
            if not e:
                main_rows.append([name, f'p{level}'] + ['无效：P 端死锁（见 3.3）'] + [''] * 8)
                continue
            lanes = e.get('lanes', {})
            thr = g(e, 'aiperf', 'output_token_throughput')
            level_cell = f'p{level} †' if (key, level) in UNSTABLE else f'p{level}'
            main_rows.append([
                name, level_cell, fmt(thr), fmt(g(e, 'send_window', 'output_tok_s_est')),
                fmt(thr / GPUS if thr else None, 2),
                f"{fmt(g(e, 'ttft_ms', 'mean', default=0) / 1e3)} / {fmt(g(e, 'ttft_ms', 'p90', default=0) / 1e3)}",
                fmt(g(e, 'itl_ms', 'mean')),
                f"{e['profile_requests']} / {lanes.get('profiling_cancelled', '—')} / {lanes.get('profiling_errors', '—')}",
                fmt(g(e, 'send_window', 'client_inflight', 'mean')),
                fmt(lanes.get('warmup_seconds', 0) / 60, 0, ' min'),
                fmt(g(e, 'input_tokens', 'mean', default=0) / 1e3, 1, 'K'),
            ])
            w = e.get('send_window', {})
            st = e.get('startup', {})
            cap_rows.append([
                name, level_cell,
                f"{'/'.join(fmt(v, 2) for v in st.get('prefill', {}).get('kv_gib', []))} GiB · "
                f"{'/'.join(fmt(v / 1e6, 2) for v in st.get('prefill', {}).get('kv_tokens', []))}M",
                f"{'/'.join(fmt(v, 2) for v in st.get('decode', {}).get('kv_gib', []))} GiB · "
                f"{'/'.join(fmt(v / 1e6, 2) for v in st.get('decode', {}).get('kv_tokens', []))}M",
                f"{fmt(g(w, 'prefill', 'kv_usage', 'mean', default=0) * 100, 0)}% / {fmt(g(w, 'prefill', 'kv_usage', 'max', default=0) * 100, 0)}%",
                f"{fmt(g(w, 'decode', 'kv_usage', 'mean', default=0) * 100, 0)}% / {fmt(g(w, 'decode', 'kv_usage', 'max', default=0) * 100, 0)}%",
                f"{fmt(g(w, 'prefill', 'running', 'mean'))} / {fmt(g(w, 'prefill', 'capacity_wait', 'mean'))} / {fmt(g(w, 'prefill', 'deferred_wait', 'mean'))}",
                f"{fmt(g(w, 'decode', 'running', 'mean'))} / {fmt(g(w, 'decode', 'capacity_wait', 'mean'))} / {fmt(g(w, 'decode', 'deferred_wait', 'mean'))}",
                f"{fmt(g(e, 'prefill', 'preemptions'), 0)} / {fmt(g(e, 'decode', 'preemptions'), 0)}",
                f"{fmt(g(w, 'prefill', 'gpu_util', 'mean'), 0)}% / {fmt(g(w, 'decode', 'gpu_util', 'mean'), 0)}%",
            ])
            pt = w.get('prefill_tokens', {})
            ops = g(e, 'store', 'send_window_store_ops', default={}) or {}
            load_gb = sum(v.get('bytes_total', 0) for k, v in ops.items() if k.startswith('load_get')) / 1e9
            put_gb = sum(v.get('bytes_total', 0) for k, v in ops.items() if k.startswith('save_put')) / 1e9
            queries = pt.get('queries') or 0
            if (key, level) in UNSTABLE:
                # Each forced release re-queries the prefix, inflating the counters.
                reuse_rows.append([name, level_cell, '前缀计数失真（安全阀反复释放与重查）'] + [''] * 5
                                  + [fmt(g(e, 'store', 'store', 'peak_gb'), 1)])
                continue
            reuse_rows.append([
                name, f'p{level}',
                fmt(100 * (pt.get('gpu_hit_ratio') or 0)), fmt(100 * (pt.get('cpu_hit_ratio') or 0)),
                fmt(100 * pt.get('computed', 0) / queries if queries else None),
                fmt(pt.get('computed_tok_s'), 0),
                fmt(load_gb, 1), fmt(put_gb, 1),
                fmt(g(e, 'store', 'store', 'peak_gb'), 1),
            ])

    t0_rows = [[r['layout'], r['item'], fmt(r['s8k'], 2), fmt(r['s4k'], 2), f"{100 * (r['s4k'] / r['s8k'] - 1):+.1f}%"] for r in t0]

    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>双机完整 DSv4 Pro：三种 P/D 布局的 AgentX p64 / p128</title>
<style>
body{{font:14px/1.6 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1200px;margin:24px auto;padding:0 20px;color:#1f2328}}
h1{{font-size:22px}} h2{{font-size:18px;border-bottom:1px solid #d0d7de;padding-bottom:4px;margin-top:32px}} h3{{font-size:15px}}
table{{border-collapse:collapse;margin:10px 0;font-size:13px}} th,td{{border:1px solid #d0d7de;padding:4px 8px;text-align:right}}
th{{background:#f6f8fa}} td:first-child,td:nth-child(2){{text-align:left}}
.charts{{display:grid;grid-template-columns:1fr 1fr;gap:12px}} .chart{{width:100%;background:#fff;border:1px solid #eaeef2}}
.ct{{font-size:13px;font-weight:600}} .ax{{font-size:11px;fill:#57606a}} .bv{{font-size:10px;fill:#1f2328}} .grid{{stroke:#eaeef2}}
.legend span{{display:inline-block;margin-right:16px}} .legend i{{display:inline-block;width:12px;height:12px;margin-right:4px;vertical-align:-1px}}
.box{{background:#f6f8fa;border-left:4px solid #0969da;padding:8px 14px;margin:12px 0}} code{{background:#f6f8fa;padding:1px 4px;border-radius:3px}}
</style></head><body>
<h1>双机完整 DeepSeek V4 Pro：三种 P/D 布局的 AgentX p64 / p128</h1>
<p>AgentX 256K（AIPerf 0.12.0 <code>inferencex-agentx-mvp</code>，seed 42，thinking=high，1800 s 发送窗口 + 600 s grace，每档全栈重启、store 清空）·
Mooncake store 全局 600 GB · chunked prefill 8192 · 模式 1/2 用 <code>headrb1_fix</code>（<code>headrb1</code> + 调度器死锁修复），模式 3 用 <code>headrb1</code> · 2026-10-31 / 11-01</p>
{summary_html}
<div class="legend">{''.join(f'<span><i style="background:{c}"></i>{n}</span>' for _, n, c in MODES)}</div>
<div class="charts">{charts}</div>
<h2>主结果</h2>
{table(['模式', '档位', '输出 tok/s（含 grace）', '窗口内估计 tok/s', '每卡 tok/s', 'TTFT 均值 / p90（s）', 'ITL 均值（ms）', '完成 / 取消 / 错误', '客户端在途均值', 'warmup', '输入均值'], main_rows)}
<p>每卡吞吐按两台机器 16 张卡计。取消数为 grace 结束时仍未完成而被 AIPerf 取消的请求，不计入 TTFT/ITL，取消多的档位 TTFT 是下界。</p>
<h2>容量、占用与瓶颈</h2>
{table(['模式', '档位', 'P 每卡 KV（启动，各阶段）', 'D 每卡 KV（启动，各阶段）', 'P KV 占用 均值/峰值', 'D KV 占用 均值/峰值', 'P 运行 / 容量排队 / 等 store', 'D 运行 / 容量排队 / 等 KV', '抢占 P / D', 'GPU 利用率 P / D'], cap_rows)}
<p>KV token 数是 vLLM 启动日志的 <code>GPU KV cache size</code>，unified KV 的分块布局与原生不同，token 数只在同一模式内可比，GiB 可跨模式比较。
队列与占用均为 30 分钟发送窗口内的 1 Hz 采样均值。</p>
<h2>前缀复用与 store</h2>
{table(['模式', '档位', 'P GPU 前缀命中 %', 'P store 命中 %', 'P 新计算 %', 'P 新计算 tok/s', 'store 读 GB（窗口）', 'store 写 GB（窗口）', 'store 峰值 GB'], reuse_rows)}
<h2>T0：chunked prefill 分块 8192 vs 4096（单请求，直发 P）</h2>
{table(['布局', '负载', '8192（s）', '4096（s）', '变化'], t0_rows)}
{notes}
</body></html>"""
    output.write_text(page, encoding='utf-8')
    print(f'wrote {output}')


if __name__ == '__main__':
    main()
