#!/usr/bin/env python3
"""Build the Q2/Q3 decode-performance HTML report (static inline SVG charts).

Usage: make_report_q2q3.py Q2_DATA.json Q3_RUNS.json OUT.html [EXTRA_Q3.json]
"""

import html
import json
import math
import sys

PALETTE = {'schedule': '#e15759', 'free': '#f28e2b', 'worker': '#4e79a7', 'other': '#8c8c8c'}
CLS_LABEL = {'schedule': '新请求准入（schedule）', 'free': '请求释放（transfer 完成后）',
             'worker': '等 worker（PP/TP 阻塞）', 'other': '其他'}
RUN_COLOR = {'e1': '#b07aa1', 'e3': '#e15759', 'e2': '#59a14f'}
RUN_LABEL = {'e1': 'e1 模式 3（P 崩溃前 11.75 分钟）', 'e3': 'e3 模式 3（去掉 filelock 钩子）', 'e2': 'e2 模式 2 原生'}


def esc(s):
    return html.escape(str(s))


def fmt(v, nd=2):
    if v is None:
        return '—'
    if isinstance(v, float):
        return f'{v:.{nd}f}'
    return str(v)


# ---------------------------------------------------------------- SVG helpers
def svg_open(w, h):
    return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" font-family="inherit">'


def legend(items):
    return '<div class="legend">' + ''.join(
        f'<span><i style="background:{c}"></i>{esc(n)}</span>' for n, c in items) + '</div>'


def bar_h(rows, series, unit='ms', label_w=210, width=620, row_h=24, nd=2, total=True, vmax=None):
    """Horizontal stacked bars. rows: labels; series: [(name, color, values)]."""
    h = 16 + row_h * len(rows) + 22
    plot_w = width - label_w - 70
    totals = [sum(s[2][i] or 0 for s in series) for i in range(len(rows))]
    vmax = vmax or (max(totals) * 1.05 if totals and max(totals) > 0 else 1)
    out = [svg_open(width, h)]
    for k in range(5):
        v = vmax * k / 4
        x = label_w + plot_w * k / 4
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="10" y2="{h - 20}" stroke="#eceff4"/>')
        out.append(f'<text x="{x:.1f}" y="{h - 6}" text-anchor="middle" font-size="10" fill="#8a919d">{v:.{0 if vmax >= 20 else 1}f}</text>')
    for i, label in enumerate(rows):
        y = 14 + i * row_h
        out.append(f'<text x="{label_w - 6}" y="{y + row_h * 0.6:.1f}" text-anchor="end" font-size="11.5" fill="#2b3038">{esc(label)}</text>')
        x = label_w
        for name, color, vals in series:
            v = vals[i] or 0
            if v <= 0:
                continue
            w = plot_w * v / vmax
            out.append(f'<rect x="{x:.1f}" y="{y + 3}" width="{max(w, 0.6):.1f}" height="{row_h - 8}" fill="{color}" rx="2">'
                       f'<title>{esc(label)} · {esc(name)}: {v:.{nd}f} {unit}</title></rect>')
            x += w
        if total:
            out.append(f'<text x="{x + 4:.1f}" y="{y + row_h * 0.6:.1f}" font-size="11" fill="#2b3038">{totals[i]:.{nd}f}</text>')
    out.append('</svg>')
    return ''.join(out)


def bar_v_grouped(cats, series, unit='ms', width=620, height=270, nd=1, vmin=0.0):
    L, R, T, B = 46, 12, 14, 46
    vmax = max(v for s in series for v in s[2] if v is not None) * 1.08
    pw, ph = width - L - R, height - T - B
    y = lambda v: T + ph * (1 - (v - vmin) / (vmax - vmin))
    out = [svg_open(width, height)]
    for k in range(5):
        v = vmin + (vmax - vmin) * k / 4
        out.append(f'<line x1="{L}" x2="{width - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#eceff4"/>')
        out.append(f'<text x="{L - 4}" y="{y(v) + 3:.1f}" text-anchor="end" font-size="10" fill="#8a919d">{v:.0f}</text>')
    gw = pw / len(cats)
    bw = gw * 0.72 / len(series)
    for i, c in enumerate(cats):
        x0 = L + gw * i + gw * 0.14
        for j, (name, color, vals) in enumerate(series):
            v = vals[i]
            if v is None:
                continue
            x = x0 + j * bw
            out.append(f'<rect x="{x:.1f}" y="{y(v):.1f}" width="{bw - 2:.1f}" height="{y(vmin) - y(v):.1f}" fill="{color}" rx="2">'
                       f'<title>{esc(c)} · {esc(name)}: {v:.{nd}f} {unit}</title></rect>')
            out.append(f'<text x="{x + bw / 2 - 1:.1f}" y="{y(v) - 3:.1f}" text-anchor="middle" font-size="10" fill="#2b3038">{v:.{nd}f}</text>')
        out.append(f'<text x="{L + gw * i + gw / 2:.1f}" y="{height - 26}" text-anchor="middle" font-size="11" fill="#2b3038">{esc(c)}</text>')
    out.append('</svg>')
    return ''.join(out)


def line_chart(xlabels, series, width=620, height=280, logy=False, yunit='', xtick_every=1, ymin=None, ymax=None,
               xtitle=''):
    L, R, T, B = 52, 14, 14, 40
    vals = [v for s in series for v in s[2] if v is not None and (v > 0 or not logy)]
    lo = ymin if ymin is not None else (min(vals) if logy else 0)
    hi = ymax if ymax is not None else max(vals) * (1.3 if logy else 1.08)
    pw, ph = width - L - R, height - T - B
    if logy:
        llo, lhi = math.log10(lo), math.log10(hi)
        y = lambda v: T + ph * (1 - (math.log10(max(v, lo)) - llo) / (lhi - llo))
    else:
        y = lambda v: T + ph * (1 - (v - lo) / (hi - lo))
    n = len(xlabels)
    x = lambda i: L + pw * (i / max(1, n - 1))
    out = [svg_open(width, height)]
    if logy:
        ticks = []
        e = math.floor(llo)
        while 10 ** e <= hi:
            for m in (1, 2, 5):
                v = m * 10 ** e
                if lo <= v <= hi:
                    ticks.append(v)
            e += 1
    else:
        ticks = [lo + (hi - lo) * k / 4 for k in range(5)]
    for v in ticks:
        out.append(f'<line x1="{L}" x2="{width - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#eceff4"/>')
        lab = f'{v:g}' if logy else f'{v:.{0 if hi >= 20 else 2}f}'
        out.append(f'<text x="{L - 4}" y="{y(v) + 3:.1f}" text-anchor="end" font-size="10" fill="#8a919d">{lab}</text>')
    for i, lab in enumerate(xlabels):
        if i % xtick_every == 0 or (i == n - 1 and i % xtick_every >= xtick_every / 2):
            out.append(f'<text x="{x(i):.1f}" y="{height - 22}" text-anchor="middle" font-size="10" fill="#5b6472">{esc(lab)}</text>')
    if xtitle:
        out.append(f'<text x="{L + pw / 2:.1f}" y="{height - 6}" text-anchor="middle" font-size="10.5" fill="#7a828e">{esc(xtitle)}</text>')
    for name, color, vs in series:
        pts = [(x(i), y(v)) for i, v in enumerate(vs) if v is not None]
        out.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="none" stroke="{color}" stroke-width="1.8"/>')
        for i, v in enumerate(vs):
            if v is None:
                continue
            out.append(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="2.6" fill="{color}"><title>{esc(name)} · {esc(xlabels[i])}: {v:g} {yunit}</title></circle>')
    out.append('</svg>')
    return ''.join(out)


def stacked_timeline(tl, keys, width=620, height=240, ymax=None, line_key='mean_ms'):
    L, R, T, B = 46, 46, 12, 34
    pw, ph = width - L - R, height - T - B
    n = max(m['min'] for m in tl) + 1
    tops = [sum(m['excess'].get(k, 0) for k in keys) for m in tl]
    ymax = ymax or max(tops + [1]) * 1.1
    means = [m[line_key] for m in tl]
    lmax = max(means) * 1.1
    y = lambda v: T + ph * (1 - v / ymax)
    y2 = lambda v: T + ph * (1 - v / lmax)
    bw = pw / n
    out = [svg_open(width, height)]
    for k in range(5):
        v = ymax * k / 4
        out.append(f'<line x1="{L}" x2="{width - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#eceff4"/>')
        out.append(f'<text x="{L - 4}" y="{y(v) + 3:.1f}" text-anchor="end" font-size="10" fill="#8a919d">{v:.0f}</text>')
        out.append(f'<text x="{width - R + 4}" y="{y2(lmax * k / 4) + 3:.1f}" font-size="10" fill="#7a5c99">{lmax * k / 4:.0f}</text>')
    for m in tl:
        i = m['min']
        acc = 0
        for k in keys:
            v = m['excess'].get(k, 0)
            if v <= 0:
                continue
            out.append(f'<rect x="{L + i * bw + 0.5:.1f}" y="{y(acc + v):.1f}" width="{max(bw - 1, 0.8):.1f}" height="{y(acc) - y(acc + v):.1f}" '
                       f'fill="{PALETTE[k]}"><title>第 {m["min"]} 分钟 · {CLS_LABEL[k]}: {v:.1f} ms/步（批 {m["batch"]}）</title></rect>')
            acc += v
        if i % 5 == 0:
            out.append(f'<text x="{L + i * bw + bw / 2:.1f}" y="{height - 16}" text-anchor="middle" font-size="10" fill="#5b6472">{m["min"]}′</text>')
    pts = ' '.join(f'{L + m["min"] * bw + bw / 2:.1f},{y2(m[line_key]):.1f}' for m in tl)
    out.append(f'<polyline points="{pts}" fill="none" stroke="#7a5c99" stroke-width="1.5" stroke-dasharray="4 3"/>')
    out.append('</svg>')
    return ''.join(out)


def table(headers, rows, cls=''):
    out = [f'<table class="{cls}"><thead><tr>' + ''.join(f'<th>{h}</th>' for h in headers) + '</tr></thead><tbody>']
    for r in rows:
        out.append('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>')
    out.append('</tbody></table>')
    return ''.join(out)


def card(title, unit, body, extra=''):
    return f'<div class="card" {extra}><h3>{title}</h3><div class="unit">{unit}</div>{body}</div>'


CSS = """
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", system-ui, sans-serif;
         background: #f6f7f9; color: #22262e; line-height: 1.6; }
  header { background: #1f2532; color: #eef1f6; padding: 28px 32px 20px; }
  header h1 { margin: 0 0 6px; font-size: 21px; font-weight: 650; }
  header .sub { color: #aab4c5; font-size: 13px; }
  main { max-width: 1280px; margin: 0 auto; padding: 24px 28px 48px; }
  .callout { background: #fff8e6; border: 1px solid #eadfae; border-radius: 10px; padding: 12px 16px;
             font-size: 13px; margin: 0 0 18px; }
  .callout b { color: #8a6d1a; }
  .callout .pill { display: inline-block; background: #f3e8bd; border-radius: 999px; padding: 0 10px; margin-right: 8px; font-weight: 600; }
  .note { background: #eef4fb; border-left: 4px solid #1f77b4; padding: 10px 14px; font-size: 13px; border-radius: 0 8px 8px 0; margin: 10px 0 14px; }
  .note.red { background: #fdf0ef; border-left-color: #d62728; }
  .note.green { background: #eef8f0; border-left-color: #2ca02c; }
  h2 { font-size: 18px; margin: 34px 0 6px; padding-top: 6px; border-top: 2px solid #e4e7ec; }
  h2 small, h3 small { color: #7a828e; font-weight: 400; font-size: 12.5px; margin-left: 10px; }
  h3.sec { font-size: 15px; margin: 22px 0 6px; }
  p, li { font-size: 13.5px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 18px; margin: 10px 0; }
  .card { background: #fff; border: 1px solid #e4e7ec; border-radius: 12px; padding: 14px 16px 10px;
          box-shadow: 0 1px 2px rgba(16,24,40,.04); }
  .card h3 { margin: 0 0 2px; font-size: 14.5px; }
  .card .unit { color: #7a828e; font-size: 12px; margin-bottom: 8px; }
  .card svg { width: 100%; max-width: 860px; height: auto; display: block; margin: 0 auto; }
  .scroll { overflow-x: auto; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 12px; margin: 2px 0 6px; }
  .legend span { display: inline-flex; align-items: center; gap: 5px; }
  .legend i { width: 11px; height: 11px; border-radius: 3px; display: inline-block; }
  table { border-collapse: collapse; width: 100%; font-size: 12.6px; background: #fff; margin: 6px 0 10px; }
  th, td { border: 1px solid #e4e7ec; padding: 5px 9px; text-align: right; white-space: nowrap; }
  th { background: #f0f2f6; font-weight: 600; }
  td:first-child, th:first-child { text-align: left; }
  table.wrap td, table.wrap th { white-space: normal; text-align: left; }
  tbody tr:hover { background: #f7f9ff; }
  .best { font-weight: 700; color: #1c7c3c; }
  .warn { color: #b3541e; font-weight: 600; }
  .muted { color: #8a919d; }
  code { background: #f0f2f6; border-radius: 4px; padding: 0 4px; font-size: 12.3px; }
  pre { background: #1f2532; color: #e6e9ef; border-radius: 10px; padding: 12px 14px; font-size: 12px; overflow-x: auto; line-height: 1.5; }
  footer { color: #8a919d; font-size: 12px; padding: 18px 0 24px; }
  .notes li { margin: 5px 0; }
  .toc { background: #fff; border: 1px solid #e4e7ec; border-radius: 10px; padding: 10px 18px; font-size: 13px; }
  .toc a { color: #2f5d8a; text-decoration: none; }
  .kpi { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 12px 0 6px; }
  .kpi div { background: #fff; border: 1px solid #e4e7ec; border-radius: 10px; padding: 10px 14px; }
  .kpi b { display: block; font-size: 20px; }
  .kpi span { color: #7a828e; font-size: 12px; }
"""


NOTE43 = ('<div class="note"><b>读法</b>：从模式 3 到 g4（关 split），kernel 总量少 3.6 ms，这是 split/admission 链本身：unified KV kernel 约 1.0 ms、'
          '多出的 15 次 sparse attention 与 combine 约 0.26 ms、<code>get_mla_metadata</code> 33 → 4 次约 0.6 ms，以及第 0 级等第 1 级的 Broadcast 少 1.4 ms（第 1 级同样变快）。'
          '从 g4 到 g5（再关 MPS），<code>per_token_group_quant</code>、<code>hc_prenorm_gemm</code>、<code>mhc_pre</code>、<code>nvjet</code> 等小 kernel 全部恢复到原生水平，'
          'kernel 总量 57.79 → 56.46 ms，与原生的 56.45 ms 相同：小 kernel 普遍变慢 10–40% 是 MPS 客户端调度造成的。'
          'g5 与原生仍差的是 <code>multimem_all_reduce</code>（5.71 vs 4.66 ms，次数相同，单次更慢，说明 rank 到达有偏差）和级间等待；'
          '步内 GPU 间隙各变体都只有 0.34–0.42 ms/步，不是空闲造成的。</div>')


def main():
    q2 = json.load(open(sys.argv[1]))
    q3 = json.load(open(sys.argv[2]))
    out_path = sys.argv[3]
    extra = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else {}
    e1, e3, e2 = q2['e1'], q2['e3'], q2['e2']

    def itl(run):
        r = q3[run]['itl']
        return round((r['itl_before']['itl_ms_mean'] + r['itl_after']['itl_ms_mean']) / 2, 2)

    R = {k.split('/')[-1].split('_')[0]: k for k in q3}
    m3_48 = (itl(R['c4']) + itl(R['d1'])) / 2
    nat_48 = (itl(R['c6']) + itl(R['d2'])) / 2
    g4_48 = itl(R['g4'])
    g5 = extra.get('g5')
    g6 = extra.get('g6')

    parts = []
    A = parts.append
    A(f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
      f'<title>模式 3 D 端 decode 性能分析：问题 2（ITL 长尾）与问题 3（静态开销）</title><style>{CSS}</style></head><body>')
    A('<header><h1>模式 3（unified KV，PP2×TP4）D 端 decode 性能分析 · 问题 2：AgentX ITL 长尾 · 问题 3：与 miss 无关的静态开销</h1>'
      '<div class="sub">DeepSeek V4 Pro（b5968e91）+ MooncakeStore · 代码树 headrb1_leakfix · 甲对 AgentX p64 × 1800 s 三轮（e1 / e3 / e2）'
      ' + 乙对合成稳态 decode 16 个变体 · D 端逐步计时与主线程栈采样（diag_dstep）+ torch profiler（含 Python 栈）· 2026-11-02 至 11-03</div></header><main>')

    # ---------------------------------------------------------------- callout
    A('<div class="callout"><b>口径提示</b><br>'
      '<span class="pill">e1</span>正式窗口 18:07:50 开始，P 在 18:20:46 因调度器"停滞泄压"路径崩溃（见第 5 节），之后 2,339 个请求报错，'
      'AIPerf 指标作废；D 端逐步统计只取崩溃前的 18:08:05–18:19:50（11.75 分钟，10,226 步）。<br>'
      '<span class="pill">剔除区间</span>e3 / e2 在正式窗口 40% 处各触发一次 60 步 D torch profile，trace 导出会阻塞 worker 数十秒，'
      '统计时剔除触发后 120 s；e1 的 profile 在统计窗口之后。<br>'
      '<span class="pill">扰动</span>e3 带 diag_dstep 钩子，端到端指标与不带钩子的 b1 基本一致（186.0 vs 186.5 tok/s，ITL 83.7 vs 82.1 ms），'
      '钩子扰动可忽略。<br>'
      '<span class="pill">合成负载</span>随机 token prompt 生成内容退化、MoE 路由集中，Marlin 偏快，合成负载会低估 AgentX 下的 decode 开销；'
      '只用于比较模式 3 与原生的差值，不用于复现 AgentX ITL。带 Python 栈的 d1 / d2 只用于归因（ITL 与不带栈的 c4 / c6 相差 &lt; 0.5 ms）。<br>'
      '<span class="pill">步间隔</span>指 D 调度器相邻两次产生非空调度的时间差，即 D 一步的节拍；"长步"指 ≥ 120 ms 的步间隔；'
      '"每步摊销"= 长步超出中位数的部分之和 ÷ 总步数，可直接与平均步长相加比较。</div>')

    # ---------------------------------------------------------------- TOC
    A('<div class="toc"><b>目录</b>：<a href="#sum">1 核心结论</a> · <a href="#matrix">2 实验矩阵</a> · '
      '<a href="#q2">3 问题 2：ITL 长尾</a> · <a href="#q3">4 问题 3：静态开销</a> · <a href="#pcrash">5 附带发现：P 崩溃</a> · '
      '<a href="#opt">6 优化建议</a> · <a href="#method">7 方法、工具与改动</a> · <a href="#todo">8 局限与待办</a></div>')

    # ---------------------------------------------------------------- 1 summary
    lt3, lt2 = e3['long_total'], e2['long_total']
    A('<h2 id="sum">1 核心结论</h2>')
    A('<div class="kpi">'
      f'<div><b class="warn">{lt3["share_steps"] * 100:.1f}%</b><span>模式 3 长步（≥120 ms）占比；原生 {lt2["share_steps"] * 100:.2f}%</span></div>'
      f'<div><b class="warn">+{lt3["excess_ms_per_step"]:.1f} ms</b><span>长步摊销到每步（e3）；原生 +{lt2["excess_ms_per_step"]:.2f} ms</span></div>'
      f'<div><b>{e3["slow_free"]["p50_ms"]} / {e3["slow_free"]["max_ms"]} ms</b><span>单次请求释放的中位 / 最长耗时（D 调度器同步执行）</span></div>'
      f'<div><b>{e3["slow_schedule"]["p50_ms"]} / {e3["slow_schedule"]["max_ms"]} ms</b><span>单次慢准入的中位 / 最长耗时</span></div>'
      f'<div><b>+{m3_48 - nat_48:.1f} ms</b><span>合成负载 48×32K 的静态 ITL 开销（{m3_48:.1f} vs {nat_48:.1f}）</span></div>'
      f'<div><b>{m3_48 - g4_48:.1f} / {g4_48 - g5["itl"]:.1f} / {g5["itl"] - nat_48:.1f} ms</b><span>其中 split/admission 链 / MPS / 尚未定位</span></div>'
      '</div>')
    A('<ul class="notes">'
      f'<li><b>问题 2 的根因已确认：D 调度器上与"页数"成正比、同步执行的 Python 记账，加上 worker 侧的跨线程完成屏障。</b>'
      f'模式 3 有 {lt3["share_steps"] * 100:.1f}% 的步 ≥120 ms，摊销到每步 +{lt3["excess_ms_per_step"]:.1f} ms（中位步长 {e3["median_ms"]} ms、均值 {e3["mean_ms"]} ms、'
      f'p99 {e3["quantiles_ms"]["0.99"]:.0f} ms）；原生 e2 只有 {lt2["count"]} 个长步，最长 {e2["max_ms"]:.0f} ms、p99 {e2["quantiles_ms"]["0.99"]:.0f} ms。'
      f'三类长步各占约三分之一：新请求准入 {e3["long"]["schedule"]["excess_ms_per_step"]} ms/步、请求释放 {e3["long"]["free"]["excess_ms_per_step"]} ms/步、'
      f'等 worker {e3["long"]["worker"]["excess_ms_per_step"]} ms/步。D 是单批 decode，调度器每停 1 秒，整批请求都多 1 秒 ITL。</li>'
      f'<li><b>准入慢</b>：一个约 10 万 token 的请求，30 个 C4A 组的每一页都要建一个 residency 记录（带校验的 dataclass + 历史 deque + 一次加锁），'
      f'外加逐页初始化频率表；栈采样中 {e3["slow_schedule"]["stack_share"].get("residency 逐页记录创建", 0) * 100:.0f}% 在建记录、'
      f'{e3["slow_schedule"]["stack_share"].get("逐页 page_frequency / last_access 初始化", 0) * 100:.0f}% 在初始化频率表。</li>'
      f'<li><b>释放慢</b>：释放一个请求时，要对<b>所有在跑请求的所有页</b>组成的频率表做一次全量扫描（{e3["slow_free"]["stack_share"].get("page_frequency 全量扫描", 0) * 100:.0f}%），'
      f'再对本请求的每页做两次状态迁移（{e3["slow_free"]["stack_share"].get("residency 逐页状态迁移", 0) * 100:.0f}%），'
      f'并扫描全部 residency 桶（{e3["slow_free"]["stack_share"].get("discard_request 全量扫描", 0) * 100:.0f}%）。代价随全局在跑页数增长，批越大越慢。</li>'
      '<li><b>filelock 审计钩子是真实开销但不是主因</b>：filelock 4.0.12 在导入时注册 Python 审计钩子，每次 <code>id()</code> 从 39 ns 涨到 172 ns；'
      f'e1 慢释放的栈有 {e1["slow_free"]["stack_share"].get("filelock 审计钩子（id() 调用）", 0) * 100:.0f}% 在钩子里。e3 去掉钩子后这部分归零，'
      f'但释放中位耗时 {e1["slow_free"]["p50_ms"]} → {e3["slow_free"]["p50_ms"]} ms 没有下降（e3 平均批 {e3["batch_mean"]} 大于 e1 的 {e1["batch_mean"]}，全量扫描更重）。</li>'
      '<li><b>worker 侧长步</b>：第 0 级主线程卡在"等 staging 分区退役"（等后台 C++ 拷贝线程与 GPU 拷贝流都读完上一层的 staging），'
      '或卡在 <code>start_load_kv</code> 里同步的 NIXL warm 读；第 1 级随之在 PP recv 上等第 0 级。</li>'
      f'<li><b>问题 3：合成负载 48×32K 下静态开销 {m3_48 - nat_48:.1f} ms，约一半来自 split/admission 链</b>。关掉 split attention（WARM_POLICY=all，g4）'
      f'ITL 降到 {g4_48:.1f} ms，主机侧锁步消失（CPU 步长 58.6 → 8.8 ms），graph 外发射 189 → 71 次、其他线程同步 14.8 → 0 次。'
      f'剩下的 {g4_48 - nat_48:.1f} ms 与 split 无关：其中约 {g4_48 - g5["itl"]:.1f} ms 是 MPS（再关 MPS 的 g5 为 {g5["itl"]} ms，'
      '量化、prenorm、mhc、nvjet 等小 kernel 恢复到原生水平，kernel 总量与原生相同）；'
      f'最后约 {g5["itl"] - nat_48:.1f} ms 在 <code>multimem_all_reduce</code>（+1.05 ms）与级间等待上，尚未定位到代码。'
      'split 路径不能关 MPS（g6 启动即被拒绝：peer fetch 要求 MPS）。</li>'
      '<li><b>主机锁步是症状不是瓶颈</b>：staging 分区 8 → 16 让 CPU 步长从 58.6 降到 37.2 ms，ITL 却不变（61.9 ms）；admission 完成回调也无效。'
      'PP2 下第 0 级 GPU 本来就有约 27 ms/步在 Broadcast 上等第 1 级，主机晚一点发射被这段等待吸收了；代价体现为额外的 GPU 工作。</li>'
      '<li><b>问题 3 的具体代码缺陷</b>：V4 split 路径每次局部 / 远端 attention 都新建空的调度元数据，不复用每步已建好的 <code>tile_sched_c4a</code>'
      '（每步 33 次 <code>get_mla_metadata</code>，原生 3 次）；split 是否开启只看 warm 策略、不看驻留比例；主机侧没有"无远端 token 时跳过"；'
      '<code>UNIFIED_KV_MLA_SINGLE_PASS</code> 与 <code>UNIFIED_KV_MLA_GRAPH_FRONT</code> 只对 V3.2 生效，V4 不读（g3 因此无变化）。</li>'
      '<li><b>附带发现</b>：e1 中 P 调度器的"停滞 11 秒且没有在跑请求 → 释放已加载等待请求的 KV"路径释放了一个 178K token 请求，'
      '6 秒后该请求以 resumed 身份被调度，worker 已无其状态，<code>KeyError</code> 导致 P 的 EngineCore 退出（属于问题 1 范围）。</li>'
      '</ul>')

    # ---------------------------------------------------------------- 2 matrix
    A('<h2 id="matrix">2 实验矩阵</h2>')
    A('<p>问题 2 在甲对（A 28.12.25.181 / B 28.12.128.166）上跑 AgentX p64；问题 3 在乙对（A 28.12.129.209 / B 28.12.129.234）上跑合成稳态 decode'
      '（<code>decode_profile_hook.py</code>：N 个冷 prompt，ignore_eos，等 D 跑满后测两个 60 秒 ITL 窗口，中间采 D profile）。'
      '模式 3 全部使用 P 端 SM 扣减（只扣 P）。</p>')
    mrows = [
        ['b1（11-02 上午，参考）', '甲', '模式 3 AgentX p64', '只扣 P 的 SM + D 计数器 + D profile', '186.5 tok/s · TTFT 86.6 s · ITL 82.1 ms'],
        ['b2（11-02 上午，参考）', '甲', '模式 2 AgentX p64', 'D profile', '327.5 tok/s · TTFT 12.9 s · ITL 69.0 ms'],
        ['<b>e1</b>', '甲', '模式 3 AgentX p64', '同 b1 + diag_dstep（D 逐步计时 + 栈采样）', '<span class="warn">P 在 18:20:46 崩溃</span>，只用前 11.75 分钟'],
        ['<b>e3</b>', '甲', '模式 3 AgentX p64', '同 e1 + D 端去掉 filelock 审计钩子', f'{e3["aiperf"]["tok_s"]} tok/s · TTFT {e3["aiperf"]["ttft_s"]} s · ITL {e3["aiperf"]["itl_ms"]} ms'],
        ['<b>e2</b>', '甲', '模式 2 AgentX p64', '同一 diag_dstep 钩子（基线）', f'{e2["aiperf"]["tok_s"]} tok/s · TTFT {e2["aiperf"]["ttft_s"]} s · ITL {e2["aiperf"]["itl_ms"]} ms'],
        ['c1–c8（11-02，参考）', '乙', '合成 decode', '模式 3 全驻留 / 原生，8×32K、24×64K、48×32K；c7 关 FUSED_SPLIT_GRAPH，c8 关 REMOTE_TAIL_GRAPH', '见 4.2'],
        ['<b>d1 / d2</b>', '乙', '合成 48×32K', '模式 3 全驻留 / 原生，torch profiler 带 Python 栈（15 步）', f'{itl(R["d1"])} / {itl(R["d2"])} ms'],
        ['<b>g1</b>', '乙', '合成 48×32K', 'UNIFIED_KV_STAGING_PARTITIONS=16（默认 8）', f'{itl(R["g1"])} ms'],
        ['<b>g2</b>', '乙', '合成 48×32K', 'UNIFIED_KV_ADMISSION_COMPLETION_CALLBACK=1', f'{itl(R["g2"])} ms'],
        ['<b>g3</b>', '乙', '合成 48×32K', 'UNIFIED_KV_MLA_GRAPH_FRONT=1（V4 不读，等价空操作）', f'{itl(R["g3"])} ms'],
        ['<b>g4</b>', '乙', '合成 48×32K', 'UNIFIED_KV_WARM_POLICY=all（关 split attention）+ 关 token buffer', f'{g4_48} ms'],
        ['<b>g5</b>', '乙', '合成 48×32K', '同 g4 + UKV_MPS=0', f'{g5["itl"]} ms' if g5 else '运行中'],
        ['<b>g6</b>', '乙', '合成 48×32K', '默认 split 路径 + UKV_MPS=0', g6['matrix'] if g6 else '排队中'],
    ]
    A(table(['运行', '机器', '负载', '变量', '结果'], mrows, 'wrap'))

    # ---------------------------------------------------------------- 3 Q2
    A('<h2 id="q2">3 问题 2：AgentX 下的 ITL 长尾</h2>')
    A('<h3 class="sec">3.1 原理</h3>')
    A('<p>连续批处理的 decode 是"一批一步"：调度器每步为整批请求组织一次前向，任何一步变长，批内所有请求的 token 间隔都同步变长。'
      '平均 ITL 因而由步长分布的尾部决定，而不只是中位数。尾部有两类来源：</p><ul class="notes">'
      '<li><b>控制面阻塞（head-of-line blocking）</b>：调度器是单线程的，准入新请求、释放已完成请求的簿记若与请求的上下文长度成正比且同步执行，'
      '一次长上下文请求的进出就会让整批停顿数百毫秒到数秒。如果释放还需要扫描全局（所有在跑请求的）数据结构，代价会随并发增长，呈准二次方。</li>'
      '<li><b>数据面屏障</b>：多级流水线中任何一级主线程等待后台线程或 I/O，下游级和同级其他 TP rank 都要一起等。</li></ul>')
    A('<h3 class="sec">3.2 端到端指标</h3>')
    rows = []
    for name, d in (('b1 模式 3（参考，无钩子）', {'tok_s': 186.5, 'ttft_s': 86.6, 'ttft_p90_s': 143.8, 'itl_ms': 82.1, 'itl_p90_ms': 97.5, 'requests': 413, 'osl': 1084, 'errors': 0}),
                    ('e3 模式 3（钩子，去 filelock）', e3['aiperf']),
                    ('e1 模式 3（钩子，P 崩溃）', e1['aiperf']),
                    ('b2 模式 2（参考，无钩子）', {'tok_s': 327.5, 'ttft_s': 12.9, 'ttft_p90_s': 29.2, 'itl_ms': 69.0, 'itl_p90_ms': 76.4, 'requests': 771, 'osl': 1024, 'errors': 0}),
                    ('e2 模式 2（钩子）', e2['aiperf'])):
        warn = ' class="warn"' if d.get('errors') else ''
        rows.append([name, d['tok_s'], d['ttft_s'], d['ttft_p90_s'], d['itl_ms'], d['itl_p90_ms'], d['requests'], d['osl'], f'<span{warn}>{d["errors"]}</span>'])
    A(table(['运行', '输出 tok/s', 'TTFT 均值 s', 'TTFT p90 s', 'ITL 均值 ms', 'ITL p90 ms', '请求数', '平均输出长度', '错误'], rows))
    A('<p class="muted">e1 的 AIPerf 指标因 P 崩溃（之后 2,339 个 500 错误）作废，只列出备查。</p>')

    A('<h3 class="sec">3.3 D 步间隔分布</h3>')
    qs = ['0.5', '0.75', '0.9', '0.95', '0.975', '0.99', '0.995', '0.999']
    qlab = ['p50', 'p75', 'p90', 'p95', 'p97.5', 'p99', 'p99.5', 'p99.9']
    srs = [(RUN_LABEL[k], RUN_COLOR[k], [q2[k]['quantiles_ms'][q] for q in qs]) for k in ('e1', 'e3', 'e2')]
    c1 = card('步间隔分位数', 'D 调度器相邻两次非空调度的间隔；对数纵轴，单位 ms', legend([(s[0], s[1]) for s in srs]) +
              line_chart(qlab, srs, logy=True, yunit='ms', ymin=40, ymax=3000))
    edges = e3['hist']['edges_ms']
    hl = [f'{edges[i]:.0f}' if edges[i] >= 10 else f'{edges[i]:.1f}' for i in range(len(edges) - 1)]
    def tail(k):
        t = q2[k]['hist']['time']
        return [round(sum(t[i:]) * 100, 2) for i in range(len(t))]
    lo_i = next(i for i, e in enumerate(edges) if e >= 50)
    hs = [(RUN_LABEL[k], RUN_COLOR[k], tail(k)[lo_i:]) for k in ('e1', 'e3', 'e2')]
    c2 = card('墙钟时间花在长步上的比例', '横轴为步长阈值 x（对数分箱下沿，ms），纵轴为步长 ≥ x 的步所占墙钟时间的百分比；120 ms 处即长步的时间占比',
              legend([(s[0], s[1]) for s in hs]) + line_chart(hl[lo_i:], hs, yunit='%', xtick_every=3, xtitle='步长阈值（ms）'))
    A(f'<div class="grid">{c1}{c2}</div>')
    rows = []
    for k in ('e1', 'e3', 'e2'):
        d = q2[k]
        rows.append([RUN_LABEL[k], d['steps'], d['batch_mean'], d['median_ms'], d['mean_ms'], d['quantiles_ms']['0.9'], d['quantiles_ms']['0.99'],
                     d['quantiles_ms']['0.999'], d['max_ms'], d['long_total']['count'], f'{d["long_total"]["share_steps"] * 100:.2f}%',
                     d['long_total']['excess_ms_per_step']])
    A(table(['运行', '步数', '平均批', '中位 ms', '均值 ms', 'p90', 'p99', 'p99.9', '最长', '长步数', '长步占比', '长步摊销 ms/步'], rows))
    A(f'<div class="note">模式 3 的中位步长（{e3["median_ms"]} ms）反而比原生（{e2["median_ms"]} ms）短，因为批小（{e3["batch_mean"]} vs {e2["batch_mean"]}）；'
      f'均值高出中位数 {e3["mean_ms"] - e3["median_ms"]:.1f} ms，其中 {e3["long_total"]["excess_ms_per_step"]} ms 来自 4.2% 的长步。'
      f'原生的均值低于中位数，长步摊销只有 {e2["long_total"]["excess_ms_per_step"]} ms/步。在墙钟时间上，模式 3 有约'
      f' {sum(v for v, e in zip(e3["hist"]["time"], edges) if e >= 120) * 100:.0f}% 的时间花在 ≥120 ms 的步上，原生 &lt; 0.1%。</div>')

    A('<h3 class="sec">3.4 长步分类</h3>')
    A('<p>对每个 ≥120 ms 的步间隔，把这段时间内调度进程各段的耗时相加，按以下优先级归类：释放路径（<code>_update_from_kv_xfer_finished</code>）&gt; 50 ms → '
      '"请求释放"；否则 <code>schedule()</code> &gt; 50 ms → "新请求准入"；否则等 worker 输出 &gt; 50 ms → "等 worker"。</p>')
    keys = ['schedule', 'free', 'worker', 'other']
    rows_l = [RUN_LABEL[k] for k in ('e1', 'e3', 'e2')]
    series = [(CLS_LABEL[c], PALETTE[c], [q2[k]['long'].get(c, {}).get('excess_ms_per_step', 0) for k in ('e1', 'e3', 'e2')]) for c in keys]
    c1 = card('长步摊销到每步的时间（按类别）', '单位 ms/步；可直接与平均步长相加', legend([(s[0], s[1]) for s in series]) + bar_h(rows_l, series, label_w=230))
    rows = []
    for k in ('e1', 'e3', 'e2'):
        for c in keys:
            v = q2[k]['long'].get(c)
            if v:
                rows.append([RUN_LABEL[k], CLS_LABEL[c], v['count'], v['excess_ms_per_step']])
    c2 = card('长步计数', '', table(['运行', '类别', '长步数', '摊销 ms/步'], rows))
    A(f'<div class="grid">{c1}{c2}</div>')

    A('<h3 class="sec">3.5 时间线</h3>')
    ymax = max(sum(m['excess'].values()) for m in e3['timeline'] + e1['timeline']) * 1.05
    leg = legend([(CLS_LABEL[c], PALETTE[c]) for c in keys] + [('该分钟平均步长（右轴，虚线）', '#7a5c99')])
    A('<div class="grid">' +
      card('e3 模式 3：每分钟的长步摊销', '柱 = 该分钟内各类长步超出中位数的时间 ÷ 该分钟步数（ms/步，左轴）；虚线 = 该分钟平均步长（ms，右轴）；横轴为正式窗口内的分钟',
           leg + stacked_timeline(e3['timeline'], keys, ymax=ymax)) +
      card('e1 模式 3（P 崩溃前）与 e2 原生', '同左；上图 e1，下图 e2（原生几乎没有长步，柱高接近 0）',
           stacked_timeline(e1['timeline'], keys, ymax=ymax, height=190) + stacked_timeline(e2['timeline'], keys, ymax=ymax, height=190)) +
      '</div>')
    A('<p>长步在整个窗口内持续出现，没有集中在某个阶段，说明它与稳态下请求的进出频率有关，而不是启动或收尾的一次性事件。</p>')

    A('<h3 class="sec">3.6 慢准入与慢释放的内部热点</h3>')
    A('<p>长步期间，栈采样线程每 5 ms 记录一次调度进程主线程的 Python 调用栈（迭代超过 60 ms 后开始采样，只保留 ≥120 ms 的迭代），按最内层的'
      '关键帧归类。</p>')
    hot_cards = []
    for label, key in (('新请求准入（schedule() 单次 &gt; 50 ms）', 'slow_schedule'), ('请求释放（_update_from_kv_xfer_finished 单次 &gt; 50 ms）', 'slow_free')):
        cats = []
        for k in ('e1', 'e3'):
            for c in q2[k][key]['stack_share']:
                if c not in cats:
                    cats.append(c)
        series = [(RUN_LABEL[k], RUN_COLOR[k], [round(q2[k][key]['stack_share'].get(c, 0) * 100, 1) for k in ('e1', 'e3')]) for c in cats]
        body = (legend([(RUN_LABEL[k], RUN_COLOR[k]) for k in ('e1', 'e3')]) +
                bar_v_grouped_h(cats, [(RUN_LABEL[k], RUN_COLOR[k], [round(q2[k][key]['stack_share'].get(c, 0) * 100, 1) for c in cats]) for k in ('e1', 'e3')]))
        stats = ' · '.join(f'{RUN_LABEL[k].split("（")[0]}：{q2[k][key]["count"]} 次，中位 {q2[k][key]["p50_ms"]} ms、p90 {q2[k][key]["p90_ms"]} ms、最长 {q2[k][key]["max_ms"]} ms'
                           for k in ('e1', 'e3'))
        hot_cards.append(card(label, f'栈采样占比（%）。{stats}', body))
    A('<div class="grid">' + ''.join(hot_cards) + '</div>')
    A('<div class="note"><b>代码映射（准入）</b>：<code>Scheduler.schedule</code> → <code>KVCacheManager.allocate_slots</code> → '
      '<code>allocate_new_computed_blocks</code> → <code>allocate_external_computed_blocks</code>'
      '（<code>vllm/v1/core/single_type_kv_cache_manager.py:1436-1449</code>）：对每个逻辑页 <code>page_frequency.setdefault</code> / '
      '<code>page_last_access_step.setdefault</code>，然后 <code>_sync_residency_projection</code>（1280-1296 行）逐页调用 '
      '<code>_record_remote_page</code> / <code>_record_local_page</code>，每页新建 <code>ResidencyKey</code> 和 <code>ResidencyRecord</code>'
      '（带 <code>__post_init__</code> 校验的 dataclass），在锁内写入两级 dict，并为每页新建一个 <code>deque</code> 历史'
      '（<code>vllm/v1/unified_kv/residency.py:166-239</code> 的 <code>_append_history</code> / <code>ensure_remote</code> / <code>initialize_local</code>）。'
      '已有批量接口 <code>ensure_remote_many</code>，但这条路径没有用。</div>')
    A('<div class="note"><b>代码映射（释放）</b>：<code>update_from_output</code> → <code>_update_from_kv_xfer_finished</code>（<code>scheduler.py:3611</code>）→ '
      '<code>_free_blocks</code> → <code>KVCacheManager.free</code> → <code>pop_blocks_for_free</code>（<code>single_type_kv_cache_manager.py:2060-2110</code>）：'
      '(1) 对本请求每个 LOCAL_READY 页做两次 <code>residency_store.transition</code>（LOCAL_READY→EVICTING→REMOTE，每次构造两个校验 dataclass 并追加历史）；'
      '(2) <code>residency_store.discard_request</code> 遍历<b>所有</b> residency 桶找本请求的桶（<code>residency.py:346-360</code>）；'
      '(3) <code>for key in tuple(self.page_frequency)</code>（2103 行）复制并遍历<b>所有在跑请求的所有页</b>的频率表，只为删掉本请求的键；'
      '(4) <code>_admission_results_by_identity</code> 同样全量遍历；(5) <code>BlockPool.free_blocks</code>（<code>block_pool.py:1029-1061</code>）'
      '逐块两次 <code>id(block)</code> 查 namespace。以上在 30 个 C4A 组上各执行一次。</div>')

    A('<h3 class="sec">3.7 worker 侧的长步</h3>')
    A('<p>"等 worker"类长步发生时，取第 0 级与第 1 级 rank 0 上与该区间重叠的最长一次 RPC，用其栈采样中最多的栈判定在等什么：</p>')
    rows = []
    for k in ('e1', 'e3'):
        for p in q2[k]['worker_pairs'][:6]:
            rows.append([RUN_LABEL[k].split('（')[0], p['pp0'], p['pp1'], p['count'], p['excess_ms_per_step']])
    A(table(['运行', '第 0 级主线程在', '第 1 级主线程在', '长步数', '摊销 ms/步'], rows, 'wrap'))
    rows = []
    for k in ('e3', 'e2'):
        for st in ('pp0', 'pp1'):
            w = q2[k]['workers'][st]
            rows.append([RUN_LABEL[k].split('（')[0], st, w['calls'], w['call_p50_ms'], w['call_p99_ms'], w['idle_p99_ms'], w['long_calls']])
    A(table(['运行', '级', 'execute_model 次数', '调用耗时 p50 ms', 'p99 ms', '等调度消息 p99 ms', '≥120 ms 调用'], rows))
    A('<div class="note">原生第 0 级 <code>execute_model</code> 中位只要 5.9 ms（主机发射完就返回，跑在 GPU 前面）；模式 3 为 60 ms，与步长相当（主机与 GPU 锁步，见 4.4）。'
      '<b>代码映射</b>：<code>flashmla.py:_forward_decode_split</code> → <code>AdmissionPipeline.retire_staging_partition</code>'
      '（<code>vllm/v1/unified_kv/worker_placement.py:1274-1288</code>）→ <code>AdmissionPlanTicket.retire</code> → '
      '<code>NativeWritebackWorker.retire</code>（<code>writeback_worker.py:762-775</code>）→ C++ <code>wait_staging_both_readers_done</code>'
      '（<code>csrc/unified_kv_lru/unified_kv_lru.cu:5621</code>）：依次等 <code>inputs_retired</code>（主机侧 C++ 拷贝执行线程读完）和 <code>gpu_retired</code>'
      '（GPU 拷贝流读完）。AgentX 下驻留比例 0.4，每层都有 LRU 置换，执行线程变慢时模型线程被拖住。NIXL 同步读：'
      '<code>pull_worker.py:start_load_kv:525</code> → <code>_read_blocks_for_req:818</code> → <code>_read_static_warm_blocks:698</code> → '
      'nixl <code>transfer</code>，在 worker 主线程上同步执行。</div>')

    A('<h3 class="sec">3.8 最长的 12 步（e3）</h3>')
    rows = []
    import datetime
    for g in e3['top_gaps']:
        t = datetime.datetime.fromtimestamp(g['t'], datetime.timezone(datetime.timedelta(hours=8))).strftime('%H:%M:%S')
        rows.append([t, g['ms'], CLS_LABEL.get(g['cls'], g['cls']), g['batch'], ' · '.join(f'{k} {v}' for k, v in g['seg'].items())])
    A(table(['时刻', '步长 ms', '类别', '批大小', '耗时最多的三段（ms）'], rows, 'wrap'))

    A('<h3 class="sec">3.9 filelock 审计钩子 A/B</h3>')
    A('<p><b>原理</b>：CPython 允许用 <code>sys.addaudithook</code> 注册 Python 级审计钩子，且钩子不可移除；解释器对许多内建操作'
      '（包括 <code>id()</code>，事件名 <code>builtins.id</code>）都会触发审计事件，每次触发都要调用一次 Python 函数。'
      '任何在热路径上大量调用 <code>id()</code> 的代码都会因此变慢。</p>')
    A(table(['测量', '无钩子', '有钩子'], [
        ['微基准 <code>d.get(id(o))</code>（ns/次）', '39.0 / 40.3', '172.3 / 175.4'],
        ['e1 慢释放栈采样中钩子占比', '—', f'{e1["slow_free"]["stack_share"].get("filelock 审计钩子（id() 调用）", 0) * 100:.1f}%'],
        ['慢释放中 <code>block_pool.free_blocks</code> 占比（e1 → e3）', f'{e3["slow_free"]["stack_share"].get("block_pool.free_blocks 逐块归还", 0) * 100:.1f}%',
         f'{e1["slow_free"]["stack_share"].get("block_pool.free_blocks 逐块归还", 0) * 100:.1f}%'],
        ['慢释放中位 / p90 / 最长（ms）', f'{e3["slow_free"]["p50_ms"]} / {e3["slow_free"]["p90_ms"]} / {e3["slow_free"]["max_ms"]}（e3，批 {e3["batch_mean"]}）',
         f'{e1["slow_free"]["p50_ms"]} / {e1["slow_free"]["p90_ms"]} / {e1["slow_free"]["max_ms"]}（e1，批 {e1["batch_mean"]}）'],
        ['长步摊销 ms/步', f'{e3["long_total"]["excess_ms_per_step"]}（e3）', f'{e1["long_total"]["excess_ms_per_step"]}（e1）'],
    ]))
    A('<p>钩子来自 <code>filelock 4.0.12</code>（<code>filelock/_api.py:1597</code> 的 <code>_register_fork_hooks</code>，用于检测 fork 安全），'
      '甲、乙、丙三对的 venv 版本相同。去掉钩子的方法（诊断用）：在 D 进程导入 filelock 时临时把 <code>sys.addaudithook</code> 换成空函数'
      '（<code>diag_dstep/sitecustomize.py</code>，<code>UKV_NO_FILELOCK_AUDIT=1</code>）。结论：钩子本身应该处理（锁版本或在进程启动早期屏蔽），'
      '但对问题 2 的收益有限，主要矛盾是全量扫描与逐页对象创建。</p>')

    # ---------------------------------------------------------------- 4 Q3
    A('<h2 id="q3">4 问题 3：与 miss 无关的 decode 静态开销</h2>')
    A('<h3 class="sec">4.1 原理</h3>')
    A('<p>分层 KV 的 decode 需要在每个注意力层判断哪些页不在本地、把缺页取到 staging 区、再把局部与远端两部分 attention 合并。'
      '如果这套机制无条件运行（不论是否真的有缺页），就会产生与 miss 无关的固定成本，表现为三方面：</p><ul class="notes">'
      '<li><b>额外 GPU 工作</b>：每层的缺页检测、发布、分组 kernel，远端 attention 与合并（即使远端长度为 0 也要发射），以及每次重新规划的调度元数据。</li>'
      '<li><b>主机与 GPU 锁步</b>：每层都有一次"主机等 GPU 到达某点 → 拷回分组结果 → 规划 → 发射拷贝"的握手，主机还要等上一轮拷贝读完才能复用 staging 分区，'
      '主机失去提前发射的余量。在没有其他等待的流水线里，这会直接变成 GPU 空闲。</li>'
      '<li><b>放大 TP 不同步</b>：主机锁步时，各 TP rank 的发射时刻抖动直接传给集合通信，all-reduce 在等最慢的 rank。</li></ul>'
      '<p>在 PP2 下，第 0 级每步本来就有一大段时间在等第 1 级（Broadcast），主机锁步的代价会被这段等待部分吸收；所以要用消融实验区分"真正耗时"和"只是症状"。</p>')

    A('<h3 class="sec">4.2 合成负载 ITL 与第 0 级 trace 统计</h3>')
    order = ['c3', 'c5', 'c1', 'c2', 'c7', 'c8', 'c4', 'd1', 'g1', 'g2', 'g3', 'g4', 'c6', 'd2']
    desc = {'c1': '模式 3 · 24×64K', 'c2': '原生 · 24×64K', 'c3': '模式 3 · 8×32K', 'c4': '模式 3 · 48×32K', 'c5': '原生 · 8×32K',
            'c6': '原生 · 48×32K', 'c7': '模式 3 · 24×64K · 关 FUSED_SPLIT_GRAPH', 'c8': '模式 3 · 24×64K · 关 REMOTE_TAIL_GRAPH',
            'd1': '模式 3 · 48×32K · 带栈', 'd2': '原生 · 48×32K · 带栈', 'g1': '模式 3 · 48×32K · 分区 16', 'g2': '模式 3 · 48×32K · 完成回调',
            'g3': '模式 3 · 48×32K · GRAPH_FRONT', 'g4': '模式 3 · 48×32K · 关 split'}
    rows = []
    for k in order:
        r = q3[R[k]]
        t, a = r['trace'], r['attr']
        rows.append([f'<b>{k}</b> {desc[k]}', itl(R[k]), t['cpu_step_ms_mean'], t['gpu_span_per_step_ms'], t['per_step_ms']['gpu_idle'],
                     t['graph_launches_per_step'], a['launch']['main'], a['launch']['other'], a['sync']['other'], a['copy_']['calls']])
    for key, g in (('g5', g5), ('g6', g6)):
        if g and 'cpu' in g:
            rows.append([f'<b>{key}</b> {g["desc"]}', g['itl'], g['cpu'], g['gpu_span'], g['idle'], g['graphs'], g['launch_main'], g['launch_other'],
                         g['sync_other'], g['copy']])
    A('<div class="scroll">' + table(['变体', 'ITL ms', 'CPU 步长', 'GPU 步长', '未覆盖*', 'graph 发射', 'eager 发射（主）',
             'eager 发射（其他线程）', '其他线程同步', 'copy_'], rows) + '</div>'
      '<p class="muted">ITL 为两个 60 s 窗口均值；其余列为第 0 级 rank 0 trace 的每步均值（ms 或次/步）；"eager 发射"= graph 外的 cudaLaunchKernel，"其他线程"= 无 Python 帧的 C++ admission 线程。*未覆盖 = trace 内首尾 decode 步之间未被任何 kernel 覆盖的时间 ÷ 步数，含区间首尾，<b>不等于步内 GPU 空闲</b>：按相邻 kernel 间隙（&gt; 3 µs）计，步内空闲 c4 0.42、g4 0.37、g5 0.35、c6 0.34 ms/步，几乎相同。</p>')
    cats = ['8×32K', '24×64K', '48×32K']
    series = [('模式 3 全驻留', '#e15759', [itl(R['c3']), itl(R['c1']), m3_48]),
              ('模式 3 关 split（g4）', '#f28e2b', [None, None, g4_48]),
              ('原生', '#59a14f', [itl(R['c5']), itl(R['c2']), nat_48])]
    if g5:
        series.insert(2, ('关 split + 关 MPS（g5）', '#76b7b2', [None, None, g5['itl']]))
    c1 = card('ITL：模式 3 vs 原生', '合成稳态 decode，两次 60 s 窗口均值（ms）；48×32K 的模式 3 与原生取 c4/d1、c6/d2 的平均',
              legend([(s[0], s[1]) for s in series]) + bar_v_grouped(cats, series, vmin=0))
    gap_rows = [['8×32K', itl(R['c3']) - itl(R['c5'])], ['24×64K', itl(R['c1']) - itl(R['c2'])], ['48×32K', m3_48 - nat_48]]
    c2 = card('静态开销随批大小增长', '模式 3 − 原生（ms）',
              bar_h([r[0] for r in gap_rows], [('模式 3 − 原生', '#e15759', [r[1] for r in gap_rows])], label_w=90, nd=2) +
              '<p style="font-size:12.5px">与批大小同增：每层固定的发射、同步与元数据成本之外，还有随批增长的部分（每请求的检测、远端长度、合并，以及更长的 all-reduce 等待）。</p>')
    A(f'<div class="grid">{c1}{c2}</div>')

    A('<h3 class="sec">4.3 第 0 级 GPU 时间分解</h3>')
    cats_k = [('gemm_moe', 'GEMM / MoE', '#4e79a7'), ('nccl', 'NCCL（含 PP 等待）', '#bab0ac'), ('attention', 'attention', '#59a14f'),
              ('ukv', 'unified KV kernel', '#e15759'), ('other', '其他 kernel', '#f28e2b'), ('gpu_idle', '未被 kernel 覆盖（含区间首尾）', '#d4a6c8')]
    rows_v = ['c6 原生', 'g5 关 split + 关 MPS', 'g4 关 split', 'c4 模式 3', 'g1 分区 16', 'g2 完成回调', 'g3 GRAPH_FRONT']
    keys_v = ['c6', 'g5', 'g4', 'c4', 'g1', 'g2', 'g3']

    def pk(k, c):
        p = (g5['per_step_ms'] if k == 'g5' else q3[R[k]]['trace']['per_step_ms'])
        return p['ukv_wait'] + p['ukv_other'] if c == 'ukv' else p[c]
    series = [(lab, col, [pk(k, c) for k in keys_v]) for c, lab, col in cats_k]
    A(card('每步 GPU 时间（第 0 级 rank 0）', '按 kernel 类别互斥计入（重叠只算一次），单位 ms/步；48×32K 合成负载，30 步 trace',
           legend([(s[0], s[1]) for s in series]) + bar_h(rows_v, series, label_w=130, nd=1)))
    kd = extra.get('kernel_diff', [])
    if kd:
        cols = [k for k in ('m3', 'g4', 'g5', 'native') if k in kd[0]]
        names = {'m3': '模式 3（c4）', 'g4': '关 split（g4）', 'g5': '关 split + 关 MPS（g5）', 'native': '原生（c6）'}
        rows = [[esc(r['kernel']), *(f'{r[k][0]:.3f} <span class="muted">×{r[k][1]:.0f}</span>' for k in cols)] for r in kd]
        A(card('逐 kernel 对比（ms/步，×次数/步）', ' / '.join(names[k] for k in cols) + '；按与原生差值排序',
               table(['kernel'] + [names[k] for k in cols], rows)))
    A(NOTE43)

    A('<h3 class="sec">4.4 主机侧：主线程在等什么</h3>')
    st = extra.get('selftime', {})
    if st:
        rows = [[esc(r[0]), r[1], r[2]] for r in st.get('d1', [])]
        rows2 = [[esc(r[0]), r[1], r[2]] for r in st.get('d2', [])]
        A('<div class="grid">' + card('d1 模式 3：主线程自身耗时最多的帧', f'每步 {st["d1_step"]} ms；带 Python 栈的 trace，15 步',
                                      table(['帧', 'ms/步', '次/步'], rows)) +
          card('d2 原生：主线程自身耗时最多的帧', f'每步 {st["d2_step"]} ms', table(['帧', 'ms/步', '次/步'], rows2)) + '</div>')
    A('<div class="note"><b>原理到代码</b>：模式 3 主线程每步有 32.6 ms（55%）阻塞在 C++ <code>wait_staging_both_readers_done</code>：'
      '其中约 24 ms 是逐层调用（<code>flashmla.py:_forward_decode_split</code> → <code>worker_placement.py:retire_staging_partition:1274</code>，'
      '复用 staging 分区前等上一轮使用者的写回任务退役），约 8.5 ms 在步开始处（<code>gpu_model_runner.py:_retire_writebacks_before_commit:1424</code>：'
      '本步的块表提交会拷贝被延迟退役的组的行，必须先等上一步尾部各层的写回完成；批 48 时几乎每步都有请求跨块边界，因此几乎每步触发）。'
      '原生主线程的大头是 <code>shm_broadcast.acquire_read</code>（16.5 ms/步，等下一条调度消息），即主机跑在 GPU 前面、在空等。</div>')
    A('<div class="grid">' + card('C++ admission 线程（无 Python 帧的后台线程）每步的 CUDA 调用', 'd1 第 0 级 rank 0，15 步',
                                  table(['CUDA 调用', '次/步', 'ms/步'], [['cudaEventSynchronize', 14.5, 45.6], ['cudaLaunchKernel', 72.7, 0.36],
                                                                         ['cudaMemcpyAsync（分组结果 D2H）', 14.5, 0.08], ['cudaStreamWaitEvent', 14.5, 0.01],
                                                                         ['cudaEventRecord', 14.5, 0.01]])) +
      card('GPU 空闲时主线程在做什么（d1）', '第 0 级 kernel 间隙 &gt; 5 µs 合计 0.59 ms/步',
           table(['主线程所在位置', 'ms/步'], [['等 staging 分区退役（wait_staging_both_readers_done）', 0.211], ['写回步计划构建（_scan_writeback_step_cohorts）', 0.114],
                                         ['压缩 slot mapping（refresh_steady_decode）', 0.040], ['_build_attention_metadata', 0.025], ['_update_states', 0.020],
                                         ['其他', 0.18]])) + '</div>')
    A('<p>C++ admission 线程每层：等 GPU 到达本层检测点（<code>cudaEventSynchronize</code>，阻塞 45.6 ms/步，正常的等待）→ 分组结果 D2H → 规划 → 发射 5 个拷贝/分组 kernel。'
      '全驻留时没有任何缺页需要 admission，这一整套仍然每层执行（<code>worker_placement.py:AdmissionPipeline</code>，<code>UNIFIED_KV_ADMISSION_ASYNC=1</code> 默认开）。'
      '第 0 级 GPU 间隙只有 0.59 ms/步，说明在这一级主机锁步并没有造成大量 GPU 空闲——代价主要体现为额外的 GPU 工作和跨 rank 的 all-reduce 等待。</p>')

    A('<h3 class="sec">4.5 消融结果解读</h3>')
    rows = [
        ['g1 staging 分区 16', f'{itl(R["g1"])}', f'{q3[R["g1"]]["trace"]["cpu_step_ms_mean"]}', '主机提前量放大（CPU 步长 58.6 → 37.2 ms）但 ITL 不变 → 层内提前量不是瓶颈'],
        ['g2 admission 完成回调', f'{itl(R["g2"])}', f'{q3[R["g2"]]["trace"]["cpu_step_ms_mean"]}', '无变化'],
        ['g3 GRAPH_FRONT', f'{itl(R["g3"])}', f'{q3[R["g3"]]["trace"]["cpu_step_ms_mean"]}', 'V4 不读这个开关，空操作（与静态分析一致）'],
        ['c7 关 FUSED_SPLIT_GRAPH', f'{itl(R["c7"])}', f'{q3[R["c7"]]["trace"]["cpu_step_ms_mean"]}', '24×64K 下与 c1（45.3）相同；graph 46 次/步、copy_ 167 次/步，但被 PP 等待吸收'],
        ['c8 关 REMOTE_TAIL_GRAPH', f'{itl(R["c8"])}', f'{q3[R["c8"]]["trace"]["cpu_step_ms_mean"]}', '同上；graph 外发射 220 次/步，ITL 仍不变'],
        ['g4 关 split（WARM_POLICY=all）', f'{g4_48}', f'{q3[R["g4"]]["trace"]["cpu_step_ms_mean"]}', f'ITL −{m3_48 - g4_48:.1f} ms，主机锁步消失；是零 miss 优化的收益上限'],
    ]
    if g5:
        rows.append(['g5 关 split + 关 MPS', f'{g5["itl"]}', f'{g5["cpu"]}', g5['note']])
    if g6:
        rows.append(['g6 默认 split + 关 MPS', '—', '—', g6['note']])
    A(table(['变体', 'ITL ms', 'CPU 步长 ms', '解读'], rows, 'wrap'))

    A('<h3 class="sec">4.6 代码层发现</h3>')
    A(table(['问题', '位置', '现状', '影响'], [
        ['调度元数据不复用', '<code>models/deepseek_v4/nvidia/flashmla.py:1407、1576</code>',
         '局部与远端两次 <code>flash_mla_with_kvcache</code> 都传 <code>get_mla_metadata()[0]</code>（新建空对象，首次使用时在 kernel 内规划）；'
         '传入的 <code>swa_metadata.tile_sched_c4a</code> 与 builder 已建的 <code>tile_sched_c4a_remote</code>（<code>sparse_swa.py:833-865</code>）都没用上',
         '每步 33 次 <code>get_mla_metadata_kernel</code>（原生 3 次），约 0.6 ms GPU'],
        ['split 开关不看驻留', '<code>v1/unified_kv/config.py:874-883</code>',
         '<code>split_attention_enabled = warm_policy != "all" and role != "producer"</code>；驻留比例 1.0 时仍走 split',
         '全驻留时付全部 split 成本（g4 表明约 3.6 ms）'],
        ['无零远端快速路径', '<code>flashmla.py:1023-1025</code>',
         '刻意不把设备侧远端计数读回主机；远端 FlashMLA 与 <code>fused_merge_and_sink</code> 总是发射',
         '每步多 15 次 sparse attention + 15 次 combine/merge'],
        ['admission 无条件每层执行', '<code>v1/unified_kv/worker_placement.py</code>（AdmissionPipeline / AdmissionWorker）',
         '没有缺页时仍做检测 → D2H → 规划 → 拷贝，且模型线程要等写回退役',
         '其他线程 14.8 次同步/步、73 次发射/步；主线程 32.6 ms/步阻塞'],
        ['检测/发布链在 graph 外', '<code>flashmla.py:744</code> <code>@eager_break_during_capture(always=True)</code>',
         '整个 CSA MQA 在 FULL graph 的断点之间 eager 执行；segment graph 只覆盖 attention 部分',
         'graph 31 次/步（原生 16）、graph 外发射 115 次/步（原生 56）'],
        ['V3.2 专用开关', '<code>sparse_mla_split.py:90-94</code>、<code>fused_publish.py:31-34</code>',
         '<code>UNIFIED_KV_MLA_SINGLE_PASS</code>、<code>UNIFIED_KV_MLA_GRAPH_FRONT</code>、<code>UNIFIED_KV_FUSED_PUBLISH</code> 只在 V3.2 路径读取',
         '交接文档里"检查 SINGLE_PASS 为什么没降调用次数"的答案：V4 没接'],
        ['backend publish 被禁用', '<code>flashmla.py:1941-1952</code>', 'PP &gt; 1 或 conserve_pool 时强制关闭', '发布只能在主线程做'],
    ], 'wrap'))
    A('<p class="muted">交接文档 3.3 节中"主线程 <code>aten::copy_</code> 每步 27 次"并不是模式 3 特有的差异：带栈 trace 显示模式 3 每步 48 次、原生 53 次；'
      '模式 3 多出的 0.8 ms 主要是 <code>block_table.commit_rows</code> 的 4 次拷贝（1.1 ms，含 1 次事件同步）。</p>')

    # ---------------------------------------------------------------- 5 P crash
    A('<h2 id="pcrash">5 附带发现：P 调度器"停滞泄压"路径导致 P 崩溃（e1）</h2>')
    A('<p><b>原理</b>：块池接近满时，调度器为防止死锁会在停滞超时后释放某个"已加载、在等待"的请求的 KV；如果释放后不同步更新 worker 侧的请求状态，'
      '或该请求随后以"恢复"身份重新调度，worker 与调度器对请求集合的认知就会分叉。</p>')
    A(table(['时刻', '事件'], [
        ['18:20:40', 'P EngineCore：<code>scheduler.py:1588</code> "Scheduler stalled for 11 s with nothing running; freeing the KV of loaded waiting request '
                     'chatcmpl-871cfdac-… (178176 computed tokens, 5 candidates)"；此时 P KV 占用 0.997'],
        ['18:20:46', '同一请求出现在 <code>scheduled_cached_reqs.resumed_req_ids</code> 中；P 的 4 个 worker 在 <code>gpu_model_runner.py:1695</code> '
                     '<code>_update_states</code> 的 <code>self.requests[req_id]</code> 抛 <code>KeyError</code>'],
        ['18:20:46', 'P EngineCore "encountered a fatal error"，API server output_handler 失败'],
        ['18:21:16', 'D 侧 NIXL 报 <code>NIXL_ERR_REMOTE_DISCONNECT</code>，之后 AIPerf 收到 2,273 个 500 和若干连接错误'],
    ], 'wrap'))
    A('<p>其他机器上的 <code>headrb1_fix/scheduler.py</code> 被改成了 "valvefix" 版本（交接文档 1.2 节），很可能就是针对这条路径。e3 同配置完整跑完未复现，属于偶发。'
      '这与问题 1 的 P 块池压力直接相关，交由问题 1 一并处理。</p>')

    # ---------------------------------------------------------------- 6 opt
    A('<h2 id="opt">6 优化建议（按预期收益排序）</h2>')
    A('<h3 class="sec">6.1 问题 2（D 调度器与 worker 控制面）</h3>')
    A(table(['#', '改动', '针对', '预期收益', '难度'], [
        ['1', '<code>page_frequency</code> / <code>page_last_access_step</code> 改为按请求分桶（<code>dict[req_id, dict[page, …]]</code>），释放时整桶删除；'
              '<code>_admission_results_by_identity</code> 同样按请求索引', '释放中 40% 的全量扫描，且消除随并发增长的准二次方项', '释放 −40% 以上，≈ −2 ms/步', '低'],
        ['2', 'residency 记录批量化：准入用 <code>ensure_remote_many</code> / 新增 <code>initialize_local_many</code>，一次加锁；释放用一次批量"整请求退场"替代逐页两次 transition；'
              '历史 deque 默认关闭或按需开启；<code>discard_request</code> 用 (namespace, request) → 桶 的二级索引', '准入 64% + 释放 33%', '准入、释放各 −50% 以上，≈ −4 ms/步', '中'],
        ['3', '把准入 / 释放的簿记移出 D 调度关键路径：释放异步化（先把块标记为待回收，下一步空闲时分批处理），准入分片（每步只处理一部分页，未处理的页标为 REMOTE 默认值）',
              '剩余的同步耗时', '长步基本消除', '中高'],
        ['4', 'worker 侧：<code>_read_static_warm_blocks</code> 的 NIXL 读改为异步提交、下一步检查完成；staging 分区退役等待改为在 GPU 流上等事件而非主机阻塞', '等 worker 类长步（4.3 ms/步）', '−2 ~ −4 ms/步', '中'],
        ['5', '锁定 filelock 版本或在进程启动早期屏蔽其审计钩子', '所有 <code>id()</code> 热路径', '释放 −10%，全局小幅收益', '低'],
    ], 'wrap'))
    A('<p><b>验证方式</b>：甲对用 e3 的配置（<code>diag_dstep</code> + SM 扣减）复跑 AgentX p64，看长步占比、摊销 ms/步和 AIPerf ITL；目标是长步摊销接近原生（&lt; 1 ms/步）。</p>')
    A('<h3 class="sec">6.2 问题 3（D decode 路径）</h3>')
    A(table(['#', '改动', '预期收益', '难度'], [
        ['1', '局部 / 远端 attention 复用 <code>tile_sched_c4a</code> / <code>tile_sched_c4a_remote</code>，不再每次 <code>get_mla_metadata()</code>', '≈ −0.6 ms GPU/步，少 30 次规划', '低'],
        ['2', '当某层（或整步）没有远端页时跳过远端 attention、合并、发布与 admission 分组：可用设备侧标志在 graph 内条件执行，或在请求全驻留时由主机静态判定', '上限 ≈ g4 的 −3.6 ms', '中'],
        ['3', 'split 开关同时看驻留：驻留比例为 1 或请求全部 warm 时走单遍 attention', '全驻留场景直接拿到 g4 的收益', '低'],
        ['4', '没有缺页时 admission 线程不做 D2H / 规划 / 拷贝，模型线程不等写回退役', '去掉 14.8 次/步的跨线程同步与 73 次发射', '中'],
        ['5', '把检测 + 发布链收进 segment graph（V4 版 GRAPH_FRONT）', '每层少 5–8 次 eager 发射', '高'],
        ['6', 'MPS 成本（≈ 1.3 ms，小 kernel 普遍慢 10–40%）：peer fetch 要求 D worker 作为 MPS 客户端（copy engine 的常驻 CTA 要跑在 P 卡上），''可考虑只让发射 copy engine 的上下文走 MPS、D 自身计算不走 MPS（拆进程或单独上下文），或评估 MPS 的 active thread 设置', '≈ −1.3 ms', '中高'],
        ['7', '定位关 split、关 MPS 后仍剩的 ≈ 2.6 ms：kernel 总量已与原生相同，差在 <code>multimem_all_reduce</code>（+1.05 ms，rank 到达偏差）与级间等待；''下一步看第 1 级与各 TP rank 的 trace 对齐', '≈ −2.6 ms', '待定'],
    ], 'wrap'))
    A('<p><b>验证方式</b>：乙对用合成负载（全驻留，8 / 24 / 48 个请求）对比原生的 ITL、GPU 时间分解、graph 外发射与同步次数；再在 AgentX p64 上复测。</p>')

    # ---------------------------------------------------------------- 7 method
    A('<h2 id="method">7 方法、工具与改动</h2>')
    A('<h3 class="sec">7.1 D 端逐步计时与栈采样（diag_dstep）</h3>')
    A('<p><b>原理</b>：要把"某一步很长"归因到具体代码，需要同时具备 (a) 每一步在调度进程与各 worker 中的分段耗时（可与墙钟对齐），(b) 长步发生时主线程正在执行的调用栈。'
      '前者用方法包装实现，后者用一个独立线程定期读取主线程栈帧（只在当前段超过阈值后采样，开销集中在长步上）。</p>')
    A(table(['进程', '记录', '字段'], [
        ['EngineCore（A 机）', '<code>loop_*.jsonl</code>，每次忙循环迭代一行', '输入队列耗时、引擎步耗时、各段 {标签: [秒, 次数]}：sched、update、wait（等 worker 输出）、rpc.&lt;方法&gt;、'
                                                              'aborts、flush、post、client.&lt;类型&gt;、conn.&lt;connector 方法&gt;、sched._update_from_kv_xfer_finished 等；调度的 token / 请求数；长迭代的栈'],
        ['Worker（A、B 机，每 rank 一个）', '<code>rpc_*.jsonl</code>，每次 RPC 一行', '方法名、等调度消息的时间、调用耗时、回传耗时、CUDA 事件测得的 GPU 跨度、PP 等待、connector 方法分段、长调用的栈'],
    ], 'wrap'))
    A('<p>开关：<code>UKV_DSTEP=1</code>，只在 D 进程生效（以 <code>VLLM_NIXL_SIDE_CHANNEL_PORT=5659</code> 识别，模式 2 / 3 通用）；'
      '<code>UKV_DSTEP_LONG_S</code>（0.12）、<code>UKV_DSTEP_AFTER_S</code>（0.06）、<code>UKV_DSTEP_SAMPLE_S</code>（0.005）；<code>DIAG_SITE_CHAIN</code> 串联 SM 扣减 hook；'
      '<code>UKV_NO_FILELOCK_AUDIT=1</code> 在 D 上去掉 filelock 审计钩子。worker 的 <code>worker_busy_loop</code> 由钩子重新实现（逻辑与原版一致，加入计时）。</p>')
    A('<h3 class="sec">7.2 文件与改动清单</h3>')
    A(table(['位置', '内容'], [
        ['<code>diag_dstep/sitecustomize.py</code>（甲 A/B）', 'D 端逐步计时 + 栈采样 + filelock 钩子屏蔽'],
        ['<code>diag_dstep/analyze_dstep.py</code>、<code>show_dstep.py</code>', '单次运行的汇总（步间隔、长步段归因、worker 统计）'],
        ['<code>diag_dstep/report_data_q2.py</code>、<code>make_report_q2q3.py</code>', '本报告的数据提取与 HTML 生成'],
        ['<code>diag_dprof/attribute_stack_trace.py</code>（甲、乙）', '带栈 trace：把同步、拷贝、发射、graph 发射归因到最内层的 vllm 帧'],
        ['<code>diag_dprof/trace_selftime.py</code>、<code>trace_gpu_idle.py</code>、<code>trace_callers.py</code>', '主线程自身耗时、GPU 空闲时主线程位置、指定调用的调用者链'],
        ['乙 <code>scripts3m/start_3m.sh</code>（A、B）', '新增 <code>UKV_D_PROFILER_WITH_STACK</code>；原件 <code>start_3m.sh.pre_stack</code>'],
        ['乙 <code>scripts3m/run_case_3m.py</code>（A）', '新增 <code>AGX_SKIP_PEER_FETCH_WARMUP=1</code>（关 split 时 peer fetch 不会 READY）；原件 <code>run_case_3m.py.pre_skipwarm</code>'],
        ['甲 <code>runs3m/q2b_dstep_1102/</code>', 'e1 / e3 / e2 运行目录（<code>queue.sh</code> 在 e1 运行中按 PID 停止，后续由 <code>queue2.sh</code> 执行）；<code>report/q2_data.json</code>'],
        ['乙 <code>runs3m/q3s_stack_1102/</code>、<code>q3g_ablate_1102/</code>', 'd1 / d2、g1–g6；g4 的两次失败保留为 <code>g4_warmall.failed</code>（token buffer 冲突）、<code>g4_warmall.failed2</code>（peer fetch 预热超时）'],
        ['本机 <code>runs3m_yi/q3s_stack_1102/</code>、<code>runs3m_yi/report/</code>', 'd1 / d2 的 rank 0 trace 与分析文本；<code>q3_runs.json</code>'],
    ], 'wrap'))
    A('<h3 class="sec">7.3 复现命令</h3>')
    A('<pre># 甲对：模式 3 AgentX p64 + D 逐步计时（e3 配置），参考 runs3m/q2b_dstep_1102/queue2.sh\n'
      'A=/dockerdata/agentx_repro; T=$A/trees/headrb1_leakfix\n'
      'UKV_TREE_NAME=headrb1_leakfix UKV_MAX_BATCHED_TOKENS=8192 UKV_D_PROFILER_ITERS=60 UKV_D_PROFILER_DIR=$RUN/dtrace \\\n'
      'UKV_EXTRA_ENV="PYTHONPATH=$A/diag_dstep:$T:${T}_ext DIAG_SITE_CHAIN=$A/diag_smcut/sitecustomize.py UKV_DSTEP=1 UKV_DIAG_OUT=$RUN/dstep \\\n'
      '  SMCUT_RESERVE=5 SMCUT_MARLIN_RESERVE=5 LD_PRELOAD=$A/diag_smcut/smcut_shim.so UKV_NO_FILELOCK_AUDIT=1" \\\n'
      '  bash $A/scripts3m/run_3m.sh pair_jia.env $RUN ukv-store 64:1800\n\n'
      '# 汇总（A 机 dstep 拷到 a/，B 机拷到 b/，AIPerf 导出拷到 case/perf_out/aiperf/）\n'
      'python diag_dstep/analyze_dstep.py CASE a b --json out.json\n\n'
      '# 乙对：合成 decode 带栈 profile（参考 runs3m/q3s_stack_1102/queue.sh）\n'
      'UKV_D_PROFILER_WITH_STACK=true UKV_D_PROFILER_ITERS=15 DPROF_N=48 DPROF_PROMPT=32768 UKV_EXTRA_ENV="UNIFIED_KV_RESIDENT_PAGE_RATIO=1.0" \\\n'
      '  bash scripts3m/run_3m.sh pair_yi.env $RUN ukv-store 48:0 -- \'"$VLLM_PYTHON" "$AGX_ROOT/diag_dprof/decode_profile_hook.py"\'\n'
      'python diag_dprof/attribute_stack_trace.py $RUN/dtrace/dp0_pp0_tp0_*.gz\n'
      'python diag_dprof/trace_selftime.py $RUN/dtrace/dp0_pp0_tp0_*.gz</pre>')

    # ---------------------------------------------------------------- 8 todo
    A('<h2 id="todo">8 局限与待办</h2><ul class="notes">'
      '<li>问题 2 的长步归因基于主线程栈采样（5 ms 间隔），各类占比是采样比例；分段耗时是精确计时。worker 侧只分析了每级 rank 0。</li>'
      '<li>e1 只有 11.75 分钟有效数据；e3 与 e1 的负载不完全相同（平均批 16.5 vs 14.9），filelock A/B 的结论以"钩子样本归零、释放耗时未降"为依据，不是严格同负载对照。</li>'
      '<li>问题 3 的消融都在合成负载上，AgentX 下批更小且有真实缺页，静态开销的绝对值会不同；建议优化后在 AgentX p64 上复测。</li>'
      '<li>关 split、关 MPS（g5）后 ITL 仍比原生高约 2.6 ms，kernel 总量已相同，差在 all-reduce 与级间等待，只看了第 0 级 rank 0，尚未定位到代码；''g6 证明 split 路径不能关 MPS（peer fetch 硬性要求）。</li>' +
      '<li>P 端"停滞泄压"崩溃需要在问题 1 中修复；修复前长时间压测仍有偶发中断的风险。</li></ul>')
    A('<footer>数据来源：甲 <code>runs3m/q2b_dstep_1102/{e1_m3_p64,e3_m3_p64_noaudit,e2_m2_p64}</code>（diag_dstep、AIPerf 导出）、'
      '<code>runs3m/q2_itl_1102/{b1,b2}</code>；乙 <code>runs3m/{q3_dstatic_1102,q3s_stack_1102,q3g_ablate_1102}</code>（hook0.log ITL 窗口、第 0 级 rank 0 trace）。'
      '代码树 <code>trees/headrb1_leakfix</code>。生成：<code>diag_dstep/make_report_q2q3.py</code>。</footer></main></body></html>')
    open(out_path, 'w').write(''.join(parts))
    print('wrote', out_path, sum(len(p) for p in parts), 'bytes')


def bar_v_grouped_h(cats, series, width=620):
    """Grouped horizontal bars (one row per category, one bar per series)."""
    row_h = 16 * len(series) + 10
    label_w = 230
    h = 10 + row_h * len(cats) + 22
    plot_w = width - label_w - 50
    vmax = max([v for s in series for v in s[2]] + [1]) * 1.08
    out = [svg_open(width, h)]
    for k in range(5):
        x = label_w + plot_w * k / 4
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="6" y2="{h - 20}" stroke="#eceff4"/>')
        out.append(f'<text x="{x:.1f}" y="{h - 6}" text-anchor="middle" font-size="10" fill="#8a919d">{vmax * k / 4:.0f}%</text>')
    for i, c in enumerate(cats):
        y0 = 8 + i * row_h
        out.append(f'<text x="{label_w - 6}" y="{y0 + row_h / 2 + 3:.1f}" text-anchor="end" font-size="11.5" fill="#2b3038">{esc(c)}</text>')
        for j, (name, color, vals) in enumerate(series):
            v = vals[i]
            y = y0 + 4 + j * 16
            w = plot_w * v / vmax
            out.append(f'<rect x="{label_w}" y="{y}" width="{max(w, 0.6):.1f}" height="12" fill="{color}" rx="2"><title>{esc(c)} · {esc(name)}: {v:.1f}%</title></rect>')
            out.append(f'<text x="{label_w + w + 4:.1f}" y="{y + 10}" font-size="10.5" fill="#2b3038">{v:.1f}%</text>')
    out.append('</svg>')
    return ''.join(out)


if __name__ == '__main__':
    main()
