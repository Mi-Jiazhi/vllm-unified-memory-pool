#!/usr/bin/env python3
"""Render REPORT_m3_decode_opt_20261104.html (mode-3 D decode optimisation, 11-04).

Usage: make_report_m3opt_1104.py OUT.html

All numbers are copied from the 11-04 runs (see PLAN_m3_decode_opt_20261104.md
"进展记录"); charts and diagrams are inline SVG, no external assets.
"""

import html
import sys

E = html.escape
RUN_COLOR = {"e3": "#e15759", "f1": "#f28e2b", "g1": "#4e79a7", "g2": "#76b7b2", "e2": "#59a14f"}
CLS = {"准入": "#e15759", "释放": "#f28e2b", "worker": "#4e79a7"}


# ----------------------------------------------------------------------------
# SVG helpers
# ----------------------------------------------------------------------------
def _svg(w, h, body):
    return (f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" font-family="inherit">'
            + body + "</svg>")


def _text(x, y, s, size=11, anchor="middle", color="#22262e", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{color}" font-weight="{weight}">{E(str(s))}</text>')


def _axis(x0, y0, w, h, ymax, ticks=5, unit=""):
    out = []
    for i in range(ticks + 1):
        v = ymax * i / ticks
        y = y0 + h - h * i / ticks
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + w}" y2="{y:.1f}" stroke="#eceef2"/>')
        out.append(_text(x0 - 6, y + 4, f"{v:g}", 10, "end", "#7a828e"))
    if unit:
        out.append(_text(x0 - 6, y0 - 8, unit, 10, "end", "#7a828e"))
    return "".join(out)


def grouped_bars(cats, series, ymax, unit="", w=620, h=280, fmt="{:g}", note=None):
    x0, y0, pw, ph = 52, 28, w - 70, h - 78
    out = [_axis(x0, y0, pw, ph, ymax, unit=unit)]
    gw = pw / len(cats)
    bw = min(34, gw * 0.8 / len(series))
    for i, cat in enumerate(cats):
        gx = x0 + gw * i + (gw - bw * len(series)) / 2
        for j, (_, color, vals) in enumerate(series):
            v = vals[i]
            if v is None:
                continue
            bh = ph * min(v, ymax) / ymax
            x = gx + j * bw
            out.append(f'<rect x="{x:.1f}" y="{y0 + ph - bh:.1f}" width="{bw - 3:.1f}" height="{bh:.1f}" '
                       f'rx="2" fill="{color}"/>')
            out.append(_text(x + (bw - 3) / 2, y0 + ph - bh - 4, fmt.format(v), 9.5))
        for k, part in enumerate(cat.split("\n")):
            out.append(_text(x0 + gw * i + gw / 2, y0 + ph + 16 + 13 * k, part, 11))
    lx = x0
    for label, color, _ in series:
        out.append(f'<rect x="{lx}" y="{h - 22}" width="11" height="11" rx="2" fill="{color}"/>')
        out.append(_text(lx + 15, h - 12, label, 11, "start"))
        lx += 22 + 7.5 * len(label) + 20
    if note:
        out.append(_text(w - 6, h - 12, note, 10, "end", "#7a828e"))
    return _svg(w, h, "".join(out))


def stacked_bars(cats, stacks, ymax, unit="", w=620, h=280, totals=True):
    x0, y0, pw, ph = 52, 28, w - 70, h - 78
    out = [_axis(x0, y0, pw, ph, ymax, unit=unit)]
    gw = pw / len(cats)
    bw = min(56, gw * 0.55)
    for i, cat in enumerate(cats):
        x = x0 + gw * i + (gw - bw) / 2
        acc = 0.0
        for _, color, vals in stacks:
            v = vals[i]
            if not v:
                continue
            bh = ph * v / ymax
            out.append(f'<rect x="{x:.1f}" y="{y0 + ph - ph * acc / ymax - bh:.1f}" width="{bw:.1f}" '
                       f'height="{bh:.1f}" fill="{color}"/>')
            if bh > 13:
                out.append(_text(x + bw / 2, y0 + ph - ph * acc / ymax - bh / 2 + 4, f"{v:g}", 9.5, color="#fff"))
            acc += v
        if totals:
            out.append(_text(x + bw / 2, y0 + ph - ph * acc / ymax - 5, f"{acc:.2f}", 10.5, weight=600))
        for k, part in enumerate(cat.split("\n")):
            out.append(_text(x0 + gw * i + gw / 2, y0 + ph + 16 + 13 * k, part, 11))
    lx = x0
    for label, color, _ in stacks:
        out.append(f'<rect x="{lx}" y="{h - 22}" width="11" height="11" rx="2" fill="{color}"/>')
        out.append(_text(lx + 15, h - 12, label, 11, "start"))
        lx += 22 + 9 * len(label) + 16
    return _svg(w, h, "".join(out))


def hbars(items, vmax, unit="", w=620, label_w=270, fmt="{:.1f}", bar_h=20):
    h = 24 + len(items) * (bar_h + 8) + 10
    pw = w - label_w - 70
    out = []
    for i, (label, v, color) in enumerate(items):
        y = 16 + i * (bar_h + 8)
        out.append(_text(label_w - 8, y + bar_h / 2 + 4, label, 11, "end"))
        bw = pw * min(v, vmax) / vmax
        out.append(f'<rect x="{label_w}" y="{y}" width="{max(bw, 1):.1f}" height="{bar_h}" rx="3" fill="{color}"/>')
        out.append(_text(label_w + bw + 6, y + bar_h / 2 + 4, fmt.format(v) + unit, 10.5, "start"))
    return _svg(w, h, "".join(out))


def waterfall(steps, ymin, ymax, ref=None, w=620, h=290):
    """steps: (label, value, kind) with kind in start / delta / end."""
    x0, y0, pw, ph = 52, 30, w - 70, h - 90
    out = []
    for i in range(6):
        v = ymin + (ymax - ymin) * i / 5
        y = y0 + ph - ph * i / 5
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + pw}" y2="{y:.1f}" stroke="#eceef2"/>')
        out.append(_text(x0 - 6, y + 4, f"{v:g}", 10, "end", "#7a828e"))
    out.append(_text(x0 - 6, y0 - 10, "ms", 10, "end", "#7a828e"))

    def ypos(v):
        return y0 + ph - ph * (v - ymin) / (ymax - ymin)

    gw = pw / len(steps)
    bw = gw * 0.56
    level = None
    for i, (label, v, kind) in enumerate(steps):
        x = x0 + gw * i + (gw - bw) / 2
        if kind in ("start", "end"):
            top, bot, color, txt = v, ymin, "#5b6577" if kind == "start" else "#1c7c3c", f"{v:.2f}"
            level = v
        else:
            new = level + v
            top, bot = max(level, new), min(level, new)
            color = "#d62728" if v > 0 else "#2ca02c"
            txt = f"{v:+.2f}"
            level = new
        out.append(f'<rect x="{x:.1f}" y="{ypos(top):.1f}" width="{bw:.1f}" height="{ypos(bot) - ypos(top):.1f}" '
                   f'rx="2" fill="{color}"/>')
        out.append(_text(x + bw / 2, ypos(top) - 5, txt, 10.5, weight=600))
        for k, part in enumerate(label.split("\n")):
            out.append(_text(x0 + gw * i + gw / 2, y0 + ph + 16 + 13 * k, part, 10.5))
    if ref is not None:
        label, v = ref
        y = ypos(v)
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + pw}" y2="{y:.1f}" stroke="#59a14f" '
                   f'stroke-dasharray="5 4" stroke-width="1.6"/>')
        out.append(_text(x0 + 4, y + 14, f"{label} {v:.2f}", 10.5, "start", "#2e7d32", 600))
    return _svg(w, h, "".join(out))


def lanes(spec, t_max, w=860, lane_h=34, label_w=150, title_ticks=None, arrows=(), notes=()):
    """spec: list of (lane label, [(t0, t1, text, color, style)]); style '' / 'hatch' / 'dash'."""
    h = 34 + len(spec) * (lane_h + 16) + 30 + 18 * len(notes)
    pw = w - label_w - 20
    out = ['<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" '
           'patternTransform="rotate(45)"><rect width="6" height="6" fill="#f3f4f7"/>'
           '<line x1="0" y1="0" x2="0" y2="6" stroke="#c4c9d2" stroke-width="2"/></pattern>'
           '<marker id="arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
           '<path d="M0,0 L8,4 L0,8 z" fill="#5b6577"/></marker></defs>']

    def tx(t):
        return label_w + pw * t / t_max

    for i, (label, blocks) in enumerate(spec):
        y = 28 + i * (lane_h + 16)
        out.append(_text(label_w - 10, y + lane_h / 2 + 4, label, 11.5, "end", weight=600))
        out.append(f'<line x1="{label_w}" y1="{y + lane_h + 4}" x2="{label_w + pw}" y2="{y + lane_h + 4}" '
                   f'stroke="#eceef2"/>')
        for t0, t1, text, color, style in blocks:
            x, bw = tx(t0), tx(t1) - tx(t0)
            fill = "url(#hatch)" if style == "hatch" else color
            stroke = f'stroke="{color}" stroke-width="1.5"' if style in ("hatch", "dash") else ""
            dash = 'stroke-dasharray="4 3"' if style == "dash" else ""
            out.append(f'<rect x="{x:.1f}" y="{y}" width="{bw:.1f}" height="{lane_h}" rx="4" fill="{fill}" '
                       f'{stroke} {dash}/>')
            tc = "#22262e" if style in ("hatch", "dash") else "#fff"
            if text and bw < sum(10.5 if ord(c) > 255 else 6.2 for c in text) + 8:
                out.append(_text(x + bw / 2, y - 3, text, 10, color="#5b6577", weight=600))
            elif text:
                out.append(_text(x + bw / 2, y + lane_h / 2 + 4, text, 10.5, color=tc, weight=600))
    for (la, ta), (lb, tb), text in arrows:
        ya = 28 + la * (lane_h + 16) + lane_h / 2
        yb = 28 + lb * (lane_h + 16) + lane_h / 2
        out.append(f'<line x1="{tx(ta):.1f}" y1="{ya:.1f}" x2="{tx(tb):.1f}" y2="{yb:.1f}" stroke="#5b6577" '
                   f'stroke-width="1.4" marker-end="url(#arr)"/>')
        if text:
            out.append(_text((tx(ta) + tx(tb)) / 2 + 6, (ya + yb) / 2, text, 10, "start", "#5b6577"))
    yb = 28 + len(spec) * (lane_h + 16)
    if title_ticks:
        for t, s in title_ticks:
            out.append(f'<line x1="{tx(t):.1f}" y1="{yb - 6}" x2="{tx(t):.1f}" y2="{yb}" stroke="#9aa2ae"/>')
            out.append(_text(tx(t), yb + 12, s, 10, color="#7a828e"))
    for k, n in enumerate(notes):
        out.append(_text(label_w, yb + 30 + 18 * k, n, 11, "start", "#5b6577"))
    return _svg(w, h, "".join(out))


def flow(boxes, edges, w=860, h=230):
    """boxes: id -> (x, y, w, h, text lines, fill); edges: (a, b, label)."""
    out = ['<defs><marker id="arr2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
           '<path d="M0,0 L8,4 L0,8 z" fill="#5b6577"/></marker></defs>']
    for a, b, label in edges:
        ax, ay, aw, ah = boxes[a][:4]
        bx, by, bw, bh = boxes[b][:4]
        x1, y1 = ax + aw / 2, ay + ah / 2
        x2, y2 = bx + bw / 2, by + bh / 2
        if abs(x2 - x1) > abs(y2 - y1):
            x1 = ax + aw if x2 > x1 else ax
            x2 = bx if x2 > x1 else bx + bw
        else:
            y1 = ay + ah if y2 > y1 else ay
            y2 = by if y2 > y1 else by + bh
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#5b6577" '
                   f'stroke-width="1.4" marker-end="url(#arr2)"/>')
        if label:
            out.append(_text((x1 + x2) / 2 + 4, (y1 + y2) / 2 - 4, label, 10.5, "start", "#5b6577", 600))
    for x, y, bw, bh, lines, fill in boxes.values():
        out.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="8" fill="{fill}" stroke="#c9ced8"/>')
        for k, line in enumerate(lines):
            out.append(_text(x + bw / 2, y + bh / 2 + 4 + (k - (len(lines) - 1) / 2) * 15, line, 11.5,
                             weight=600 if k == 0 else 400))
    return _svg(w, h, "".join(out))


def card(title, unit, body, legend=None):
    leg = ""
    if legend:
        leg = '<div class="legend">' + "".join(
            f'<span><i style="background:{c}"></i>{E(t)}</span>' for t, c in legend) + "</div>"
    return (f'<div class="card"><h3>{E(title)}</h3><div class="unit">{unit}</div>{leg}'
            f'<div class="scroll">{body}</div></div>')


def table(head, rows, cls=""):
    th = "".join(f"<th>{h}</th>" for h in head)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>'


# ----------------------------------------------------------------------------
# Content
# ----------------------------------------------------------------------------
def build() -> str:
    css = CSS
    parts = []
    a = parts.append
    a(f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" '
      f'content="width=device-width, initial-scale=1"><title>模式 3 D 端 decode 优化：进展与后续（11-04）</title>'
      f'<style>{css}</style></head><body>')
    a('<header><h1>模式 3 D 端 decode 优化：本轮进展、根因分析与后续工作</h1>'
      '<div class="sub">2026-11-04 · DeepSeek V4 Pro（b5968e91）PP2×TP4 · 甲对 A 28.12.25.181 / B 28.12.128.166 · '
      'worktree <code>/dockerdata/wt-ukv-q2opt</code> 分支 <code>ukv-q2opt-1103</code>（HEAD <code>bc62568f31</code>）· '
      '计划与逐条记录见同目录 <code>PLAN_m3_decode_opt_20261104.md</code></div></header><main>')

    a('<div class="callout"><span class="pill">一句话</span>'
      '本轮把 D 端的两类开销都压下来了：<b>全驻留稳态 decode 与原生只差 0.26 ms/步</b>（T1，原 4.75 ms）；'
      '<b>AgentX p64 的 ITL 83.7 → 61.4 ms、长步摊销 14.4 → 2.28 ms/步</b>（T3 g1）。吞吐没涨，因为系统受 P 端（问题 1）限制。'
      '剩下最大的长步来源已定位到<b>请求结束时同步执行的 unified KV archive（D 把 KV 交还 P 供下一轮复用）</b>，'
      '它属于问题 1 链路，<b>是否由 D 侧改动需要用户拍板</b>。g3（AgentX 替代里程碑 + fetch 等待计时）11:43 在 Mooncake store 启动阶段失败（vLLM 未启动），12:06 以 g3b 重跑，约 13:40 结束。</div>')

    a('<div class="kpi">'
      + "".join(f'<div class="k"><b>{v}</b><span>{t}</span></div>' for v, t in (
          ("83.7 → 61.4 ms", "AgentX ITL 均值（e3 → g1）"),
          ("14.4 → 2.28", "AgentX 长步摊销 ms/步"),
          ("4.75 → 0.26 ms", "T1 全驻留静态差（对原生）"),
          ("1.0 → 0.01", "T2 长步摊销 ms/步"),
      )) + '</div>')

    a('<div class="toc"><b>目录</b>：'
      '<a href="#s1">1. 结果总览</a> · <a href="#s2">2. 本轮各项优化</a> · <a href="#s3">3. W1(b) 根因分析</a> · '
      '<a href="#s4">4. 正确性与已知问题</a> · <a href="#s5">5. 下一个 session 的执行清单</a> · <a href="#s6">6. 参考</a></div>')

    # ---------------- 1 ----------------
    a('<h2 id="s1">1. 结果总览<small>AgentX p64 口径：AIPerf 正式窗口 1800 s，剔除 D profile 触发后 120 s；'
      '该口径复现 e3 14.36、f1 6.51 ms/步</small></h2>')
    a('<div class="grid">')
    a(card("AgentX p64：ITL", "ms；e3 = 优化前（headrb1_leakfix），f1 = 上一里程碑，g1 = 本轮（q2opt4 + W8），e2 = 原生（batch 是模式 3 的两倍）",
           grouped_bars(["e3", "f1", "g1", "e2 原生"],
                        [("ITL 均值", "#4e79a7", [83.7, 68.9, 61.4, 69.2]),
                         ("ITL p90", "#a0cbe8", [96.8, 78.6, 70.4, 76.3])], 110, "ms")))
    a(card("AgentX p64：长步（≥120 ms）摊销到每步", "ms/步，按长步成因分类；g2 为崩溃前约 12 分钟的 D 侧数据",
           stacked_bars(["e3", "f1", "g1", "g2*", "e2 原生"],
                        [("准入", CLS["准入"], [5.38, 2.14, 0.22, 0.14, 0]),
                         ("释放", CLS["释放"], [4.70, 0.56, 0.24, 0.20, 0]),
                         ("worker", CLS["worker"], [4.28, 3.81, 1.83, 1.74, 0.01])], 15, "ms/步")))
    a(card("AgentX p64：D 步长分布", "ms；p99 从 482 降到 134",
           grouped_bars(["e3", "f1", "g1", "e2 原生"],
                        [("中位", "#9c755f", [63.7, 54.9, 53.3, 68.7]),
                         ("均值", "#bab0ac", [73.7, 63.7, 57.1, 65.4]),
                         ("p99", "#e15759", [482.2, 267.8, 134.1, 89.7])], 500, "ms")))
    a(card("全驻留稳态（T1，24×32K）：逐项贡献", "ms/步（两窗口 ITL 均值）；绿色虚线 = 原生",
           waterfall([("leakfix", 44.56, "start"), ("q2opt\n簿记", -1.70, "delta"), ("+W1a+W3\n(q2opt2)", 0.98, "delta"),
                      ("+W4\n快路径", -2.89, "delta"), ("+W8\n块表重叠", -1.68, "delta"),
                      ("+D 不走\nMPS", -0.90, "delta"), ("结果", 38.37, "end")], 36, 46, ("原生", 38.11))))
    a('</div>')
    a(table(["", "e3 优化前", "f1", "<b>g1 本轮</b>", "e2 原生"], [
        ["输出吞吐 tok/s", "186.0", "192.7", "192.8", "327.7"],
        ["TTFT 均值 / p90 s", "89.4 / 153.9", "91.9 / 140.0", "100.7 / 163.1", "12.4 / 29.0"],
        ["ITL 均值 / p90 ms", "83.7 / 96.8", "68.9 / 78.6", '<span class="best">61.4 / 70.4</span>', "69.2 / 76.3"],
        ["D 平均 batch", "16.5", "15.2", "13.4", "26.1"],
        ["长步摊销 ms/步（准入 / 释放 / worker）", "14.36（5.38 / 4.70 / 4.28）", "6.51（2.14 / 0.56 / 3.81）",
         '<span class="best">2.28（0.22 / 0.24 / 1.83）</span>', "0.01"],
        ["请求数 / 错误", "410 / 0", "428 / 0", "428 / 0", "770 / 0"],
    ]))
    a('<div class="note">吞吐不变、batch 变小：系统受 P 端（问题 1）限制，D 变快后同时在 D 上解码的请求反而少了，D 侧改进体现为 ITL 与尾延迟。'
      'TTFT +8.8 s 中约 1 s 来自 W1a（每请求约 22 片 warm 读、每步一片，约 22 步才报加载完成；W1(a) 续已减半），其余大概率是 P 端排队波动。</div>')
    a('<div class="note red">g2（q2opt5，含 W1(a) 续）在正式窗口第 13 分钟 <b>P 端崩溃</b>：<code>gpu_model_runner._update_states</code> 中 '
      '<code>self.requests[req_id]</code> KeyError，与 e1 在未改动的 headrb1_leakfix 上的崩溃同签名（问题 1 范围）。g2 端到端数字作废，'
      '其慢退役追踪仍可用（第 3 节）。g3b 顶替 g2，见第 5 节。</div>')

    # ---------------- 2 ----------------
    a('<h2 id="s2">2. 本轮各项优化<small>每项一个 commit；W8 / W5 目前是开关，默认关</small></h2>')
    a(table(["commit", "项", "原理（一句话）", "开关", "实测"], [
        ["<code>778b11dc83</code>", "W3 惰性 residency 记录", "大批初始页按段记录，首次单页访问才物化；释放只查在途记录",
         "—", "T0 admit 1.78 → 0.19、free 0.50 → 0.27 ms/组"],
        ["<code>dd728426c3</code>", "W1a 分片 warm READ", "准入只同步 post 首片 1024 描述符，其余在 PP 等待前的空档里 post", "<code>UNIFIED_KV_WARM_READ_CHUNK</code>（1024）",
         "T2 worker 长步 0.22 → 0.01；g1 同步 warm 读长步消失"],
        ["<code>b2e3e2190c</code>", "W4 第 1 步 零远端快路径", "主机块表镜像证明 decode 行全驻留时，C4A 层走单遍 FlashMLA（共享每步 tile plan）",
         "<code>UNIFIED_KV_ZERO_REMOTE_FAST_PATH</code>（1）", "T1 −2.9 ms；graph 发射 31 → 16、ukv kernel → 0"],
        ["<code>b165557764</code>", "W8 块表提交与 PP 等待重叠", "PP 等待前在计算流记事件，提交在侧流上只排在该事件后，计算流再等侧流",
         "<code>UNIFIED_KV_ASYNC_TABLE_COMMIT=1</code>（D 侧经 <code>UKV_D_ENV</code>）", "T1 −1.7 ms；第 0 级计算流上块表 H2D 1.105 → 0.009 ms/步"],
        ["<code>0863f91230</code>", "W1a 修复", "未 post 完的请求也持续检查并释放已完成的分片 handle", "—", "修掉 CHUNK=16 压测的 UCX 段错误"],
        ["<code>d11a3917f2</code>", "W1(a) 续 每窗口多片", "每个 PP 等待空档在 10 ms 预算内连续 post（预测下一片能在预算内结束才继续）",
         "<code>UNIFIED_KV_WARM_SLACK_BUDGET_MS</code>（10）", "T2 piece-post 轮数 537 → 269（warm 读完成步数减半）"],
        ["<code>47159266a9</code>", "诊断：慢退役时间线", "先以阈值为超时做 native 等待，超时才轮询各 native 阶段并打印", "<code>UNIFIED_KV_RETIRE_TRACE_MS</code>（0）", "第 3 节"],
        ["<code>bc62568f31</code>", "每窗口至多 2 片", "限制突发的小 transfer 数（CHUNK=16 + 预算时约 100 个/窗口会在 ucp_worker_arm 段错误）",
         "<code>UNIFIED_KV_WARM_SLACK_MAX_PIECES</code>（2）", "CHUNK=16 压测通过；默认 chunk 下行为不变"],
        ["脚本", "W5 D 不走 MPS", "copy engine 本就在 P 侧派生的独立 MPS 子进程里；D 不导出 MPS 变量即可（MPS/非 MPS 间 CUDA IPC 自 Volta 起支持）",
         "<code>start_3m.sh</code> <code>UKV_D_NO_MPS=1</code>", "T1 −0.9、T2 −1.5 ms；未进 T3"],
    ], "wrap"))

    a(card("W8：块表 H2D 从关键路径挪到 PP 等待里（第 0 级）", "示意；T1 第 0 级每步上传 57 MB 块表（原生 10 MB），原来排在 sampled-token broadcast 之后",
           lanes([("优化前 计算流", [(0, 40, "step N 前向", "#4e79a7", ""), (40, 62, "Broadcast：等第 1 级", "#f28e2b", "hatch"),
                                     (62, 67, "H2D", "#e15759", ""), (67, 107, "step N+1 前向", "#4e79a7", "")]),
                  ("优化后 计算流", [(0, 40, "step N 前向", "#4e79a7", ""), (40, 62, "Broadcast：等第 1 级", "#f28e2b", "hatch"),
                                     (62, 102, "step N+1 前向", "#4e79a7", "")]),
                  ("优化后 侧流", [(41, 46, "H2D", "#e15759", "")])],
                 110, notes=["第 1 级的中间张量 irecv 本来就在独立 NCCL 流上，拷贝已在等待期间执行，所以收益只在第 0 级。",
                             "侧流等 \"本步最后一个读块表的 kernel\" 事件；计算流在提交后立刻等侧流，之后的 clamp / padding / 前向内 patch 仍排在拷贝之后。"],
                 arrows=[((1, 40), (2, 41), "事件"), ((2, 46), (1, 62), "等侧流")])))
    a(card("W1a / W1(a) 续：static warm READ 的提交方式", "示意；一个长请求约 22 片 × 1024 描述符，每片约 4.65 ms 主机时间",
           lanes([("e3/f1 同步", [(0, 95, "整批同步 post：95–400 ms，整批卡住", "#e15759", "")]),
                  ("W1a 每窗口 1 片", [(0, 5, "首片", "#4e79a7", "")] + [(5 + 4.5 * k, 7 + 4.5 * k, "", "#a0cbe8", "") for k in range(21)]),
                  ("W1(a) 续 每窗口 2 片", [(0, 5, "首片", "#4e79a7", "")] + [(5 + 4.5 * k, 8 + 4.5 * k, "", "#4e79a7", "") for k in range(11)])],
                 105, title_ticks=[(0, "准入"), (50, "≈11 步"), (100, "≈22 步")],
                 notes=["每个浅/深色小块是一个 PP 等待空档里的 post；请求要等所有片落地才报 KV 加载完成并开始 decode。",
                        "W1a 消除了整批长步但把单个请求的加载推迟约 1.2 s；W1(a) 续把它减半（T2 实测轮数 537 → 269）。"])))
    a(card("W4 第 1 步：零远端快路径", "每个 C4A 层每步的分支",
           flow({"in": (20, 85, 150, 50, ["C4A 层 decode", "（每层每步）"], "#eef4fb"),
                 "chk": (220, 75, 210, 70, ["主机块表镜像", "decode 行全部 ≥ 0？", "5–8 µs/层"], "#fff8e6"),
                 "fast": (500, 20, 320, 60, ["单遍 FlashMLA", "共享每步 tile plan，无 detect / fetch / admission"], "#eef8f0"),
                 "split": (500, 140, 320, 70, ["split 链", "detect → 发布 fetch → 局部 pass", "→ 远端 pass → LSE 合并 → admission"], "#fdf0ef")},
                [("in", "chk", ""), ("chk", "fast", "是"), ("chk", "split", "否")], h=230)))
    a('<div class="grid">')
    a(card("T2（churn，驻留 0.4）各树", "常驻请求 ITL 均值 / p99（ms）；括号为长步摊销 ms/步",
           grouped_bars(["leakfix", "q2opt", "q2opt2", "q4+W8", "q5", "q4+W8\n无MPS", "原生"],
                        [("ITL 均值", "#4e79a7", [42.91, 41.64, 41.81, 41.09, 41.32, 39.62, 35.38]),
                         ("ITL p99", "#e15759", [59.1, 57.6, 53.5, 51.9, 51.8, 49.9, 38.1])], 70, "ms",
                        note="长步：1.0 / 0.35 / 0.01 / 0.01 / 0.01 / 0.01 / 0")))
    a(card("T0 调度器簿记微基准", "每组准入 / 释放一个请求的耗时，ms/组（×30 组 ≈ 生产上单个请求）",
           grouped_bars(["leakfix", "q2opt（11-03）", "+W3（本轮）"],
                        [("admit", "#e15759", [5.43, 1.78, 0.19]), ("free", "#f28e2b", [7.21, 0.50, 0.27])], 8, "ms")))
    a(card("块表 H2D（第 0 级）", "每步落在计算流上的拷贝时间 ms；括号为每步字节数",
           hbars([("T1 模式 3 q2opt（57.5 MB）", 1.19, "#e15759"), ("T1 原生（10.3 MB）", 0.20, "#59a14f"),
                  ("T1 模式 3 + W8（57.5 MB，侧流）", 0.009, "#4e79a7"),
                  ("AgentX f1（35 MB，batch 15）", 0.79, "#e15759"), ("AgentX e2 原生（13 MB，batch 31）", 0.27, "#59a14f")],
                 1.3, " ms", fmt="{:.3g}")))
    a('</div>')
    a('<h3 class="sec">T1 第 0 级 trace 分解（q2opt / +W4+W8 / 原生，每步 ms）</h3>')
    a(table(["", "q2opt", "q2opt4 + W8", "原生"], [
        ["步周期", "42.74", "38.86", "37.45"],
        ["attention", "3.37（含 <code>get_mla_metadata</code> 33 次 0.59）", "2.69", "2.58"],
        ["ukv kernel", "0.70", "0", "0"],
        ["graph 发射 / 步", "31", "16", "16"],
        ["计算流上 H2D", "1.19", "0.009", "0.20"],
        ["<code>multimem_all_reduce</code>", "3.83", "—", "3.24"],
    ]))
    a('<div class="note">AgentX 下（部分驻留，快路径基本不触发）第 1 级每步的模式 3 额外 GPU 工作：ukv kernel 1.29、<code>get_mla_metadata</code> 0.57、'
      '块表 H2D 0.79（W8 只解决第 0 级）。按 MoE 折算到同 batch，D 侧静态开销约 2.5–3 ms/级（约 8%）。T1 的随机 token 只激活少量专家'
      '（batch 24 Marlin 7.8 ms，AgentX batch 15 为 13.1 ms），T1 低估 MoE，但不影响模式 3 / 原生的相对比较。</div>')

    # ---------------- 3 ----------------
    a('<h2 id="s3">3. W1(b) 根因分析：长步不是 staging 退役，而是请求结束时同步执行的 archive<small>g1 / g2 / T2 数据</small></h2>')
    a('<div class="note">原理：PP2 流水线里，一级主线程上的同步主机工作会让两级 GPU 都停下；另一级的主机随即在"下一个等 GPU 的地方"阻塞，'
      '那个位置会被误认成原因。g1 的 worker 类长步（1.83 ms/步）在栈上表现为第 0 级卡在 <code>retire_staging_partition → AdmissionWritebackTicket.retire</code>，'
      '本轮的诊断证明它只是症状。</div>')
    a(card("长步的传播（示意，T2 实测的一次：第 1 级 152 ms 的步）", "请求离开 D 的那一步，两级都在模型线程上做 archive",
           lanes([("第 1 级 主机", [(0, 18, "发射 step N", "#4e79a7", ""), (18, 108, "archive：prepare 44 ms + get_finished 8 ms …", "#e15759", ""),
                                   (108, 124, "发射 N+1", "#4e79a7", "")]),
                  ("第 1 级 GPU", [(0, 40, "step N 计算", "#4e79a7", ""), (40, 110, "空闲：等主机发射", "#c4c9d2", "hatch"),
                                  (110, 150, "step N+1", "#4e79a7", "")]),
                  ("第 0 级 GPU", [(10, 30, "N+1 前段", "#76b7b2", ""), (30, 128, "Broadcast：等第 1 级的 sampled token", "#f28e2b", "hatch"),
                                  (128, 150, "N+2", "#76b7b2", "")]),
                  ("第 0 级 主机", [(22, 30, "8 层", "#76b7b2", ""), (30, 130, "卡在首个 C4A 层的 retire（被记成\"等 staging 分区退役\"）", "#b07aa1", ""),
                                   (130, 140, "继续", "#76b7b2", "")])],
                 155, arrows=[((0, 108), (1, 110), ""), ((1, 150), (2, 128), "token"), ((2, 128), (3, 130), "")],
                 notes=["第 0 级主机每步开头约 3 ms 跑出 8 个 C4A 层，第 9 层复用第 1 层的 staging 分区，要等第 1 层的 admission plan——",
                        "而 plan 依赖 GPU 跑到第 1 层的 miss detect。GPU 此时还在 PP 等待里，于是主机的等待 ≈ 另一级被拖长的时间。"])))
    a('<div class="grid">')
    a(card("证据 1：慢退役（>50 ms）时作业处在哪个阶段", "g2 慢退役追踪 914 条（另有崩溃后 12 条 ≈30 s 挂起，已剔除）",
           hbars([("只有 armed（plan 未就绪：GPU 未到该层）", 904, "#b07aa1"), ("plan 就绪、executor 未开始", 3, "#f28e2b"),
                  ("executor 已开始、inputs 未退役", 5, "#4e79a7"), ("已退役", 2, "#59a14f")], 950, "", fmt="{:.0f}")))
    a(card("证据 2：慢退役落在哪一层", "每级第一个 C4A 层占 93%；arm 之后约 3.4 ms（p50）就被退役，parked=8",
           hbars([("第 0 级首个 C4A 层（group 1）", 650, "#4e79a7"), ("第 1 级首个 C4A 层（group 16）", 202, "#76b7b2"),
                  ("其他层", 62, "#bab0ac")], 700, "", fmt="{:.0f}")))
    a(card("证据 3：plan 一就绪，executor 立刻跟上", "inputs_retired − plan_ready（ms）",
           grouped_bars(["p50", "p90", "max"], [("滞后", "#59a14f", [0.6, 1.7, 1.8])], 2, "ms")))
    a(card("证据 4：T2 里 GPU 从不等 P 的 fetch", "in-graph peer-fetch 等待（<code>ukv_wait_completion_in_graph_kernel</code>）时长，8 个 rank 各约 30 万次",
           grouped_bars(["p50", "p99", "p99.9", "max"], [("A 机（第 0 级）", "#4e79a7", [0.001, 0.001, 0.015, 0.1]),
                                                        ("B 机（第 1 级）", "#76b7b2", [0.001, 0.001, 0.029, 1.4])], 1.5, "ms",
                        fmt="{:g}", note="AgentX 下是否也如此待 g3 确认")))
    a(card("证据 5：archive 在模型线程上的耗时（g1，30 分钟）", "每级 ≥20 ms 的调用合计秒数（成块阻塞整条流水线）",
           grouped_bars(["prepare_unified_kv_archives", "get_finished"],
                        [("第 0 级", "#4e79a7", [7.8, 9.6]), ("第 1 级", "#76b7b2", [9.2, 8.3])], 12, "s")))
    a(card("证据 6：单次耗时", "<code>prepare_unified_kv_archives</code> 每个结束请求一次（361 次）；<code>get_finished</code> 每步一次，≥20 ms 的约 220 次",
           grouped_bars(["prepare p50", "prepare p99", "prepare max", "get_finished max"],
                        [("第 0 级", "#4e79a7", [19.7, 140, 538, 530]), ("第 1 级", "#76b7b2", [19.5, 136, 557, 164])], 600, "ms")))
    a('</div>')
    a('<div class="grid">')
    a(card("热点：prepare_unified_kv_archives（g1 第 1 级，≥20 ms 调用的采样栈）", "占采样比例",
           hbars([("_plan_unified_kv_restore 逐页建 ArchivePage", 49.5, "#e15759"), ("ArchivePlan.validate 逐页校验", 23.9, "#f28e2b"),
                  ("torch.cuda.Event 新建 / record", 11.6, "#9c755f"), ("其他", 15.0, "#bab0ac")], 60, "%", fmt="{:.1f}")))
    a(card("热点：get_finished（g1 第 1 级，≥20 ms 调用的采样栈）", "占采样比例",
           hbars([("archive_worker._write：同步 post NIXL WRITE", 53.5, "#e15759"), ("_write：构建 restore 描述符", 11.0, "#f28e2b"),
                  ("offer：to_wire 序列化", 11.5, "#9c755f"), ("offer：validate", 6.5, "#edc948"),
                  ("offer：_send_pending / poll", 8.5, "#76b7b2"), ("其他", 9.0, "#bab0ac")], 60, "%", fmt="{:.1f}")))
    a('</div>')
    a('<div class="note">T2 的 8 次长调用全部落在请求离开 D 的那一步（run 15→14、14→13），两级同一步里 prepare 10–52 ms + get_finished 8–38 ms，第 1 级该步 130–152 ms。'
      'g1 跨级对照：第 0 级 107 次长退役期间第 1 级全部也在长调用（55 次在等第 0 级输出、46 次在自己的退役）。g1 约 386 个长步，与 428 个结束请求同量级。'
      '早先"executor 积压 / P 侧 fetch 慢 / 多分区占满"三个假设都被排除：V4 路径每个事件只占 1 个 staging 分区，T2 的 fetch 等待几乎为 0，plan 就绪后 executor ≤ 1.8 ms 跟上。</div>')
    a('<div class="note red"><b>待决策</b>：archive 是 D 把请求的 KV 交还 P（restore / export）供下一轮前缀复用的协议，属于问题 1 链路。D 侧可以在不改协议语义的前提下降开销：'
      '<ol><li>archive WRITE 分片在 PP 等待空档 post（与 W1(a) 同模式），通知 <code>notif_msg</code> 只挂在最后一片，且最后一片在前面各片完成之后才 post，保证 P 收到通知时数据已全部落地；</li>'
      '<li><code>_plan_unified_kv_restore</code> / <code>ArchivePlan.validate</code> 批量化（numpy 数组代替逐页对象与逐页校验），CUDA event 复用；或把 plan 构建挪到后台线程（只读冻结时的 CPU 快照，event record 留在模型线程）。</li></ol>'
      '上一个 session 结束时用户尚未选择，选项：两者都做 / 只做 WRITE 分片 / archive 不动由用户处理 / 先看 g3。</div>')

    # ---------------- 4 ----------------
    a('<h2 id="s4">4. 正确性与已知问题</h2>')
    a(table(["项", "状态", "说明"], [
        ["单测", "通过", "T0 套件 8 个已知失败、无新增；<code>test_nixl_unified_kv_batching.py</code> 33 通过、remote guard 11 通过（需 <code>UNIFIED_KV_CONSERVE_POOL=0</code>，与计划 T0 命令一致）"],
        ["logprob 贪心", "噪声同量级", "q_det_1103 证明同 flag 两次输出几十字符内即分叉，逐字比对无效。改用 <code>diag_dprof/greedy_logprob_hook.py</code>：logprob 为 bf16 粒度（0.125 步长），同 flag 噪声 worst 0.36；"
         "fast、W8（全驻留 / 驻留 0.4）各对 0.35–0.44，无超出噪声的高置信分叉。只能排除大错"],
        ["CHUNK=16 压测", "已修", "q2opt2 段错误（handle 积压）→ <code>0863f91230</code>；q2opt5 再次段错误（每窗口约 100 个小 transfer 突发）→ <code>bc62568f31</code> 限 2 片，q2opt6 通过"],
        ["P 端 KeyError 崩溃", "<span class=\"warn\">未修（问题 1）</span>", "e1（headrb1_leakfix）与 g2 同签名：<code>_update_states</code> 中 <code>self.requests[req_id]</code>；出现时 D 侧只取崩溃前数据"],
        ["T1 q2opt2 +1 ms", "未定位", "42.86 → 43.84；T1 稳态无准入，W1a 的 slack 钩子无任务时立即返回，疑为运行间波动"],
        ["T1 低估 MoE", "已知", "随机 token 只激活少量专家；比较模式 3 / 原生的相对差不受影响"],
        ["W8 / W5 默认", "<span class=\"warn\">未默认</span>", "W8 已进 g1 并通过 logprob 与 T2；W5 只测了 T1 / T2"],
    ], "wrap"))

    # ---------------- 5 ----------------
    a('<h2 id="s5">5. 下一个 session 的执行清单</h2>')
    a(card("路线", "从上到下依次执行；红框需要用户决定",
           flow({"g3": (20, 20, 250, 64, ["① 分析 g3b", "AgentX 里程碑 + fetch 等待计时"], "#eef4fb"),
                 "dec": (320, 20, 250, 64, ["② W1(b) archive 方案", "需用户拍板"], "#fdf0ef"),
                 "fix": (620, 20, 220, 64, ["③ 实现 + T2 / 压测", "进 q2opt7"], "#fff8e6"),
                 "def": (20, 130, 250, 64, ["④ W8 与 D 不走 MPS 设默认", "start_3m.sh / 代码默认"], "#eef8f0"),
                 "t3": (320, 130, 250, 64, ["⑤ T3：q2opt7 + W8 + 无 MPS", "与 g1 / g3 比较"], "#eef8f0"),
                 "rest": (620, 130, 220, 64, ["⑥ W2 / T2 静态差", "部分驻留下 4.2 ms"], "#f3f4f7")},
                [("g3", "dec", ""), ("dec", "fix", ""), ("fix", "t3", ""), ("def", "t3", ""), ("t3", "rest", "")], h=220)))
    a('<h3 class="sec">① 分析 g3b（<code>runs3m/m3opt_q2opt6_1104/g3b_m3_p64_q2opt6</code>，12:06 开始，约 13:40 结束；g3 在 store 启动阶段失败）</h3>')
    a('<p>配置与 g1 相同（W8 开、D 仍走 MPS），树 headrb1_q2opt6（含 W1(a) 续与每窗口至多 2 片），另开 <code>UKV_WAIT_KERNEL_TIMING=1</code> 与 '
      '<code>UNIFIED_KV_RETIRE_TRACE_MS=50</code>。要回答：(a) W1(a) 续对 TTFT / 长步的端到端效果（与 g1 比）；(b) AgentX 下 GPU 是否等 P 的 fetch（若长步时有大段 fetch 等待，'
      '说明 P copy engine 也是长步来源之一）；(c) 慢退役是否仍是"只有 armed + 首层"模式。若 P 又崩溃（KeyError），D 侧只取崩溃前。</p>')
    a('<pre>' + E("""# 在 B 机（28.12.128.166）
ssh 28.12.25.181 'cat /dockerdata/agentx_repro/runs3m/m3opt_q2opt6_1104/queue3.log'
cd /dockerdata/agentx_repro/diag_dstep
bash t3_report.sh /tmp/t3rep g3=m3opt_q2opt6_1104/g3b_m3_p64_q2opt6 g1=m3opt_t3_1104/g1_m3_p64_q2opt4 \\
     f1=q2c_opt_1103/f1_m3_p64_q2opt e2=q2b_dstep_1102/e2_m2_p64     # -> /tmp/t3rep/report.json
PY=/dockerdata/vllm-unified-memory-pool/.venv/bin/python
$PY archive_stacks.py /tmp/t3rep/g3                                  # archive / get_finished 分布与热点
read T0 T1 X0 X1 < /tmp/t3rep/g3/window
$PY wait_ring.py /tmp/t3rep/g3/a $T0 $T1                              # 第 0 级 fetch 等待（A 机 dstep 已拷到 a/）
$PY wait_ring.py /dockerdata/agentx_repro/runs3m/m3opt_q2opt6_1104/g3b_m3_p64_q2opt6/dstep $T0 $T1   # 第 1 级
ssh 28.12.25.181 'cd /dockerdata/agentx_repro/runs3m/m3opt_q2opt6_1104/g3b_m3_p64_q2opt6/p64/ukv_store_p64 && \\
  /dockerdata/vllm-unified-memory-pool/.venv/bin/python /dockerdata/agentx_repro/diag_dstep/retire_trace_summary.py decode.log decode_b.log'
$PY cross_stage.py /tmp/t3rep/g3 $T0 $T1 $X0 $X1                      # 第 0 级长退役时第 1 级在做什么""") + '</pre>')
    a('<h3 class="sec">② ③ W1(b)：archive 降开销（待用户决定）</h3>')
    a('<ul class="notes">'
      '<li>代码位置：<code>vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py</code> 的 <code>prepare_unified_kv_archives</code>（在 <code>_update_states</code> 里同步调用）、'
      '<code>_plan_unified_kv_restore</code>、<code>_export_offer</code>；<code>archive_worker.py</code> 的 <code>_write</code>（第 842 行构建描述符、第 892 行 <code>nixl_wrapper.transfer</code>）、'
      '<code>offer</code> / <code>_send_pending</code> / <code>poll</code>；<code>vllm/v1/unified_kv/archive.py</code> 的 <code>ArchivePlan.validate</code> / <code>to_wire</code>。</li>'
      '<li>WRITE 分片：把 <code>local_ids</code> / <code>remote_ids</code> 切片，首片立刻 post（不带通知），其余挂到 <code>host_slack</code>（同 W1(a) 的预算与片数上限）；'
      '最后一片带 <code>notif_msg</code>，只在前面各片 <code>check_xfer_state == DONE</code> 后才 post；<code>txn.handle</code> 改为 handle 列表，poll 时全部 DONE 才算完成；失败时丢弃未 post 的片并按现有路径标记失败。</li>'
      '<li>plan 构建：页以 numpy 数组（layer 索引、logical page、block）表示，<code>validate</code> 改为向量化检查；CUDA event 用池复用。或整体挪后台线程。</li>'
      '<li>验收：T2 中"请求离开 D 的步"不再变长（<code>t2_long_ctx.py</code>）；AgentX worker 类长步摊销从 1.8 降到 0.5 以下；P 侧前缀命中 / TTFT 不变差（问题 1 的指标由用户判断）。</li></ul>')
    a('<h3 class="sec">④ ⑤ 默认值与下一轮 T3</h3>')
    a('<ul class="notes"><li>W8：D（consumer）默认开，或在 <code>start_3m.sh</code> 的 D 分支默认 <code>UKV_D_ENV=UNIFIED_KV_ASYNC_TABLE_COMMIT=1</code>；W8 只在 PP>1 且事件已 arm 时生效。</li>'
      '<li>W5：把 <code>UKV_D_NO_MPS=1</code> 放进下一轮 T3（T1 −0.9、T2 −1.5 ms），确认 AgentX 下 peer fetch 正常、无新故障后再设为默认。</li>'
      '<li>T3 队列模板：<code>runs3m/m3opt_q2opt6_1104/queue3.sh</code>（含 freeze_watch / dprof_watch、计数器与追踪开关）。</li></ul>')
    a('<h3 class="sec">⑥ 其余</h3>')
    a('<ul class="notes"><li>W2：部分驻留下每级约 0.57 ms 的 <code>get_mla_metadata</code>（split 的局部 / 远端 pass 每层各规划一次）。上一 session 结论：需"层间不变长度 + 跨 segment graph 的持久 plan"，'
      '一个可行方向是局部 pass 用不压缩、远端位置置 −1 的索引与层间不变的 <code>topk_lens</code>，从而与快路径共享每步 plan。</li>'
      '<li>T2 静态差：部分驻留下模式 3 仍比原生慢约 4.2 ms（39.62 vs 35.38）；需 T2 期间采 D profile 分解 ukv kernel、规划、H2D（第 1 级）与 split 链主机开销。</li>'
      '<li>W6（剩余差距定位）在 T1 已基本收敛（0.26 ms），可降级。</li><li>吞吐 / TTFT 受 P 端限制，属问题 1。</li></ul>')

    # ---------------- 6 ----------------
    a('<h2 id="s6">6. 参考</h2>')
    a('<h3 class="sec">实验树（<code>/dockerdata/agentx_repro/trees</code>，A / B 两台哈希一致；<code>_ext</code> 均软链 headrb1_fix_ext）</h3>')
    a(table(["树", "commit", ".py 汇总哈希", "内容"], [
        ["headrb1_leakfix", "ba12e7a79b", "—", "基线（e3）"],
        ["headrb1_q2opt", "6852771c12", "2f7243da…", "+ 按请求的调度器簿记（f1）"],
        ["headrb1_q2opt2", "dd728426c3", "b93e272b…", "+ W3 + W1a"],
        ["headrb1_q2opt3", "b2e3e2190c", "ca251186…", "+ W4 第 1 步"],
        ["headrb1_q2opt4", "0863f91230", "a665b70c…", "+ W8 + W1a 修复（g1）"],
        ["headrb1_q2opt5", "47159266a9", "3410d6f8…", "+ W1(a) 续 + 慢退役追踪（g2，P 崩溃）"],
        ["headrb1_q2opt6", "bc62568f31", "1ae20829…", "+ 每窗口至多 2 片（g3）"],
    ], "wrap"))
    a('<h3 class="sec">运行目录（<code>/dockerdata/agentx_repro/runs3m</code>，A 机；B 机同路径有第 1 级 dstep / dtrace）</h3>')
    a(table(["目录", "内容"], [
        ["m3opt_base_1104", "T1 leakfix / q2opt / 原生；T2 leakfix / q2opt / 原生"],
        ["m3opt_q2opt2_1104", "g_q2opt2_chunk16（失败：段错误）、t2_q2opt2、t1_q2opt2"],
        ["m3opt_q2opt4_1104", "g_chunk16、logprob 贪心 6 轮（lp_*）、t1_q2opt4_fast / _async、t2_q2opt4_async、DECISION"],
        ["m3opt_t3_1104", "g1_m3_p64_q2opt4（本轮 T3 里程碑）"],
        ["m3opt_w5_1104", "t1 / t2_q2opt4_dnomps（D 不走 MPS）"],
        ["m3opt_q2opt5_1104", "g_chunk16_q5（失败：突发段错误）、t2_q2opt5、g2_m3_p64_q2opt5（P 崩溃）"],
        ["m3opt_q2opt6_1104", "g_chunk16_q6（通过）、t2_wait_q6（fetch 等待计时）、g3_m3_p64_q2opt6（store 启动失败）、g3b_m3_p64_q2opt6（12:06 起，queue3.sh）"],
    ], "wrap"))
    a('<h3 class="sec">开关</h3>')
    a(table(["变量", "默认", "作用"], [
        ["<code>UNIFIED_KV_ZERO_REMOTE_FAST_PATH</code>", "1", "W4 第 1 步快路径"],
        ["<code>UNIFIED_KV_ASYNC_TABLE_COMMIT</code>", "0", "W8；只在 PP>1 时生效，实验中经 <code>UKV_D_ENV</code> 只给 D"],
        ["<code>UNIFIED_KV_WARM_READ_CHUNK</code>", "1024", "static warm READ 每片描述符数"],
        ["<code>UNIFIED_KV_WARM_SLACK_BUDGET_MS</code>", "10", "每个 PP 等待空档 post 的时间预算"],
        ["<code>UNIFIED_KV_WARM_SLACK_MAX_PIECES</code>", "2", "每个空档最多 post 的片数"],
        ["<code>UNIFIED_KV_RETIRE_TRACE_MS</code>", "0", "诊断：慢退役阶段时间线（打印 <code>ukv-retire slow:</code>）"],
        ["<code>UKV_WAIT_KERNEL_TIMING</code>", "0", "诊断：fetch 等待 kernel 计时环；配合 diag_dstep 落盘到 <code>dstep/wait_*.bin</code>"],
        ["<code>UKV_D_NO_MPS</code>（start_3m.sh）", "0", "W5：D 不走 MPS"],
        ["<code>UKV_D_ENV</code>（start_3m.sh）", "空", "只给 D 的 VAR=VAL"],
    ], "wrap"))
    a('<h3 class="sec">诊断工具（<code>/dockerdata/agentx_repro</code>，A / B 同步）</h3>')
    a(table(["脚本", "用途"], [
        ["diag_dstep/t3_report.sh", "拼 AgentX 运行目录并按正式窗口出长步报告（report_data_q2.py）"],
        ["diag_dstep/t2_collect.sh", "T2 一键汇总（常驻 ITL、长步分类、worker 段）"],
        ["diag_dstep/archive_stacks.py", "模型线程段（archive / get_finished / warm post）的分布与采样栈热点"],
        ["diag_dstep/retire_long.py · retire_corr.py · cross_stage.py · t2_long_ctx.py", "长调用的段与栈；长退役与准入相关性；跨级对照；T2 长调用上下文"],
        ["diag_dstep/retire_trace_summary.py", "汇总 <code>ukv-retire slow:</code> 行"],
        ["diag_dstep/wait_ring.py", "fetch 等待计时环：分位数、≥20/50/100 ms 次数、按时间成簇"],
        ["diag_dstep/sitecustomize.py", "dstep 钩子；新增 fetch 等待环落盘（备份 <code>.pre_waitring</code>）"],
        ["diag_dprof/greedy_logprob_hook.py", "logprob 贪心与 <code>--compare</code>"],
        ["diag_dprof/h2d_per_step.py · trace_interstep.py", "每步 H2D 字节 / 流 / 时长；步间主机窗口"],
        ["runs3m/m3opt_q2opt4_1104/decide.py", "按 logprob 噪声与 T1/T2 结果自动决定 T3 配置的样例"],
        ["diag_dstep/make_report_m3opt_1104.py", "生成本页"],
    ], "wrap"))
    a('<footer>生成：diag_dstep/make_report_m3opt_1104.py · 数字来源：PLAN_m3_decode_opt_20261104.md 进展记录 · 上一份报告：REPORT_m3_decode_q2q3_20261103.html</footer>')
    a('</main></body></html>')
    return "".join(parts)


CSS = """
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", system-ui, sans-serif;
         background: #f6f7f9; color: #22262e; line-height: 1.6; }
  header { background: #1f2532; color: #eef1f6; padding: 28px 32px 20px; }
  header h1 { margin: 0 0 6px; font-size: 21px; font-weight: 650; }
  header .sub { color: #aab4c5; font-size: 13px; }
  header code { background: #2c3446; color: #d8deea; }
  main { max-width: 1280px; margin: 0 auto; padding: 24px 28px 48px; }
  .callout { background: #fff8e6; border: 1px solid #eadfae; border-radius: 10px; padding: 12px 16px;
             font-size: 13.5px; margin: 0 0 18px; }
  .callout b { color: #8a6d1a; }
  .callout .pill { display: inline-block; background: #f3e8bd; border-radius: 999px; padding: 0 10px; margin-right: 8px; font-weight: 600; }
  .note { background: #eef4fb; border-left: 4px solid #1f77b4; padding: 10px 14px; font-size: 13px; border-radius: 0 8px 8px 0; margin: 10px 0 14px; }
  .note.red { background: #fdf0ef; border-left-color: #d62728; }
  .note ol { margin: 6px 0 2px 18px; padding: 0; }
  h2 { font-size: 18px; margin: 34px 0 6px; padding-top: 6px; border-top: 2px solid #e4e7ec; }
  h2 small { color: #7a828e; font-weight: 400; font-size: 12.5px; margin-left: 10px; }
  h3.sec { font-size: 15px; margin: 22px 0 6px; }
  p, li { font-size: 13.5px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 18px; margin: 10px 0; }
  .card { background: #fff; border: 1px solid #e4e7ec; border-radius: 12px; padding: 14px 16px 10px;
          box-shadow: 0 1px 2px rgba(16,24,40,.04); margin: 10px 0; }
  .card h3 { margin: 0 0 2px; font-size: 14.5px; }
  .card .unit { color: #7a828e; font-size: 12px; margin-bottom: 8px; }
  .card svg { width: 100%; max-width: 900px; height: auto; display: block; margin: 0 auto; }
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
  code { background: #f0f2f6; border-radius: 4px; padding: 0 4px; font-size: 12.3px; }
  pre { background: #1f2532; color: #e6e9ef; border-radius: 10px; padding: 12px 14px; font-size: 12px; overflow-x: auto; line-height: 1.5; }
  footer { color: #8a919d; font-size: 12px; padding: 18px 0 24px; }
  .notes li { margin: 5px 0; }
  .toc { background: #fff; border: 1px solid #e4e7ec; border-radius: 10px; padding: 10px 18px; font-size: 13px; margin-bottom: 8px; }
  .toc a { color: #2f5d8a; text-decoration: none; }
  .kpi { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 0 0 16px; }
  .kpi .k { background: #fff; border: 1px solid #e4e7ec; border-radius: 12px; padding: 12px 16px; }
  .kpi .k b { display: block; font-size: 20px; color: #1f2532; }
  .kpi .k span { color: #7a828e; font-size: 12.5px; }
"""


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as sink:
        sink.write(build())
    print("wrote", sys.argv[1])
