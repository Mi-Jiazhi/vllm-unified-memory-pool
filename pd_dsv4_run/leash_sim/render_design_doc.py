#!/usr/bin/env python3
"""Render DESIGN_LEASH.html (design rationale, mechanism, expected and simulated
gains) from results/ (standard library only)."""

import glob
import html
import json
from pathlib import Path

from analyze import read_rows

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
ORANGE, BLUE, LBLUE, PURPLE, GRAY = '#e8710a', '#1a73e8', '#8ab4f8', '#9334e6', '#8c959f'


def load(name):
    return json.load(open(RES / name))


def text(name):
    return html.escape((RES / name).read_text())


def leash_key(b):
    return f'ftg(theta={b["global_theta"]:g})'


def pct(v, digits=1):
    return f'{100 * v:.{digits}f}%'


def svg_lines(lends, series, title, ylabel, w=760, h=320):
    pad_l, pad_r, pad_t, pad_b = 64, 16, 34, 46
    vals = [v for s in series.values() for v in s['y']]
    vals += [c for s in series.values() for lo_hi in s.get('ci', []) for c in lo_hi]
    lo, hi = min(vals) * 0.95, max(vals) * 1.04
    X = lambda x: pad_l + (x - lends[0]) / (lends[-1] - lends[0]) * (w - pad_l - pad_r)
    Y = lambda y: h - pad_b - (y - lo) / (hi - lo) * (h - pad_t - pad_b)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{html.escape(title)}">',
           f'<text x="{pad_l}" y="16" font-size="13" font-weight="600">{html.escape(title)}</text>']
    for i in range(6):
        v = lo + (hi - lo) * i / 5
        out.append(f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#eaeef2"/>'
                   f'<text x="{pad_l - 6}" y="{Y(v) + 4:.1f}" font-size="11" text-anchor="end" fill="#57606a">{v:.2f}</text>')
    for x in lends:
        out.append(f'<text x="{X(x):.1f}" y="{h - pad_b + 16}" font-size="11" text-anchor="middle" fill="#57606a">{x:.0%}</text>')
    out.append(f'<text x="{(pad_l + w - pad_r) / 2}" y="{h - 8}" font-size="11.5" text-anchor="middle" fill="#57606a">'
               '保证借给 D 的比例（借出方池子）</text>')
    out.append(f'<text x="14" y="{(pad_t + h - pad_b) / 2}" font-size="11.5" fill="#57606a" text-anchor="middle" '
               f'transform="rotate(-90 14 {(pad_t + h - pad_b) / 2})">{html.escape(ylabel)}</text>')
    for name, s in series.items():
        if s.get('ci'):
            pts = [f'{X(x):.1f},{Y(c[1]):.1f}' for x, c in zip(lends, s['ci'])]
            pts += [f'{X(x):.1f},{Y(c[0]):.1f}' for x, c in reversed(list(zip(lends, s['ci'])))]
            out.append(f'<polygon points="{" ".join(pts)}" fill="{s["color"]}" opacity="0.15"/>')
        dash = ' stroke-dasharray="5 4"' if s.get('dash') else ''
        out.append(f'<polyline points="{" ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(lends, s["y"]))}" '
                   f'fill="none" stroke="{s["color"]}" stroke-width="2.2"{dash}/>')
        for x, y in zip(lends, s['y']):
            out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3" fill="{s["color"]}"/>')
    lx = pad_l + 6
    for name, s in series.items():
        out.append(f'<rect x="{lx}" y="{pad_t - 8}" width="10" height="10" fill="{s["color"]}"/>'
                   f'<text x="{lx + 14}" y="{pad_t + 1}" font-size="11.5">{html.escape(name)}</text>')
        lx += 14 + 12.5 * len(name) + 16
    out.append('</svg>')
    return '\n'.join(out)


def svg_architecture():
    return '''<svg viewBox="0 0 900 330" width="100%" role="img" aria-label="LEASH 部署与数据流">
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#57606a"/></marker></defs>
<rect x="330" y="10" width="240" height="56" rx="8" fill="#fff8e6" stroke="#bf8700" stroke-width="1.5"/>
<text x="450" y="32" font-size="13" font-weight="600" text-anchor="middle">代理（路由器）</text>
<text x="450" y="52" font-size="11.5" text-anchor="middle">ρ = 前缀 ÷ 尾部；ρ ≤ θ 且查账通过 → 借出方</text>
<rect x="20" y="110" width="520" height="200" rx="10" fill="#f6f8fa" stroke="#8c959f" stroke-dasharray="5 4"/>
<text x="34" y="130" font-size="12.5" font-weight="600">unified 节点（两台机器，PP2×TP4）</text>
<rect x="40" y="145" width="220" height="150" rx="8" fill="#ddf4ff" stroke="#0969da" stroke-width="1.5"/>
<text x="150" y="166" font-size="13" font-weight="600" text-anchor="middle">P1：借出方</text>
<rect x="56" y="178" width="188" height="20" fill="#8250df" opacity="0.8"/><text x="150" y="192" font-size="11" fill="#fff" text-anchor="middle">借出预算 x·C（D1 的冷页）</text>
<rect x="56" y="200" width="188" height="20" fill="#4e79a7" opacity="0.8"/><text x="150" y="214" font-size="11" fill="#fff" text-anchor="middle">本地预留（整段长程块）</text>
<rect x="56" y="222" width="188" height="20" fill="#f28e2b" opacity="0.85"/><text x="150" y="236" font-size="11" fill="#fff" text-anchor="middle">工作区切片（每步预算封顶）</text>
<rect x="56" y="244" width="188" height="14" fill="#d0d7de"/><text x="150" y="255" font-size="10.5" text-anchor="middle">余量</text>
<text x="150" y="281" font-size="11.5" text-anchor="middle">准入守卫：三者之和 ≤ C</text>
<rect x="300" y="145" width="220" height="150" rx="8" fill="#fbefff" stroke="#8250df" stroke-width="1.5"/>
<text x="410" y="166" font-size="13" font-weight="600" text-anchor="middle">D1：解码</text>
<text x="410" y="190" font-size="11.5" text-anchor="middle">常驻约 40% 的 C4A 页</text>
<text x="410" y="210" font-size="11.5" text-anchor="middle">其余冷页按需从 P1 读</text>
<text x="410" y="230" font-size="11.5" text-anchor="middle">接纳前检查 P1 借出预算</text>
<line x1="300" y1="250" x2="262" y2="250" stroke="#8250df" stroke-width="1.6" marker-end="url(#ar)"/>
<text x="281" y="268" font-size="10.5" text-anchor="middle" fill="#8250df">同节点对等访问</text>
<rect x="640" y="145" width="240" height="150" rx="8" fill="#effaf1" stroke="#1a7f37" stroke-width="1.5"/>
<text x="760" y="166" font-size="13" font-weight="600" text-anchor="middle">P2：独立 P（TP8）</text>
<text x="760" y="190" font-size="11.5" text-anchor="middle">不外借，显存留给前缀缓存</text>
<text x="760" y="210" font-size="11.5" text-anchor="middle">接高强度请求（会话后续轮次）</text>
<text x="760" y="230" font-size="11.5" text-anchor="middle">算完把冷页寄存到 P1、</text>
<text x="760" y="248" font-size="11.5" text-anchor="middle">warm 页交给 D1</text>
<line x1="400" y1="66" x2="160" y2="143" stroke="#57606a" stroke-width="1.5" marker-end="url(#ar)"/>
<text x="235" y="96" font-size="11.5" fill="#57606a">低强度：冷启动、长尾部</text>
<line x1="500" y1="66" x2="740" y2="143" stroke="#57606a" stroke-width="1.5" marker-end="url(#ar)"/>
<text x="640" y="96" font-size="11.5" fill="#57606a">高强度：长前缀、短尾部</text>
<path d="M640,270 C600,320 300,325 250,262" fill="none" stroke="#1a7f37" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#ar)"/>
<text x="470" y="318" font-size="11" fill="#1a7f37" text-anchor="middle">冷页寄存（计入 P1 借出预算）</text>
</svg>'''


def diff_cells(b, key, base, lends):
    by = dict(zip(b['lends'], b['diffs'][f'{key} vs {base}']))
    out = []
    for x in lends:
        if x not in by:
            out.append('<td>—</td>')
            continue
        rel, lo, hi = by[x]
        sig = lo > 0 or hi < 0
        out.append(f'<td{" class=sig" if sig else ""}>{rel:+.1%}<br><small>[{lo:+.3f}, {hi:+.3f}]</small></td>')
    return ''.join(out)


def iso(b, frac, key):
    est, (lo, hi) = b['iso'][str(frac)][key]
    if est is None or lo is None:
        return '—'
    return f'{est:.1%} <small>[{lo:.1%}, {hi:.1%}]</small>'


def rate_cells(b, key, lends):
    by = dict(zip(b['lends'], b['point'][key]))
    return ''.join(f'<td>{by[x]:.3f}</td>' if x in by else '<td>—</td>' for x in lends)


def constraint_rows(rows, base, leash):
    out = []
    by = {(r['lend'], r['policy']): r for r in rows}
    for x in sorted({r['lend'] for r in rows}):
        a, b = by.get((x, base)), by.get((x, leash))
        if not a or not b:
            continue
        out.append(f'<tr><td>{x:.0%}</td><td>{a["lent_mean"]:.1f} / <b>{a["lent_max"]:.1f}</b>（{100 * x:.0f}）</td>'
                   f'<td>{a["local"]:.0f}%</td><td>{a["own_p99"]:.1f} / {b["own_p99"]:.1f}</td>'
                   f'<td>{a["l_busy"]:.2f} / {b["l_busy"]:.2f}</td><td>{a["f_busy"]:.2f} / {b["f_busy"]:.2f}</td>'
                   f'<td>{a["d_active"]:.1f} / {b["d_active"]:.1f}</td><td>{a["req_s"]:.3f} / {b["req_s"]:.3f}</td>'
                   f'<td>{a["redirects"]:.0f} / {b["redirects"]:.0f}</td></tr>')
    return ''.join(out)


def run_count():
    total = 0
    viol = 0
    for f in glob.glob(str(RES / 'sweep_*.jsonl.gz')):
        for r in read_rows([f]):
            total += 1
            viol += sum(r['violations'].values())
    return total, viol


def render():
    main = load('boot_5p3d_smcut_v2_dv2.json')
    four = load('boot_4p3d_smcut_v2_dv2.json')
    dbound = load('boot_5p3d_smcut_v2.json')
    v1 = load('boot_5p3d_smcut_v1.json')
    pbound = load('boot_5p3d.json')
    sens = {t: load(f'boot_5p3d_sens_{t}.json') for t in ('noise', 'permute', 'fast')}
    slo = {s: load(f'boot_5p3d_ttft{s}.json') for s in (60, 150)}
    cons_main = load('constraints_5p3d_smcut_v2_dv2.json')
    cons_four = load('constraints_4p3d_smcut_v2_dv2.json')
    km, k4, kd, kv, kp = (leash_key(b) for b in (main, four, dbound, v1, pbound))
    total, viol = run_count()
    L = main['lends']
    head = ''.join(f'<th>{x:.0%}</th>' for x in L)
    Lp = pbound['lends']
    headp = ''.join(f'<th>{x:.0%}</th>' for x in Lp)

    by_main = dict(zip(main['lends'], main['diffs'][f'{km} vs lwg']))
    by_four = dict(zip(four['lends'], four['diffs'][f'{k4} vs lwg']))
    def gains(by, xs):
        return (f'借出 {"、".join(f"{x:.0%}" for x in xs)} 时，持续吞吐分别高 '
                f'{"、".join(f"{by[x][0]:.1%}" for x in xs)}')

    gain_main = gains(by_main, (0.75, 0.8, 0.85, 0.9))
    gain_four = gains(by_four, (0.7, 0.75, 0.8, 0.85, 0.9))
    iso_main = (main['iso']['0.95']['lwg'][0], main['iso']['0.95'][km][0])
    iso_four = (four['iso']['0.95']['lwg'][0], four['iso']['0.95'][k4][0])
    iso_pb = (pbound['iso']['0.95']['lwg'][0], pbound['iso']['0.95'][kp][0])

    fig_main = svg_lines(L, {
        f'LEASH（θ={main["global_theta"]:g}）': {'y': main['point'][km], 'ci': main['ci'][km], 'color': ORANGE},
        '按排队时间路由（查账）': {'y': main['point']['lwg'], 'ci': main['ci']['lwg'], 'color': BLUE},
    }, '图 3 · 主场景 5P3D：保证借出比例 vs 满足 SLO 的最大持续吞吐', '最大持续吞吐（请求/秒）')
    fig_four = svg_lines(four['lends'], {
        f'LEASH（θ={four["global_theta"]:g}）': {'y': four['point'][k4], 'color': ORANGE},
        'LEASH（θ=20）': {'y': four['point']['ftg(theta=20)'], 'color': GRAY, 'dash': True},
        'LEASH（θ=5）': {'y': four['point']['ftg(theta=5)'], 'color': PURPLE, 'dash': True},
        '按排队时间路由（查账）': {'y': four['point']['lwg'], 'color': BLUE},
    }, '图 4 · 4P3D（3 个 unified 节点 + 1 个独立 P）与阈值敏感性', '最大持续吞吐（请求/秒）')
    fig_pb = svg_lines(Lp, {
        f'LEASH（θ={pbound["global_theta"]:g}）': {'y': pbound['point'][kp], 'ci': pbound['ci'][kp], 'color': ORANGE},
        '按排队时间路由（查账）': {'y': pbound['point']['lwg'], 'ci': pbound['ci']['lwg'], 'color': BLUE},
        '按排队时间路由（不查账）': {'y': pbound['point']['lw'], 'color': LBLUE},
        '轮询': {'y': pbound['point']['rr'], 'color': PURPLE},
    }, '图 5 · P 受限场景（两类 P 均按当前有空泡、未扣 SM 的速度）', '最大持续吞吐（请求/秒）')

    def sens_row(name, b):
        key = leash_key(b)
        by = dict(zip(b['lends'], b['diffs'][f'{key} vs lwg']))
        cells = []
        for x in Lp:
            if x not in by:
                cells.append('<td>—</td>')
                continue
            rel, lo, hi = by[x]
            cells.append(f'<td{" class=sig" if lo > 0 or hi < 0 else ""}>{rel:+.1%}</td>')
        a, l = b['iso']['0.95'].get('lwg', (None, None)), b['iso']['0.95'].get(key, (None, None))
        isotxt = f'{a[0]:.1%} → {l[0]:.1%}' if a[0] and l[0] else '—'
        return f'<tr><td class=l>{name}（θ={b["global_theta"]:g}）</td>{"".join(cells)}<td>{isotxt}</td></tr>'

    sens_rows = ''.join(sens_row(n, b) for n, b in (
        ('基准', pbound), ('路由时尾部估计有误差（对数正态 σ=0.5）', sens['noise']),
        ('修好 bundle 浪费（冷页每 10 万 token 1.17%）', sens['permute']), ('独立 P 快 47%', sens['fast']),
        ('SLO：TTFT p90 ≤ 60 s', slo[60]), ('SLO：TTFT p90 ≤ 150 s', slo[150])))

    css = '''body{font:14.5px/1.75 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1120px;margin:28px auto;padding:0 24px;color:#1f2328}
h1{font-size:24px;margin-bottom:4px} h2{font-size:19px;border-bottom:1px solid #d0d7de;padding-bottom:5px;margin-top:44px} h3{font-size:16px;margin-top:26px} h4{font-size:14.5px;margin:18px 0 4px}
.sub{color:#57606a;font-size:13px}
.tldr{background:#f0f7ff;border-left:4px solid #0969da;padding:10px 18px;margin:16px 0}
.warn{background:#fff8e6;border-left:4px solid #d4a72c;padding:10px 18px;margin:16px 0}
.ok{background:#effaf1;border-left:4px solid #2da44e;padding:10px 18px;margin:16px 0}
.eq{background:#f6f8fa;padding:8px 14px;border-radius:6px;font-family:ui-monospace,Menlo,monospace;font-size:13px;margin:8px 0;white-space:pre-wrap}
table{border-collapse:collapse;margin:10px 0;font-size:13px} th,td{border:1px solid #d0d7de;padding:4px 8px;text-align:right;vertical-align:top}
th{background:#f6f8fa} td.l,th.l{text-align:left} td.sig{background:#effaf1} small{color:#57606a}
pre{background:#f6f8fa;padding:10px 14px;border-radius:6px;font-size:12px;overflow-x:auto} code{background:#f6f8fa;padding:1px 4px;border-radius:3px;font-size:12.5px}
.fig{border:1px solid #eaeef2;border-radius:6px;padding:12px;margin:14px 0} .cap{color:#57606a;font-size:12.5px;margin-top:6px}
nav{background:#f6f8fa;border-radius:6px;padding:8px 14px;font-size:13px} nav a{margin-right:12px;color:#0969da;text-decoration:none}'''

    doc = f'''<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>LEASH 设计文档与模拟评估</title><style>{css}</style></head><body>
<h1>LEASH：为不可撤回的 KV 借出整形 prefill 流量</h1>
<div class="sub">设计文档与模拟评估 · Unified KV（DeepSeek V4 Pro，P/D 分离，部分驻留 + 守恒池）· AgentX 负载 · 代码与数据：<code>pd_dsv4_run/leash_sim/</code> · 本文所有收益数字均来自模拟，不是真机实测</div>
<nav><a href="#s0">摘要</a><a href="#s1">1 为什么做</a><a href="#s2">2 怎么做</a><a href="#s3">3 预期收益</a><a href="#s4">4 模拟收益</a><a href="#s5">5 局限</a><a href="#s6">6 结论与下一步</a><a href="#sa">附录</a></nav>

<h2 id="s0">摘要</h2>
<div class="tldr"><ol>
<li><b>问题。</b>Unified KV 让 P 的显存替 D 保管冷页，D 持有这些页约 83 秒且无法收回；P 自己的显存需求却能在几步之内上涨。实测 P 自身需求 p99 达 87.6%，若按 p99 留余量，借出方只能长期借出约 12%。</li>
<li><b>思路。</b>保证由准入守卫给出：借出方维护一份账本，借出、本地预留、工作区和余量之和不超过池子。路由只决定兑现这份保证的代价：把“上下文重、计算轻”的请求（前缀 ÷ 尾部高）引到不外借的独立 P，借出方只承担上下文轻的请求。</li>
<li><b>模拟收益（主场景：5P3D，流水线空泡已修、借出方做 SM 扣减、D 用 V2）。</b>与最强的负载基线（按排队时间路由，路由时查账）相比，{gain_main}，95% 区间均不含 0；在“负载基线峰值的 95%”这一持续吞吐下，能长期保证的借出比例从 {pct(iso_main[0])} 提到 {pct(iso_main[1])}。4P3D（θ = {four["global_theta"]:g}）下，{gain_four}。</li>
<li><b>边界。</b>借出 ≤ 70% 时没有收益：此时瓶颈是借出预算，与请求在哪个 P 算无关。若 D 是瓶颈（主场景若 D 不用 V2），收益也不显著。阈值随拓扑变化（5P3D 约 10，4P3D 约 50）。</li>
<li><b>保证本身。</b>全部 {total:,} 次模拟运行中，物理越界、账本越界、预留未覆盖实际占用的次数合计为 {viol}。</li>
</ol></div>

<h2 id="s1">1. 为什么要做</h2>
<h3>1.1 原理：一个池子、两类租户、两个时间尺度</h3>
<p>一个显存池同时服务两类需求：一类是本地的、会突发的需求（prefill 计算），一类是借出去的、长期占用且不可撤回的需求（替解码端保管冷页）。借出的持有时长由解码时长决定（几十到上百秒），本地需求的变化以调度步为单位（几秒）。时间尺度不匹配时，经典做法只有两种：撤回借出（迁移或下沉冷页，代价高，且会打断解码），或按本地需求的峰值预留余量（浪费）。LEASH 走第三条路：不撤回借出，而是控制“接下来哪些请求进入借出方”，使借出方自身需求有可兑现的上界，并让这个上界尽量便宜。</p>

<h3>1.2 在本系统里的表现</h3>
<p><b>P 自身需求大且突发。</b>修复泄漏后的 M3 p64 普查（每约 7.5 秒一个快照）：P 自身需求（运行中 + 握块但不运行 + 等交接）均值 48.7%、p90 69.5%、p99 87.6%、最大 90.4%。按 p99 留余量，借出方只能长期借出约 12%。</p>
<p><b>运行中的高峰由两部分组成。</b>一是分块计算的工作区：窗口/状态组要为本步在算的每个 token 分配槽位（每在途 token 约 0.9–1.8 块，满负载时约占池 19%），而且窗口外的块要等请求下次被调度才回收（惰性回收），并发高时会堆积到 35–38%。二是多个“长前缀、短尾部”请求同时在跑时带进来的长程 KV：每步 8,192 token 的预算要靠多个约 2K 的尾部凑满，每个尾部都带着约 10 万 token 的完整上下文。</p>
<pre>{text('replay_peak_attr.txt')}</pre>
<p class="cap">表 1 · 高峰归因（<code>analysis/replay_peak_attr.py</code>，diag2_2141 逐请求时间线重建）：尾部 &lt; 3K 的请求占 65.6% 的请求数、11.7% 的计算量，却占高峰时段运行中长程 KV 的 77.1%；按前缀 ÷ 尾部 ≥ 50 分组则为 41.5% / 6.4% / 68.6%。</p>
<p><b>不加保证时，压力落在 P 一侧。</b>没有账本时，借出页和 P 的本地工作共用同一块物理显存。模拟里借出方在高负载下有 5–10% 的时间“有活但被显存卡住”，每次持续 4–8 秒，主要原因是在途 prefill 的预留挡住新的异步加载（<code>analysis/pstall.py</code>）。真实系统还会出现模拟器未建模的代价：运行中请求申请不到下一块时被抢占重算；本地前缀缓存被冲掉（M2 原生 P 本地命中 87%，M3 跌到 1–2%），更多请求只能走 store 加载并握块约 31.5 秒，形成正反馈。</p>

<h3>1.3 目标与评估口径</h3>
<p>目标：对借出给出可兑现的承诺，同时尽量保持 prefill 的服务能力。评估口径：横轴为保证借给 D 的比例 x（借出方池子的百分比），纵轴为同时满足 TTFT p90 ≤ 100 s、ITL p90 ≤ 80 ms 的最大持续吞吐；比较对象为同一份账本、同一借出比例下的不同路由策略。</p>

<h2 id="s2">2. 怎么做</h2>
<h3>2.1 设计原则</h3>
<ol>
<li><b>保证来自准入，路由只决定代价。</b>任何请求的单请求块数在准入时都能估算，难以预测的是多少请求同时驻留。只要准入守卫正确，所有请求都能被安全接纳；路由的作用是让守卫少触发、让借出方保持有效计算。</li>
<li><b>整形借出方的需求，而不是撤回借出。</b>让不可预测、上下文重的需求流向不外借的 P，借出方只承担上下文轻、计算重的工作。</li>
<li><b>所有可能耗尽的池子都记同一份账。</b>请求准入和接受新的借出检查同一个不等式；预留在发起加载之前记账，直到源块真正可复用才销账。</li>
</ol>
<h3>2.2 部署形态</h3>
<div class="fig">{svg_architecture()}<div class="cap">图 1 · 部署与数据流。unified 节点由两台机器组成，P1 和 D1 都是 PP2×TP4，D1 通过同节点对等访问读取 P1 上的冷页；剩下的机器单独部署 P2（TP8）。2P1D 为 1 个 unified 节点 + 1 个独立 P，5P3D 为 3 个 unified 节点 + 2 个独立 P。P2 交出的请求，冷页寄存到某个 P1、warm 页交给对应的 D1。</div></div>

<h3>2.3 账本与准入守卫</h3>
<p><b>原理。</b>对每个可能耗尽的块池 j，维护：</p>
<div class="eq">L_committed(j) + R_local(j) + W(j) + S(j) ≤ C(j)
  L_committed：已借出和已答应接收的冷页（含 P2 寄存进来的），≤ 借出预算 x·C
  R_local    ：已准入本地请求的整段长程块预留，从准入（发起加载之前）到源块可复用（交接或寄存完成）为止
  W          ：固定的工作区切片 = 每步 token 预算 × 在途深度 × 每 token 工作区块数，最多占本地预算的一半
  S          ：余量（2%）</div>
<p>本地请求准入时检查 R_local + 新请求整段长程块 ≤ 本地预算 − W；D 接纳一个请求（含 P2 的寄存）时检查 L_committed + 冷页 ≤ x·C。从“已加载”进入“运行中”只是换类别，不重复扣减、不提前释放。借出比例越高，W 越小，借出方的每步 token 预算按 W 自动缩小，表现为吞吐下降而不是卡死。</p>
<p><b>前提：分块算完即回收。</b>惰性回收下工作区随运行请求数变化，账本写不出确定上界。改为“分块结果返回时就调用 <code>remove_skipped_blocks()</code>”，按普查回放（<code>analysis/eager_replay.py</code>）：</p>
<pre>{text('eager_replay.txt')}</pre>
<p class="cap">表 2 · 分块算完即回收对 P 自身需求的影响（估算，单位：占 P 池百分比）。</p>

<h3>2.4 按显存强度分流</h3>
<p><b>原理。</b>每个请求消耗两种资源：算力（约等于尾部长度）和显存时间（前缀块数 × 停留时长）。定义显存强度 ρ = 前缀 ÷ 尾部。在流体模型里，借出方须承担计算份额 φ，最小化其显存时间是最小代价覆盖形式的分数背包问题，交换论证给出最优解是按 ρ 从小到大分给借出方，即阈值策略。峰值由账本的确定上界兜底。</p>
<p><b>规则。</b>ρ &gt; θ 的请求去独立 P；否则去当前账本装得下它的借出方（路由时查账，见 2.5），没有则去独立 P。</p>
<p><b>与缓存亲和一致。</b>agent 会话上下文只追加，高强度请求几乎都是会话的后续轮次：diag_1145 中 ρ ≥ 0.8 的请求 100% 是后续轮次，后续轮次里只有 2.6%（θ = 0.8）到 9.5%（θ = 5）因强度低被分到借出方。把高强度请求放到不外借、显存留得住前缀缓存的独立 P，两个目标方向一致；同一会话的后续轮次可以做软亲和，但保留逐轮选 P。</p>

<h3>2.5 路由时查账</h3>
<p>路由时用与准入相同的口径估算：借出方当前的预留 + 已发到它但未准入的请求的预留 + 本请求的整段长程块 ≤ 本地预算 − W。装不下就直接去独立 P。它只影响去向，不影响保证。实测（<code>redirect_cost.py</code>）不查账时 39–49% 的请求在借出方准入失败后被改投，改投前在借出方的等待只占这些请求 TTFT 的约 3%，改投的 RPC 往返加 2 秒对结果无可见影响；查账的收益主要来自避免大规模弹回造成的路由失真。改投只发生在准入之前，借出方尚未分配块、未开始加载，因此没有前缀迁移。</p>

<h3>2.6 阈值的选择</h3>
<p>同一拓扑内全局一个 θ 即可，接近每档借出比例单独调优。但最优 θ 随拓扑变化：独立 P 越少，θ 越要大，否则高强度请求（约占请求数的 70%）会压满少数独立 P 的请求处理能力与显存。按排队时间差在线调整阈值的控制器（η 三档、加或不加查账）在借出 65–85% 段比固定阈值低 2–8%，原因是阈值在上下界之间来回饱和，且“两边排队相等”不是这里的优化目标（<code>adapt_compare.py</code>）。建议：先用按独立 P 算力占比推出 θ 的静态规则；在线控制留待以借出方忙碌率或账本利用率为设定点、慢时间尺度的版本。</p>

<h3>2.7 在代码中的落点</h3>
<table><tr><th class=l>组件</th><th class=l>现状</th><th class=l>改动</th></tr>
<tr><td class=l>代理路由</td><td class=l><code>ukv_proxy.py</code> 对多个 prefiller 用 <code>itertools.cycle</code> 轮询</td><td class=l>按会话或 store lookup 估计前缀与尾部，计算 ρ；查询借出方账本余量；按 θ 选 P</td></tr>
<tr><td class=l>借出方准入</td><td class=l><code>Scheduler.schedule()</code> 等待队列分支、<code>allocate_slots(full_sequence_must_fit=True)</code>、<code>_inflight_prefill_reserved_blocks()</code></td><td class=l>增加按池账本：本地预留从发起加载到交接/寄存完成；工作区切片决定每步预算</td></tr>
<tr><td class=l>工作区回收</td><td class=l>窗口外块只在 <code>allocate_slots()</code> 开头和请求结束时由 <code>remove_skipped_blocks()</code> 回收</td><td class=l>在 <code>update_from_output()</code> 中对分块已完成的请求回收（按已完成 token，避开在途写入与异步保存）</td></tr>
<tr><td class=l>借出预算</td><td class=l>常驻比例静态（<code>UNIFIED_KV_RESIDENT_PAGE_RATIO</code>），借出不经准入</td><td class=l>D 接纳时检查借出方的借出预算；P2 寄存同样记账</td></tr>
<tr><td class=l>相关前提</td><td class=l>V1 流水线采样回传空泡；持久化 GEMM 未扣除常驻 CTA 占用的 SM</td><td class=l>P 侧跳过“采完即结束”请求的回传（约 45 行）；统一的有效 SM 数传给 DeepGEMM / Marlin / cuBLAS</td></tr>
</table>

<h2 id="s3">3. 预期收益（分析估算，未经模拟）</h2>
<p>以下是在模拟器完成之前，基于实测数据的静态估算，作为“为什么值得做”的依据；它们没有考虑排队与调度的动态变化。</p>
<ul>
<li><b>借出方自身需求的上界会大幅下降。</b>diag2_2141 的静态分流回放（<code>analysis/replay_route.py</code>）：两个 P 随机各分一半时，P1 运行中加握块的长程 KV p90 16.3%、最大 26.4%；按 ρ 排序、两边计算量各半时 p90 1.6%、最大 4.0%。</li>
<li><b>分块算完即回收再削一截。</b>运行中 p90 从 42.0% 降到 28.5%，最大从 57.7% 降到 37.9%（表 2）。</li>
<li><b>可借出比例的候选区间。</b>借出方的自身需求若只剩工作区切片和少量长程 KV，可借出比例的潜力在 70–80% 区间；但这一估算拼接了不同运行的数据，不能当作保证，需要模拟验证系统在收紧后的预算下仍能接住同样的流量。</li>
</ul>
<pre>{text('replay_route.txt')}</pre>
<p class="cap">表 3 · 静态分流回放：不同分流规则下 P1 自身长程需求（运行中 + 握块，占池百分比）。</p>

<h2 id="s4">4. 模拟得到的收益</h2>
<h3>4.1 模拟器</h3>
<p><b>原理。</b>离散事件模拟。负载按 AIPerf agentic replay 的规则从 AgentX 轨迹生成（闭环、轨迹记录的思考时间、subagent 派生与汇合）；P 按“每步 token 预算、FCFS、异步加载先握整段前缀、在途 prefill 预留、准入要求整段放得下”模拟 vLLM 调度；显存以各节点自己池子的块为单位记账；D 按驻留显存与借出预算接纳，ITL 随解码批大小线性增长。</p>
<p><b>关键参数与来源</b>（<code>sim.py</code> 的 <code>Config</code>）：P 每步耗时 3.1 s + 0.25 ms × 本步 token + 1.1e-9 s × Σ(token × 上下文)；流水线模式 <code>v1</code>（只有全为中间块的步两级重叠）或 <code>v2</code>（始终重叠）；长程 KV 每 token 5/256 块（TP8 独立 P 每卡存 61 层，取 2 倍）；工作区每在途 token 0.91 块（两块在途）；准入额度每 token 8,800/8,192 块；加载控制路径 8.4 s；交接 15 s；restore 25 s；借出冷页每 10 万 token 1.8%；D 驻留每 10 万 token 3.0%；ITL = 51.4 + 1.1 × 批大小 ms（D 用 V2 时按 −19%）。</p>
<p><b>校准</b>（1P1D、不启用账本、惰性回收，按 AIPerf 协议，16 个种子，对比修复泄漏后的 M3 p64）：</p>
<pre>{text('validate.txt')}</pre>
<div class="warn">吞吐、ITL、P 运行数与排队长度、借出与交接占用、D 并发基本吻合；TTFT 偏低约 25%、握块与自身需求偏低。显式按 V1 流水线规则建模时模拟反而更快（<code>results/validate_ppv1.txt</code>），说明真实 P 除采样回传空泡外还有其他停顿未建模。结论依赖策略之间的相对差异，绝对数值不应直接引用。</div>

<h3>4.2 实验设计</h3>
<ul>
<li><b>主场景</b>：5P3D；借出方 PP2×TP4、流水线空泡已修（<code>pp_mode=v2</code>）、SM 扣减后单 token 开销为原生的 1.08 倍；独立 P 为原生 TP8（微基准 3,021 token/s/实例，约为修复后借出方的 0.72 倍）；D 用 V2 解码；每个请求需要计算的 token 按实测对齐（尾部 × 1.28）。</li>
<li><b>对照场景</b>：4P3D（独立 P 少一个）；5P3D 但 D 不用 V2（D 成为瓶颈）；P 受限场景（两类 P 均按当前有空泡、未扣 SM 的速度，即最早的主实验）。</li>
<li><b>策略</b>：所有策略使用同一份账本与同一借出比例；基线为按排队时间路由（路由时查账，最强基线）；LEASH 为强度阈值 + 路由时查账，θ 为该场景下按全部借出比例平均表现选出的全局值。</li>
<li><b>统计</b>：每个点 16 个随机种子（种子决定每条通道的轨迹序列，因此做配对比较），300 次配对自助法给出 95% 区间；负载按闭环通道数逐档加压，取满足 SLO 的最大负载，在 TTFT 越过阈值处线性插值。</li>
</ul>

<h3>4.3 主结果（5P3D）</h3>
<div class="fig">{fig_main}<div class="cap">阴影为 95% 自助法区间。借出 ≤ 70% 时两条曲线重合；借出 ≥ 75% 时 LEASH 下降得更慢。</div></div>
<table><tr><th class=l>指标</th>{head}</tr>
<tr><td class=l>按排队时间路由（查账），请求/秒</td>{rate_cells(main, 'lwg', L)}</tr>
<tr><td class=l>LEASH，请求/秒</td>{rate_cells(main, km, L)}</tr>
<tr><td class=l>LEASH 相对差 [请求/秒差的 95% 区间]</td>{diff_cells(main, km, 'lwg', L)}</tr></table>
<table><tr><th class=l>同吞吐下能长期保证的借出比例</th><th>按排队时间路由（查账）</th><th>LEASH</th></tr>
<tr><td class=l>≥ 基线峰值的 95%</td><td>{iso(main, 0.95, 'lwg')}</td><td>{iso(main, 0.95, km)}</td></tr>
<tr><td class=l>≥ 基线峰值的 90%</td><td>{iso(main, 0.9, 'lwg')}</td><td>{iso(main, 0.9, km)}</td></tr></table>

<h3>4.4 为什么借出 ≤ 70% 时没有收益，以及收益从哪里来</h3>
<p><b>原理。</b>两个约束随借出比例反向变化：借出预算 x·C 决定 D 能同时接纳多少解码请求，本地预算决定借出方能容纳多少 prefill 工作。LEASH 只改变请求在哪个 P 算，不改变每个解码请求要占多少冷页，因此只有当本地预算是紧约束时才有收益。</p>
<table><tr><th>借出</th><th>借出页 均值 / <b>峰值</b>（预算）</th><th>本地预算</th><th>借出方自身需求 p99<br>基线 / LEASH</th><th>借出方忙碌率<br>基线 / LEASH</th><th>独立 P 忙碌率<br>基线 / LEASH</th><th>D 同时解码<br>基线 / LEASH</th><th>请求/秒<br>基线 / LEASH</th><th>守卫改投/小时<br>基线 / LEASH</th></tr>
{constraint_rows(cons_main, 'lwg', 'ftg')}</table>
<p class="cap">表 4 · 主场景下各约束的松紧（每个策略取刚好满足 SLO 的最大负载点，<code>analysis/constraints.py</code>）。</p>
<ul>
<li><b>借出 ≤ 70%：借出预算是瓶颈。</b>借出页峰值正好顶到预算，吞吐随借出比例上涨；借出方忙碌率只有 0.4–0.5，本地预算有富余。LEASH 把借出方自身需求压低了（50% 时 p99 从 41.7% 降到 26.6%），但省出的显存没有用处。</li>
<li><b>借出 ≥ 75%：本地预算成为瓶颈。</b>借出页不再顶到预算；借出方的每步 token 预算被工作区切片压到 1,767–5,081，基线下借出方忙碌率掉到 0.35–0.46、独立 P 被压到 0.74–0.77；LEASH 让借出方保持 0.56–0.68 的忙碌率，D 同时解码的请求更多，吞吐差距由此出现。</li>
<li><b>交叉点的位置</b>由每个解码请求占的冷页大小、D 的容量和独立 P 的数量决定：冷页越小或 D 越强，交叉点越往左；独立 P 越少，本地预算越早成为瓶颈。</li>
</ul>

<h3>4.5 其它场景</h3>
<h4>4P3D（3 个 unified 节点 + 1 个独立 P）</h4>
<div class="fig">{fig_four}<div class="cap">θ 取 5–20 时，唯一的独立 P 被高强度请求压满（θ = 5 时吞吐只有 0.556）；θ = {four["global_theta"]:g} 时各借出比例都不低于基线。</div></div>
<table><tr><th class=l>4P3D</th>{''.join(f'<th>{x:.0%}</th>' for x in four['lends'])}</tr>
<tr><td class=l>LEASH（θ={four["global_theta"]:g}）相对差</td>{diff_cells(four, k4, 'lwg', four['lends'])}</tr></table>
<p>同吞吐（基线峰值 95%）下保证借出：{iso(four, 0.95, 'lwg')} → {iso(four, 0.95, k4)}。</p>
<h4>D 成为瓶颈时</h4>
<table><tr><th class=l>5P3D，D 不用 V2</th>{head}</tr>
<tr><td class=l>流水线空泡已修：LEASH 相对差</td>{diff_cells(dbound, kd, 'lwg', L)}</tr>
<tr><td class=l>V1（有空泡）：LEASH 相对差</td>{diff_cells(v1, kv, 'lwg', L)}</tr></table>
<p>D 不用 V2 时，3 个 D 在 ITL SLO 下的并发决定了吞吐上限（约 0.89 请求/秒），借出 60–85% 吞吐基本持平，LEASH 的差别都在 4% 以内且大多不显著。</p>
<h4>P 受限场景（最早的主实验）</h4>
<div class="fig">{fig_pb}<div class="cap">两类 P 均按当前有空泡、未扣 SM 的速度，P 是整个系统的瓶颈。此时收益最大：同吞吐下保证借出 {pct(iso_pb[0])} → {pct(iso_pb[1])}。</div></div>
<table><tr><th class=l>P 受限场景</th>{headp}</tr>
<tr><td class=l>LEASH vs 按排队时间路由（查账）</td>{diff_cells(pbound, kp, 'lwg', Lp)}</tr>
<tr><td class=l>LEASH vs 按排队时间路由（不查账）</td>{diff_cells(pbound, kp, 'lw', Lp)}</tr></table>
<h4>敏感性（P 受限场景）</h4>
<table><tr><th class=l>设定</th>{headp}<th>≥95% 峰值时的最大借出</th></tr>{sens_rows}</table>
<p class="cap">绿色单元格：配对差的 95% 区间不含 0。尾部估计误差、修好 bundle 浪费、放宽 SLO 下结论稳定；独立 P 明显更快时收益消失；SLO 收紧到 60 s 时需要重新调 θ。</p>

<h3>4.6 其它发现</h3>
<ul>
<li><b>自适应阈值不如固定阈值。</b><pre>{text('adapt_5p3d.txt')}</pre></li>
<li><b>不加保证时 P 的停顿</b>（<code>analysis/pstall.py</code>）：<pre>{text('pstall.txt')}</pre></li>
</ul>

<h2 id="s5">5. 局限与风险</h2>
<ul>
<li><b>所有收益来自模拟。</b>模拟对当前系统的 TTFT 偏低约 25%，且显式的 V1 流水线模型比实测更快，说明还有未建模的 P 停顿；抢占重算、借出方本地前缀缓存、改投的排队位置都做了简化。</li>
<li><b>速度参数来自微基准推算。</b>独立 P 与借出方的相对速度决定了收益的有无（独立 P 明显更快时收益消失）；修复后的 TP8 独立 P 步长、跨节点冷页寄存的完成延迟都需要真机测量。</li>
<li><b>收益只在高借出区间。</b>借出 ≤ 70% 无收益；D 是瓶颈时无收益。收益大小依赖交叉点的位置。</li>
<li><b>阈值依赖拓扑。</b>需要随独立 P 的数量和速度设定；在线控制器尚无可用设计。</li>
<li><b>前提条件尚未实现。</b>分块算完即回收、SM 扣减、流水线空泡修复、P2→P1 冷页寄存都还没有在 unified KV 分支上正式实现。</li>
<li><b>负载只覆盖 AgentX。</b>前缀与尾部之比不再重尾的负载里，收益会更小。</li>
<li><b>新颖性需要收窄。</b>弹性显存池与缓存局部性路由（MemServe）、prefill 持有 KV 直至 decode 接纳的双池调度（Dual-Memory Request Scheduling）已有工作；本文可主张的是“对长期不可撤回的 decode 冷页承诺容量，并通过整形 prefill 流量降低兑现承诺的代价”。</li>
</ul>

<h2 id="s6">6. 结论与下一步</h2>
<p>LEASH 把“借出不可撤回”的风险变成一份由准入守卫兑现的契约，并在本地预算成为瓶颈的区间，通过按显存强度分流降低兑现契约的代价。在前瞻主场景中，它把同等持续吞吐下可长期保证的借出比例提高约 {100 * (iso_main[1] - iso_main[0]):.1f} 个百分点，在借出 ≥ 75% 时多接住 {by_main[0.75][0]:.1%} 到 {by_main[0.9][0]:.1%} 的流量；在借出不高、或瓶颈在 D 时没有收益。</p>
<ol>
<li>在 unified KV 分支上实现前提条件：分块算完即回收、P 侧 SM 扣减、P 侧跳过“采完即结束”请求的回传。</li>
<li>测量 TP8 独立 P 的步长和 P2→P1 冷页寄存的完成延迟，回填模拟器，复核交叉点与阈值。</li>
<li>实现账本（借出方准入 + D 接纳）与路由（代理侧强度阈值 + 查账），在 5P3D 上取借出 75% 与 85% 两点，与最强负载基线做真机对照。</li>
<li>设计按独立 P 算力占比推出 θ 的规则，并在 4P3D / 5P3D 上验证。</li>
</ol>

<h2 id="sa">附录</h2>
<h3>A. 复现</h3>
<pre>cd pd_dsv4_run/leash_sim
python workload.py                                          # 轨迹 → workload_cache.json.gz
python validate.py --seeds 16 --set warmup_s=0 measure_s=1800 grace_s=600
S="lender_speed=1.36 free_speed=2.07 tail_scale=1.28"
python sweep.py --topology 5p3d --tag _smcut_v2_dv2 --seeds 16 --policies lwg ftg:5 ftg:10 ftg:20 ftg:50 \\
    --lends 0.5 0.6 0.7 0.75 0.8 0.85 0.9 --lanes 64 96 128 160 192 224 256 288 320 \\
    --set pp_mode=v2 $S itl0_ms=41.6 itl1_ms=0.89
gzip results/sweep_5p3d_smcut_v2_dv2.jsonl
python bootstrap.py results/sweep_5p3d_smcut_v2_dv2.jsonl.gz --boot 300 --json results/boot_5p3d_smcut_v2_dv2.json
python analysis/constraints.py results/sweep_5p3d_smcut_v2_dv2.jsonl.gz lwg:5 ftg:10 --json results/constraints_5p3d_smcut_v2_dv2.json
python analysis/eager_replay.py > results/eager_replay.txt
python analysis/replay_peak_attr.py > results/replay_peak_attr.txt
python analysis/replay_route.py > results/replay_route.txt
python analysis/pstall.py > results/pstall.txt
python render_design_doc.py</pre>
<h3>B. 文件</h3>
<ul>
<li><code>workload.py</code> 轨迹解析；<code>sim.py</code> 模拟器；<code>sweep.py</code> 并行扫描；<code>analyze.py</code> / <code>bootstrap.py</code> 最大持续吞吐与配对自助法；<code>validate.py</code> 校准；<code>adapt_compare.py</code>、<code>redirect_cost.py</code>、<code>analysis/</code> 专项分析；<code>REPORT_leash_sim.html</code> 早期报告（P 受限场景）。</li>
<li><code>results/</code>：<code>sweep_*.jsonl.gz</code> 逐次运行结果，<code>boot_*.json</code> 自助法汇总，<code>*.txt</code> 专项分析输出。</li>
</ul>
</body></html>'''
    (HERE / 'DESIGN_LEASH.html').write_text(doc, encoding='utf-8')
    print('wrote', HERE / 'DESIGN_LEASH.html', f'({total} runs, {viol} violations)')


if __name__ == '__main__':
    render()
