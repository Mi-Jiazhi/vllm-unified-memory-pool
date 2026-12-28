#!/usr/bin/env python3
"""Render REPORT_leash_sim.html from results/*.json (standard library only)."""

import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
COLORS = {'LEASH': '#e8710a', '按排队时间路由 + 守卫（路由时查账）': '#1a73e8',
          '按排队时间路由 + 守卫': '#8ab4f8', '轮询 + 守卫': '#9334e6'}


def load(name):
    return json.load(open(RES / name))


def svg_chart(lends, series, title, ylabel, w=760, h=320):
    pad_l, pad_r, pad_t, pad_b = 64, 16, 30, 46
    vals = [v for s in series.values() for v in s['y']] + [c for s in series.values() for lo_hi in s.get('ci', []) for c in lo_hi]
    lo, hi = min(vals) * 0.95, max(vals) * 1.03
    X = lambda x: pad_l + (x - lends[0]) / (lends[-1] - lends[0]) * (w - pad_l - pad_r)
    Y = lambda y: h - pad_b - (y - lo) / (hi - lo) * (h - pad_t - pad_b)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{html.escape(title)}">',
           f'<text x="{pad_l}" y="18" font-size="13" font-weight="600">{html.escape(title)}</text>']
    for i in range(6):
        v = lo + (hi - lo) * i / 5
        out.append(f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#eaeef2"/>'
                   f'<text x="{pad_l - 6}" y="{Y(v) + 4:.1f}" font-size="11" text-anchor="end" fill="#57606a">{v:.2f}</text>')
    for x in lends:
        out.append(f'<text x="{X(x):.1f}" y="{h - pad_b + 16}" font-size="11" text-anchor="middle" fill="#57606a">{x:.0%}</text>')
    out.append(f'<text x="{(pad_l + w - pad_r) / 2}" y="{h - 8}" font-size="11.5" text-anchor="middle" fill="#57606a">保证借给 D 的比例（借出方池子）</text>')
    out.append(f'<text x="14" y="{(pad_t + h - pad_b) / 2}" font-size="11.5" fill="#57606a" transform="rotate(-90 14 {(pad_t + h - pad_b) / 2})" text-anchor="middle">{html.escape(ylabel)}</text>')
    for name, s in series.items():
        c = COLORS[name]
        if s.get('ci'):
            pts = [f'{X(x):.1f},{Y(lohi[1]):.1f}' for x, lohi in zip(lends, s['ci'])]
            pts += [f'{X(x):.1f},{Y(lohi[0]):.1f}' for x, lohi in reversed(list(zip(lends, s['ci'])))]
            out.append(f'<polygon points="{" ".join(pts)}" fill="{c}" opacity="0.15"/>')
        out.append(f'<polyline points="{" ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(lends, s["y"]))}" fill="none" stroke="{c}" stroke-width="2.2"/>')
        for x, y in zip(lends, s['y']):
            out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3" fill="{c}"/>')
    lx = pad_l + 8
    for name in series:
        out.append(f'<rect x="{lx}" y="{pad_t + 2}" width="10" height="10" fill="{COLORS[name]}"/>'
                   f'<text x="{lx + 14}" y="{pad_t + 11}" font-size="11.5">{html.escape(name)}</text>')
        lx += 14 + 13 * len(name) + 18
    out.append('</svg>')
    return '\n'.join(out)


def main_series(b, leash_key):
    s = {'LEASH': {'y': b['point'][leash_key], 'ci': b['ci'][leash_key]},
         '按排队时间路由 + 守卫（路由时查账）': {'y': b['point']['lwg'], 'ci': b['ci']['lwg']},
         '按排队时间路由 + 守卫': {'y': b['point']['lw']},
         '轮询 + 守卫': {'y': b['point']['rr']}}
    return s


def diff_row(b, leash_key, base):
    cells = []
    for i, x in enumerate(b['lends']):
        rel, lo, hi = b['diffs'][f'{leash_key} vs {base}'][i]
        sig = lo > 0 or hi < 0
        cells.append(f'<td{" class=sig" if sig else ""}>{rel:+.1%}<br><small>[{lo:+.3f}, {hi:+.3f}]</small></td>')
    return ''.join(cells)


def iso_cell(b, frac, key):
    est, (lo, hi) = b['iso'][str(frac)][key]
    if est is None or lo is None:
        return '<td>—</td>'
    return f'<td>{est:.1%}<br><small>[{lo:.1%}, {hi:.1%}]</small></td>'


def render():
    b5, b2 = load('boot_5p3d.json'), load('boot_2p1d.json')
    k5, k2 = f'ftg(theta={b5["global_theta"]:g})', f'ftg(theta={b2["global_theta"]:g})'
    sens = {t: load(f'boot_5p3d_sens_{t}.json') for t in ('noise', 'permute', 'fast')}
    slo = {s: load(f'boot_5p3d_ttft{s}.json') for s in (60, 150)}
    validate = (RES / 'validate.txt').read_text()
    mech = (RES / 'mechanism_5p3d.txt').read_text()
    lends = b5['lends']
    head = ''.join(f'<th>{x:.0%}</th>' for x in lends)

    def sens_row(name, b):
        key = f'ftg(theta={b["global_theta"]:g})'
        by_lend = dict(zip(b['lends'], b['diffs'][f'{key} vs lwg']))
        cells = []
        for x in lends:
            if x not in by_lend:
                cells.append('<td>—</td>')
                continue
            rel, lo, hi = by_lend[x]
            sig = lo > 0 or hi < 0
            cells.append(f'<td{" class=sig" if sig else ""}>{rel:+.1%}</td>')
        iso95 = b['iso']['0.95']
        a, l = iso95.get('lwg', (None, None)), iso95.get(key, (None, None))
        iso = f'{a[0]:.1%} → {l[0]:.1%}' if a[0] and l[0] else '—'
        return f'<tr><td class=l>{name}（θ={b["global_theta"]:g}）</td>{"".join(cells)}<td>{iso}</td></tr>'

    sens_rows = []
    for name, key in (('基准（与主表相同）', None), ('路由时尾部估计有误差（对数正态 σ=0.5）', 'noise'),
                      ('修好 bundle 浪费（每 10 万 token 借出 1.17%）', 'permute'), ('独立 P 按原生速度（快 47%）', 'fast'),
                      ('SLO：TTFT p90 ≤ 60 s', 60), ('SLO：TTFT p90 ≤ 150 s', 150)):
        b = b5 if key is None else (slo[key] if isinstance(key, int) else sens[key])
        sens_rows.append(sens_row(name, b))
    css = '''body{font:14.5px/1.7 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1120px;margin:28px auto;padding:0 22px;color:#1f2328}
h1{font-size:23px} h2{font-size:18.5px;border-bottom:1px solid #d0d7de;padding-bottom:5px;margin-top:40px} h3{font-size:15.5px;margin-top:24px}
.tldr{background:#f0f7ff;border-left:4px solid #0969da;padding:10px 16px;margin:16px 0}
.warn{background:#fff8e6;border-left:4px solid #d4a72c;padding:10px 16px;margin:16px 0}
table{border-collapse:collapse;margin:10px 0;font-size:13px} th,td{border:1px solid #d0d7de;padding:4px 8px;text-align:right;vertical-align:top}
th{background:#f6f8fa} td.l,th.l{text-align:left} td.sig{background:#effaf1} small{color:#57606a}
pre{background:#f6f8fa;padding:10px 14px;border-radius:6px;font-size:12px;overflow-x:auto} code{background:#f6f8fa;padding:1px 4px;border-radius:3px;font-size:12.5px}
.fig{border:1px solid #eaeef2;border-radius:6px;padding:12px;margin:14px 0}'''
    iso_keys = ['lw', 'lwg', k5]
    doc = f'''<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>LEASH 模拟评估</title><style>{css}</style></head><body>
<h1>LEASH 模拟评估：在保证借出的前提下，按显存强度分流能多接住多少流量</h1>
<p><small>代码与数据：<code>pd_dsv4_run/leash_sim/</code>。负载为 AgentX（cc-traces-weka-062126-256k，393 条轨迹），模型参数按 M3（DeepSeek V4 Pro，PP2×TP4 unified KV）实测校准。所有数字均来自模拟，不是真机实测。</small></p>

<div class="tldr"><b>结论</b><ol>
<li><b>保证由准入守卫给出，所有策略都兑现了。</b>每个借出方维护一份账本：本地预留（请求从准入到源块可复用为止的整段长程块）、固定的工作区切片、已承诺的借出页，三者之和不超过池子减去余量。全部 81,328 次运行里，物理越界、账本越界、预留未覆盖物理占用的次数都是 0。</li>
<li><b>借出比例不高时，路由策略几乎无关紧要。</b>借出 ≤ 60% 时，D 的并发被借出预算卡住，LEASH 与按排队时间路由的差别在 ±1–2% 内。</li>
<li><b>借出比例高时，LEASH 让同样严格的约束付出更小的代价。</b>5P3D、借出 75–85%：比最强的负载基线（按排队时间路由，路由时就检查账本余量）高 8.6–11.0%，95% 区间均不含 0。在"最好的负载基线峰值吞吐的 95%"这一持续吞吐下，能长期保证的借出比例从 {b5["iso"]["0.95"]["lwg"][0]:.1%} 提到 {b5["iso"]["0.95"][k5][0]:.1%}。</li>
<li><b>机制与假设一致。</b>借出方本地预算很紧时，LEASH 只把"计算重、上下文轻"的请求交给它，借出方忙碌率和计算份额都更高（借出 75%：0.87 / 67% vs 0.73 / 45%），守卫几乎不触发，D 实际用上的借出页也更多。</li>
<li><b>简单阈值就够。</b>全局只用一个固定阈值，效果接近每档单独调优。按预计排队时间差在线调整阈值的控制器（η ∈ {{0.0005, 0.002, 0.01}}，加或不加路由时查账）在借出 65–85% 段都比固定阈值低 2–8%，表现接近负载基线；原因是阈值在上下界之间来回饱和，而且"两边排队相等"并不是这里该追的目标。更稳的控制器（慢时间尺度、以借出方账本利用率或忙碌率为设定点）留作后续工作。</li>
<li><b>边界条件。</b>独立 P 若按原生速度运行（快 47%），优势消失：独立 P 能吸收所有溢出，按负载路由已足够。SLO 收紧到 60 s 时需要重新调阈值，借出 70–75% 段 LEASH 略差、80–85% 段明显更好。</li>
</ol></div>

<h2>1. 评估问题与口径</h2>
<p><b>原理。</b>D 借用的页约持有 83 秒，而 P 的需求能在几步内上涨；两者时间尺度不匹配时，要么撤回借出（代价高），要么为 P 留足余量。LEASH 的主张是：保证由准入守卫给出，路由只决定兑现保证的代价。因此主实验固定"同一份账本、同一借出比例"，只比较"下一个请求去哪个 P"。</p>
<p><b>主图口径。</b>横轴是保证借给 D 的比例 x（借出方池子的百分比，借出预算 = x·C，本地预算 = C − x·C − 2% 余量）；纵轴是同时满足 TTFT p90 ≤ 100 s、ITL p90 ≤ 80 ms 的最大持续吞吐（闭环通道数逐档加压，取满足 SLO 的最大负载点，并在 TTFT 越过阈值处线性插值）。每个点 16 个随机种子，种子决定每条通道的轨迹序列，因此不同策略在同一组种子上做配对比较，区间用 300 次配对自助法给出。</p>
<p><b>对照组。</b></p>
<ul>
<li><b>按排队时间路由 + 守卫（路由时查账）</b>：最强基线。在所有 P 中选预计排队时间最短的；借出方只有在当前账本装得下这个请求时才参与比较。</li>
<li><b>按排队时间路由 + 守卫</b>：同上，但不在路由时查账，请求在借出方准入失败时才改投。</li>
<li><b>轮询 + 守卫</b>：参照。</li>
<li><b>LEASH</b>：前缀 ÷ 尾部 > θ 的请求去独立 P；否则去借出方（路由时查账，装不下则去独立 P）。θ 取全局一个值（5P3D θ = {b5["global_theta"]:g}，2P1D θ = {b2["global_theta"]:g}），在 θ ∈ {{1, 2, 5, 10, 20}} 中按所有借出比例的平均表现选出。</li>
</ul>

<h2>2. 主结果</h2>
<div class="fig">{svg_chart(lends, main_series(b5, k5), '5P3D（3 个 unified 节点 + 2 个独立 P）', '最大持续吞吐（请求/秒）')}</div>
<div class="fig">{svg_chart(b2["lends"], main_series(b2, k2), '2P1D（1 个 unified 节点 + 1 个独立 P）', '最大持续吞吐（请求/秒）')}</div>
<h3>2.1 LEASH 相对最强基线的配对差（5P3D）</h3>
<p>单元格为相对差，下方为请求/秒差值的 95% 区间；绿色表示区间不含 0。</p>
<table><tr><th class=l>拓扑</th>{head}</tr>
<tr><td class=l>5P3D：LEASH vs 按排队时间路由（路由时查账）</td>{diff_row(b5, k5, 'lwg')}</tr>
<tr><td class=l>5P3D：LEASH vs 按排队时间路由</td>{diff_row(b5, k5, 'lw')}</tr>
<tr><td class=l>2P1D：LEASH vs 按排队时间路由（路由时查账）</td>{diff_row(b2, k2, 'lwg')}</tr>
</table>
<h3>2.2 同等持续吞吐下能长期保证的借出比例</h3>
<p>目标吞吐取两种负载基线中较高峰值的 90% 或 95%；表中为仍能达到该吞吐的最大借出比例（在借出比例网格上插值）及区间。</p>
<table><tr><th class=l>拓扑与目标</th><th>按排队时间路由</th><th>按排队时间路由（路由时查账）</th><th>LEASH</th></tr>
<tr><td class=l>5P3D，≥ 95% 峰值</td>{iso_cell(b5, 0.95, 'lw')}{iso_cell(b5, 0.95, 'lwg')}{iso_cell(b5, 0.95, k5)}</tr>
<tr><td class=l>5P3D，≥ 90% 峰值</td>{iso_cell(b5, 0.9, 'lw')}{iso_cell(b5, 0.9, 'lwg')}{iso_cell(b5, 0.9, k5)}</tr>
<tr><td class=l>2P1D，≥ 95% 峰值</td>{iso_cell(b2, 0.95, 'lw')}{iso_cell(b2, 0.95, 'lwg')}{iso_cell(b2, 0.95, k2)}</tr>
<tr><td class=l>2P1D，≥ 90% 峰值</td>{iso_cell(b2, 0.9, 'lw')}{iso_cell(b2, 0.9, 'lwg')}{iso_cell(b2, 0.9, k2)}</tr>
</table>
<p>2P1D 只有一个独立 P，溢出无处分摊：不在路由时查账的纯阈值策略在借出 70–80% 段反而更好（把请求留在借出方排队，比堆到唯一的独立 P 上划算），但在借出 90% 时明显更差。报告以路由时查账的版本作为 LEASH，因为它在全区间都不比基线差。</p>

<h2>3. 机制：同样的预算，谁在干活</h2>
<p><b>原理。</b>本地预算很紧时，借出方只装得下上下文小的请求。按负载路由送来的请求上下文大小不一，大上下文请求很快占满预留，借出方随即空等，溢出全部压到独立 P；按强度路由只把冷启动、尾部长、前缀短的请求交给借出方，同一份预算能持续支撑计算。</p>
<pre>{html.escape(mech)}</pre>
<p>读法：借出 75%、128 条通道时，LEASH 的借出方忙碌率 0.87、承担 67% 的 prefill 计算，最强基线分别是 0.73 和 45%；独立 P 忙碌率从 0.91 降到 0.84；D 同时解码从 16.4 增到 17.2 个，实际用上的借出页从 46.7% 增到 52.0%。不在路由时查账的基线每小时触发 1,600–2,300 次守卫改投。</p>

<h2>4. 敏感性（5P3D，LEASH vs 按排队时间路由（路由时查账））</h2>
<table><tr><th class=l>设定</th>{head}<th>≥95% 峰值时的最大借出</th></tr>{''.join(sens_rows)}</table>
<p>绿色单元格表示配对差的 95% 区间不含 0；“—”表示该设定没有扫这一档借出比例。每一行的 θ 都是在该设定下按全部借出比例的平均表现重新选出的全局值。</p>

<h2>5. 模拟器与校准</h2>
<p><b>原理。</b>离散事件模拟。负载按 AIPerf 的 agentic replay 规则从轨迹生成；P 按"每步 token 预算、FCFS、异步加载先握整段前缀、在途 prefill 预留"模拟 vLLM 调度；显存以每个节点自己池子的块为单位记账；D 按驻留显存与借出预算准入，ITL 随解码批大小线性增长。</p>
<p><b>映射到实测与代码的关键参数</b>（<code>sim.py</code> 的 <code>Config</code>）：</p>
<ul>
<li>P 每步耗时 = 3.1 s + 0.25 ms × 本步 token + 1.1e-9 s × Σ(token × 上下文)；从逐步记录与第 1 级 worker 执行记录拟合，第 1 级约 73% 时间忙，P 实际一次只推进一步。</li>
<li>长程 KV 每 token 5/256 块（独立 P 因每卡存全部 61 层取 2 倍）；分块工作区每在途 token 1.82 块；准入额度每 token 8,800/8,192 块（来自启动日志的容量计算）；新的异步加载要先扣除所有在途 prefill 的剩余需求（<code>_inflight_prefill_reserved_blocks</code>）。</li>
<li>加载控制路径 8.4 s + 每 10 万 token 0.32 s；交接 15 s；restore 25 s；借出页每 10 万 token 1.8%（当前 bundle 浪费）；D 驻留每 10 万 token 3.0%；ITL = 51.4 + 1.1 × 批大小 ms（M3 p64 / p128 两点）。</li>
<li>负载：每个请求的可复用前缀 = 与同一轨迹此前所有请求的块哈希最长公共前缀；subagent 链首请求按 AIPerf 的缓存打散不复用；思考时间按轨迹记录原样回放。</li>
</ul>
<p><b>校准</b>：1P1D、不启用账本、惰性回收，按 AIPerf 协议（不预热、测 1,800 s、收尾 600 s），16 个种子，对比修复泄漏后的 M3 p64 实测：</p>
<pre>{html.escape(validate)}</pre>
<div class="warn"><b>校准偏差。</b>吞吐、ITL、P 运行数与排队长度、借出与交接占用、D 并发基本吻合；TTFT 偏低约 25%（均值 120 vs 161 s），握块但不运行偏低（9 vs 15%），自身需求均值偏低（35 vs 49%）。主要原因是模拟中每个请求需要计算的 token 少约 20%（6.1% vs 7.7%），以及工作区的惰性回收只近似实现。结论依赖的是策略之间的相对差异，绝对数值不应直接引用。</div>

<h2>6. 局限与下一步</h2>
<ul>
<li><b>所有结论来自模拟。</b>独立 P（TP8）的步长、跨节点寄存的完成延迟、P2→P1 冷页寄存都是假设；"独立 P 按原生速度"一项已显示结论对这一假设敏感，真机上需先测 TP8 独立 P 的步长。</li>
<li><b>账本假设分块算完即回收已实现。</b>在惰性回收下工作区随运行请求数变化，包络无法写成确定上界。</li>
<li><b>负载只覆盖 AgentX。</b>普通对话或跨会话共享短前缀的负载中，显存强度分布更平，预期收益更小。</li>
<li><b>下一步。</b>①在 5P3D 真机上实现"路由时查账 + 全局阈值"（代理侧改动 + 借出方准入检查），取借出 70% 与 80% 两点，对照最强负载基线；②测独立 P 步长与寄存延迟，回填模拟器后复核边界条件。</li>
</ul>

<h2>7. 复现</h2>
<pre>cd pd_dsv4_run/leash_sim
python workload.py                      # 解析轨迹 → workload_cache.json.gz
python validate.py --seeds 16 --set warmup_s=0 measure_s=1800 grace_s=600
python sweep.py --topology 5p3d --tag _fine --seeds 16 --policies lw rr at ft:2 ft:5 ft:10 \\
    --lends 0.3 0.4 0.5 0.55 0.6 0.65 0.7 0.75 0.8 --lanes 48 64 80 96 104 112 120 128 136 144 152 160 176 192
#  同样的命令再跑 --tag _fine_ext（--lends 0.85 0.9）、_fine_lwg（--policies lwg）、_fine_ftg（--policies ftg:2 ftg:5 ftg:10 ftg:20）；
#  2P1D 用 --lanes 16 20 24 28 32 36 40 44 48 56 64 72 80；敏感性用 --tag _sens_noise --set tail_noise=0.5 等
gzip results/sweep_*.jsonl
python bootstrap.py results/sweep_5p3d_fine*.jsonl.gz --boot 300 --json results/boot_5p3d.json
python render_report.py</pre>
</body></html>'''
    (HERE / 'REPORT_leash_sim.html').write_text(doc, encoding='utf-8')
    print('wrote', HERE / 'REPORT_leash_sim.html')


if __name__ == '__main__':
    render()
