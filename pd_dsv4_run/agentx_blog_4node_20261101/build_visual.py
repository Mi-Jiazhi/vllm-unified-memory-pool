#!/usr/bin/env python3
"""Visual report (same layout as report_agentx_pd_store_pro_layouts_xnode.html) for the S1 run.

Usage: build_visual.py DATA_DIR OUTPUT_HTML
DATA_DIR: s1/summary.json + store_report.json, ref_m1.json / ref_m2.json, smoke/chunk_bench.json,
ref_t0_{tp8,pp2}_8k.json, bn/<cfg>_p<level>.json (extract_bn.py).
"""

import json
import sys
from pathlib import Path

CFGS = [
    ('s1', 'S1 · PP2-TP8 P + PP2-TP8 D', 32, '#e15759', 's1/summary.json'),
    ('m2', 'M2 · PP2×TP4 1P1D', 16, '#59a14f', 'ref_m2.json'),
    ('m1', 'M1 · TP8 1P1D', 16, '#4e79a7', 'ref_m1.json'),
]
LEVELS = [64, 128, 256, 512]


def g(d, *path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def r(v, n=1):
    return None if v is None else round(v, n)


def main() -> None:
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    layouts, cases = [], []
    for key, name, gpus, color, path in CFGS:
        summ = {int(e['case'].rsplit('_p', 1)[1]): e for e in json.loads((data / path).read_text())}
        row = {k: [] for k in ('thr', 'win', 'perGpu', 'ttft', 'ttftP90', 'itl', 'pgpu', 'dkv', 'pkv', 'cancel',
                               'errors', 'xfer', 'dkvTok', 'pkvTok', 'compute', 'drun')}
        for lv in LEVELS:
            e = summ.get(lv)
            bn_path = data / 'bn' / f'{key}_p{lv}.json'
            bn = json.loads(bn_path.read_text()) if bn_path.exists() else None
            w = (e or {}).get('send_window', {})
            row['thr'].append(r(g(e, 'aiperf', 'output_token_throughput')))
            win = w.get('output_tok_s_est')
            row['win'].append(r(win))
            row['perGpu'].append(r(win / gpus if win else None, 2))
            row['ttft'].append(r(g(e, 'ttft_ms', 'mean') / 1e3 if e else None))
            row['ttftP90'].append(r(g(e, 'ttft_ms', 'p90') / 1e3 if e else None))
            row['itl'].append(r(g(e, 'itl_ms', 'mean')))
            row['pgpu'].append(r(g(w, 'prefill', 'gpu_util', 'mean'), 0))
            row['dkv'].append(r(100 * g(w, 'decode', 'kv_usage', 'mean') if e else None, 0))
            row['pkv'].append(r(100 * g(w, 'prefill', 'kv_usage', 'mean') if e else None, 0))
            row['drun'].append(r(g(w, 'decode', 'running', 'mean')))
            row['cancel'].append(g(e, 'lanes', 'profiling_cancelled'))
            row['errors'].append(g(e, 'lanes', 'profiling_errors'))
            row['xfer'].append(bn['xfer_gib'] if bn else None)
            row['compute'].append(None if (key, lv) == ('m1', 128) else r(g(w, 'prefill_tokens', 'computed_tok_s'), 0))
            row['dkvTok'].append(r(min(g(e, 'startup', 'decode', 'kv_tokens') or [0]) / 1e6, 2) if e else None)
            row['pkvTok'].append(r(min(g(e, 'startup', 'prefill', 'kv_tokens') or [0]) / 1e6, 2) if e else None)
            if e and bn:
                pt = w.get('prefill_tokens', {})
                q = pt.get('queries') or 0
                comp = None if (key, lv) == ('m1', 128) else [
                    r(100 * (pt.get('gpu_hit_ratio') or 0)), r(100 * (pt.get('cpu_hit_ratio') or 0)),
                    r(100 * pt.get('computed', 0) / q if q else 0)]
                cases.append({**bn, 'name': name, 'gpus': gpus, 'color': color, 'comp': comp,
                              'unstable': (key, lv) == ('m1', 128)})
        layouts.append({'key': key, 'name': name, 'gpus': gpus, 'color': color, **row})
    bench = json.loads((data / 'smoke' / 'chunk_bench.json').read_text())
    refs = {n: json.loads((data / f'ref_t0_{n}_8k.json').read_text()) for n in ('tp8', 'pp2')}
    bench_rows = [[f'冷 prefill {int(L) // 1024}K', bench['cold'][L]['median_s'], refs['pp2']['cold'][L]['median_s'],
                   refs['tp8']['cold'][L]['median_s']] for L in ('16384', '65536', '131072')]
    bench_rows.append(['热前缀 64K + 6K', bench['warm_prefix']['median_s'], refs['pp2']['warm_prefix']['median_s'],
                       refs['tp8']['warm_prefix']['median_s']])
    payload = {'levels': LEVELS, 'layouts': layouts, 'cases': cases, 'bench': bench_rows}
    page = TEMPLATE.replace('/*__DATA__*/', 'window.D = ' + json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + ';')
    out.write_text(page, encoding='utf-8')
    print(f'wrote {out} ({len(page) // 1024} KiB)')


TEMPLATE = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<title>AgentX 256K 压测可视化 · DSv4 Pro · 四机博客布局 S1</title>
<style>
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", system-ui, sans-serif;
         background: #f6f7f9; color: #22262e; line-height: 1.55; }
  header { background: #1f2532; color: #eef1f6; padding: 28px 32px 20px; }
  header h1 { margin: 0 0 6px; font-size: 21px; font-weight: 650; }
  header .sub { color: #aab4c5; font-size: 13px; }
  main { max-width: 1280px; margin: 0 auto; padding: 24px 28px 48px; }
  .callout { background: #fff8e6; border: 1px solid #eadfae; border-radius: 10px; padding: 12px 16px; font-size: 13px; margin: 0 0 18px; }
  .callout b { color: #8a6d1a; }
  .callout .pill { display: inline-block; background: #f3e8bd; border-radius: 999px; padding: 0 10px; margin-right: 8px; font-weight: 600; }
  .callout.key { background: #eef6ee; border-color: #c4dfc4; }
  .callout.key .pill { background: #cfe7cf; }
  .callout.key b { color: #2d6a2d; }
  .callout ul { margin: 6px 0 0; padding-left: 20px; } .callout li { margin: 3px 0; }
  h2 { font-size: 17px; margin: 26px 0 4px; }
  h2 small { color: #7a828e; font-weight: 400; font-size: 12.5px; margin-left: 10px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(470px, 1fr)); gap: 18px; }
  .card { background: #fff; border: 1px solid #e4e7ec; border-radius: 12px; padding: 14px 16px 8px; box-shadow: 0 1px 2px rgba(16,24,40,.04); }
  .card h3 { margin: 0 0 2px; font-size: 14.5px; }
  .card .unit { color: #7a828e; font-size: 12px; margin-bottom: 8px; }
  .card svg { width: 100%; height: auto; display: block; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 12px; margin: 2px 0 6px; }
  .legend span { display: inline-flex; align-items: center; gap: 5px; }
  .legend i { width: 11px; height: 11px; border-radius: 3px; display: inline-block; }
  .legend i.line { border-radius: 50%; height: 9px; width: 9px; }
  table { border-collapse: collapse; width: 100%; font-size: 12.8px; background: #fff; }
  th, td { border: 1px solid #e4e7ec; padding: 5px 9px; text-align: right; white-space: nowrap; }
  th { background: #f0f2f6; font-weight: 600; }
  td:first-child, th:first-child { text-align: left; }
  tbody tr:hover { background: #f7f9ff; }
  .best { font-weight: 700; color: #1c7c3c; } .warn { color: #b3541e; }
  footer { color: #8a919d; font-size: 12px; padding: 8px 0 24px; }
  .notes li { font-size: 13px; margin: 4px 0; }
  .bn-note { background: #eef4fb; border-left: 4px solid #1f77b4; padding: 10px 14px; font-size: 13px; border-radius: 0 8px 8px 0; margin-bottom: 14px; }
  .bn-note b.tag { padding: 1px 8px; border-radius: 999px; color: #fff; font-size: 12px; margin: 0 2px; }
  .bn-controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 10px 0; }
  .bn-controls select, .bn-controls button { font: inherit; font-size: 13px; padding: 4px 10px; border: 1px solid #c9cfd9; border-radius: 8px; background: #fff; cursor: pointer; }
  .bn-stats { font-size: 13px; color: #444; margin: 2px 0 8px; }
  #bn-host { position: relative; background: #fff; border: 1px solid #e4e7ec; border-radius: 12px; padding: 8px 10px; }
  #bn-tip { position: absolute; display: none; pointer-events: none; background: rgba(31,37,50,.94); color: #eef1f6; font-size: 12px;
            padding: 6px 9px; border-radius: 6px; line-height: 1.45; width: 260px; z-index: 5; }
  #bn-tip i { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }
  table.bn-sum tr { cursor: pointer; } table.bn-sum tr.sel { outline: 2px solid #4e79a7; }
</style></head>
<body>
<header>
  <h1>AgentX 256K 压测可视化 · DeepSeek V4 Pro（b5968e91）+ MooncakeStore · LMSYS H20 博客布局 S1（4 机）</h1>
  <div class="sub">S1：P PP2-TP8（129.209 + 129.234）+ D PP2-TP8（25.81 + 131.87），MoE-TP8 无 EP，分块 4096 · 两档并发 p256 / p512 · 1200 s 发送窗口 + 600 s grace ·
  AIPerf seed 42 · thinking=high · 每档全栈重启 · 参照 10-31 的 M1 / M2（2 机，1800 s 窗口，分块 8192）</div>
</header>
<main>
<div class="callout"><b>口径提示</b><ul>
  <li><span class="pill">窗口</span>S1 的发送窗口为 1200 s，M1 / M2 为 1800 s；“含 grace”的吞吐受窗口长度影响，跨部署对比以<b>窗口内估计</b>和每卡（窗口内）为准。</li>
  <li><span class="pill">M1 p128 †</span>10-31 报告中没有稳定工作点（stall valve 反复释放），只作参照；它的前缀计数失真，不画入 prompt 构成。</li>
  <li><span class="pill">p512</span>1 条错误：grace 期内代理从 D 流式读取时连接被对端重置（<code>httpx.ReadError</code>），D 端无对应报错。</li>
  <li><span class="pill">判读</span>本轮采样器没有逐秒的“P 已完成 prefill、在等 D 显存”计数，D 受限用 D 抢占、P 因 D 反压停摆、或“D KV ≥ 90% 且有未接纳请求”近似（见瓶颈分析说明）。</li>
</ul></div>
<div class="callout key"><b>核心结论</b><ul>
  <li><span class="pill">瓶颈</span>S1 两档 98–99% 的时间都是 <b>P 受限</b>：P GPU 96%、running ≈ 1.8、门外排队 120（p256）/ 351（p512）；D 受限 0%，D KV 均值只有 18% / 12%。</li>
  <li><span class="pill">吞吐</span>p256 窗口内 734 tok/s，是 M2 p128（16 卡，456）的 1.61 倍，但每卡 22.95 vs 28.52 tok/s，低 20%；16 卡 P 的新计算速率只是 8 卡 P 的 1.42 倍。</li>
  <li><span class="pill">p512</span>加并发不再加吞吐：窗口内 607 tok/s（−17%），TTFT 均值 164 → 435 s，grace 末取消 184 条；P 排队在 20 分钟内一直没消化。</li>
  <li><span class="pill">容量 / 延迟</span>P、D 每实例约 1,080 / 1,040 万 token（M2 的 5–6 倍），0 抢占；D 负载轻，ITL 42–49 ms，优于 M2 的 69–80 ms。</li>
  <li><span class="pill">建议</span>该负载 P 受限，32 卡应偏向 P（如 2P1D 或 D 缩为单机）；其次做 P 的分块 8192 / MoE-EP8 A/B；S2（DP16-EP16 D）预计吞吐差别会被 P 饱和压平。</li>
</ul></div>

<h2>趋势图 <small>x 轴为并发档位（lane 数）；S1 只有 p256 / p512，M1 / M2 只有 p64 / p128</small></h2>
<div id="legend-line"></div>
<div class="grid" id="line-charts"></div>

<h2>窗口合计与分解</h2>
<div class="grid" id="bar-charts"></div>

<h2 id="bn">瓶颈分析 <small>谁在限流：时间线与热图（5 s 采样分箱，覆盖发送窗口；S1 两档 + M1 / M2 各两档）</small></h2>
<div class="bn-note">怎么读。时间线面板共享时间轴（悬停显示读数）；顶部色带是每 10 秒的瓶颈判定，规则只看“谁被挡住”，不看占用率：
  D 发生抢占，或格内过半时间 P 因 D 反压停摆（P 有排队、没有在运行或从 store 加载的请求、却还占着显存），或 D KV ≥ 90% 且 D 门外有未接纳请求 →
  <b class="tag" style="background:#4e79a7">D</b>；P 排队 ≥ 1 且 P GPU ≥ 85%（P 在算、算不过来）→ <b class="tag" style="background:#e15759">P</b>；
  两者同时 → <b class="tag" style="background:#b07aa1">P、D</b>；否则 <b class="tag" style="background:#9aa3ae">负载节奏</b>。
  D 侧两个等待队列：capacity = 还没被 D 接纳的请求（代理把请求同时发给 P 和 D，其中多数 prefill 还在 P 排队，单独不能证明 D 显存是瓶颈）；
  deferred = 已被 D 接纳并预留 KV、在等 P 把 KV 推过来。<code>nvidia-smi</code> 的 GPU% 只表示有 kernel 在跑，D 的 100% 不代表算力饱和。</div>
<div class="bn-controls"><span>档位</span><select id="bn-sel"></select>
  <button id="bn-prev">◀ 上一档</button><button id="bn-next">下一档 ▶</button></div>
<div class="bn-stats" id="bn-stats"></div>
<div id="bn-host"><div id="bn-svg"></div><div id="bn-legend"></div><div id="bn-tip"></div></div>
<div class="grid" style="margin-top:18px">
  <div class="card"><h3>瓶颈占比汇总</h3><div class="unit">10 秒一格取主导项（D 优先）；点击行切换上方时间线</div><div id="bn-sum"></div></div>
  <div class="card"><h3>P 空转占比</h3><div class="unit">窗口内 P-秒占比：因 D 反压停摆 / 等 store 加载（P 无运行请求、deferred &gt; 0）</div><div id="bn-idle"></div></div>
</div>
<div class="card" style="margin-top:18px"><h3>瓶颈热图</h3><div class="unit">每格 2 分钟取主导项；S1 窗口只有 20 分钟</div><div id="bn-heat"></div></div>

<div id="tables"></div>
<footer>数据来源：129.209 <code>runs4n/blog_1101/formal</code>（S1）、<code>runs3m/fix_yi_tp8_1031_1900</code>（M1）、25.81 <code>runs3m/fix_bing_pp2_1031_1900</code>（M2）；
时间线由 <code>extract_bn.py</code> 从 1 Hz 采样提取，汇总来自 <code>analyze.py</code> / <code>store_report.py</code>。详细分析见 <code>report_agentx_blog_4node.html</code>。生成时间：2026-11-01。</footer>
</main>
<script>
/*__DATA__*/
'use strict';
const LEVELS = D.levels, LAYOUTS = D.layouts, CASES = D.cases;
const NS = 'http://www.w3.org/2000/svg';
function S(tag, attrs, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
function fmt(v, d) { return v == null ? '—' : Number(v).toFixed(d == null ? 1 : d); }
function legendRow(names, colors, shape) {
  const div = document.createElement('div'); div.className = 'legend';
  names.forEach((n, i) => { const s = document.createElement('span'); const i2 = document.createElement('i'); i2.className = shape || 'line';
    i2.style.background = colors[i]; s.appendChild(i2); s.appendChild(document.createTextNode(n)); div.appendChild(s); });
  return div;
}
function niceTicks(min, max, log) {
  if (!log) { const span = max - min || 1, step0 = span / 4, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= 5) || span / 4;
    const t = []; for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) t.push(v); return t; }
  const t = [], lo = Math.floor(Math.log10(min)), hi = Math.ceil(Math.log10(max));
  for (let e = lo; e <= hi; e++) for (const m of [1, 2, 5]) { const v = m * Math.pow(10, e); if (v >= min * 0.999 && v <= max * 1.001) t.push(v); }
  return t.length ? t : [min, max];
}
function lineChart(spec) {
  const W = 560, H = 296, L = 54, R = 14, T = 12, B = 26;
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  const vals = spec.series.flatMap(s => s.v.concat(s.v2 || []).filter(v => v != null));
  let min = spec.yMin != null ? spec.yMin : Math.min(...vals), max = spec.yMax != null ? spec.yMax : Math.max(...vals);
  if (!spec.log && spec.zeroBase !== false) min = Math.min(min, 0);
  if (spec.log) { min = Math.max(min, 1); max = max * 1.15; } else { max = max + (max - min) * 0.08 || max * 1.1; }
  const y = v => { if (spec.log) { const a = Math.log10(Math.max(v, min)), b = Math.log10(min), c = Math.log10(max); return T + (1 - (a - b) / (c - b)) * (H - T - B); }
    return T + (1 - (v - min) / (max - min)) * (H - T - B); };
  const x = i => L + i * (W - L - R) / (LEVELS.length - 1);
  for (const t of niceTicks(min, max, spec.log)) {
    S('line', { x1: L, x2: W - R, y1: y(t), y2: y(t), stroke: '#eceff4' }, svg);
    S('text', { x: L - 6, y: y(t) + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: '#8a919d' }, svg).textContent = spec.tickFmt ? spec.tickFmt(t) : (t >= 1000 ? (t / 1000) + 'k' : +t.toFixed(2));
  }
  LEVELS.forEach((lv, i) => { if (i > 0) S('line', { x1: x(i), x2: x(i), y1: T, y2: H - B, stroke: '#f3f4f7' }, svg);
    S('text', { x: x(i), y: H - 8, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#5b6472' }, svg).textContent = 'p' + lv; });
  S('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9cfd9' }, svg);
  S('line', { x1: L, x2: L, y1: T, y2: H - B, stroke: '#c9cfd9' }, svg);
  for (const s of spec.series) {
    for (const [vv, dashed] of [[s.v, false], [s.v2, true]]) {
      if (!vv) continue;
      const pts = vv.map((v, i) => v == null ? null : [x(i), y(v)]);
      S('polyline', { points: pts.filter(Boolean).map(p => p.join(',')).join(' '), fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-dasharray': dashed ? '5 4' : 'none' }, svg);
      pts.forEach((p, i) => { if (!p) return;
        const c = S('circle', { cx: p[0], cy: p[1], r: 3.4, fill: dashed ? '#fff' : s.color, stroke: s.color, 'stroke-width': 1.4 }, svg);
        S('title', {}, c).textContent = `${s.name} · p${LEVELS[i]}${dashed ? '（p90）' : ''}：${(spec.tipFmt || (v => fmt(v, 1)))(vv[i])}`; });
    }
  }
  return svg;
}
function barChart(spec) {
  const groups = spec.groups, W = 560, H = 296, L = 54, R = 10, T = 12, B = 26;
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  const max = Math.max(1, ...spec.series.flatMap(s => s.v.filter(v => v != null))) * 1.12;
  const gw = (W - L - R) / groups.length, bw = Math.min(26, (gw - 14) / spec.series.length);
  for (const t of niceTicks(0, max)) { const yy = T + (1 - t / max) * (H - T - B);
    S('line', { x1: L, x2: W - R, y1: yy, y2: yy, stroke: '#eceff4' }, svg);
    S('text', { x: L - 6, y: yy + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: '#8a919d' }, svg).textContent = t >= 1000 ? (t / 1000) + 'k' : +t.toFixed(1); }
  groups.forEach((gname, li) => { const gx = L + li * gw;
    S('text', { x: gx + gw / 2, y: H - 8, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#5b6472' }, svg).textContent = gname;
    const present = spec.series.filter(s => s.v[li] != null), n = present.length;
    present.forEach((s, si) => { const v = s.v[li], h = v / max * (H - T - B), bx = gx + gw / 2 - (n * bw + (n - 1) * 2) / 2 + si * (bw + 2);
      const rr = S('rect', { x: bx, y: H - B - h, width: bw, height: Math.max(h, v > 0 ? 1 : 0), fill: s.color, rx: 2 }, svg);
      S('title', {}, rr).textContent = `${s.name} · ${gname}：${spec.tipFmt(v, s, li)}`;
      S('text', { x: bx + bw / 2, y: H - B - h - 3, 'text-anchor': 'middle', 'font-size': 9, fill: '#5b6472' }, svg).textContent = spec.label ? spec.label(v) : ''; }); });
  S('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9cfd9' }, svg);
  return svg;
}
function stackChart(spec) {
  const groups = spec.groups, n = groups.length, W = 560, H = 296, L = 54, R = 10, T = 12, B = 34;
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  const totals = groups.map((_, gi) => spec.segs.reduce((a, s) => a + (s.v[gi] || 0), 0));
  const max = spec.yMax || Math.max(...totals) * 1.1, gw = (W - L - R) / n;
  for (const t of niceTicks(0, max)) { const yy = T + (1 - t / max) * (H - T - B);
    S('line', { x1: L, x2: W - R, y1: yy, y2: yy, stroke: '#eceff4' }, svg);
    S('text', { x: L - 6, y: yy + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: '#8a919d' }, svg).textContent = spec.yUnit === '%' ? t + '%' : (t >= 1000 ? (t / 1000) + 'k' : +t.toFixed(1)); }
  groups.forEach((gname, gi) => { let acc = 0; const gx = L + gi * gw + gw * 0.18, bw = gw * 0.64;
    for (const s of spec.segs) { const v = s.v[gi] || 0, h = v / max * (H - T - B);
      const rr = S('rect', { x: gx, y: H - B - acc - h, width: bw, height: Math.max(h, 0.5), fill: s.color, stroke: '#fff', 'stroke-width': 0.6 }, svg);
      S('title', {}, rr).textContent = `${s.name} · ${gname.replace('|', ' ')}：${spec.tipFmt(v)}`; acc += h; }
    const lb = S('text', { x: gx + bw / 2, y: H - 20, 'text-anchor': 'middle', 'font-size': 9.5, fill: '#5b6472' }, svg);
    gname.split('|').forEach((p, pi) => S('tspan', { x: gx + bw / 2, dy: pi ? 11 : 0 }, lb).textContent = p); });
  S('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9cfd9' }, svg);
  return svg;
}
function tsChart(spec) {
  const W = 560, H = 296, L = 54, R = 14, T = 12, B = 26, n = spec.labels.length;
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  const max = Math.max(...spec.series.flatMap(s => s.v.filter(v => v != null))) * 1.1;
  const y = v => T + (1 - v / max) * (H - T - B), x = i => L + i * (W - L - R) / (n - 1);
  for (const t of niceTicks(0, max)) { S('line', { x1: L, x2: W - R, y1: y(t), y2: y(t), stroke: '#eceff4' }, svg);
    S('text', { x: L - 6, y: y(t) + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: '#8a919d' }, svg).textContent = +t.toFixed(0); }
  spec.labels.forEach((gname, i) => S('text', { x: x(i), y: H - 8, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#5b6472' }, svg).textContent = gname);
  S('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9cfd9' }, svg);
  S('line', { x1: L, x2: L, y1: T, y2: H - B, stroke: '#c9cfd9' }, svg);
  for (const s of spec.series) { const pts = s.v.map((v, i) => v == null ? null : [x(i), y(v)]).filter(Boolean);
    S('polyline', { points: pts.map(p => p.join(',')).join(' '), fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-dasharray': s.dashed ? '5 4' : 'none' }, svg);
    s.v.forEach((v, i) => { if (v == null) return; const c = S('circle', { cx: x(i), cy: y(v), r: 3.4, fill: s.color, stroke: '#fff', 'stroke-width': 1.2 }, svg);
      S('title', {}, c).textContent = `${s.name} · ${spec.labels[i]} 分钟：${v} tok/s`; }); }
  return svg;
}
function card(title, unit, node, legend) {
  const d = document.createElement('div'); d.className = 'card';
  const h = document.createElement('h3'); h.textContent = title; d.appendChild(h);
  const u = document.createElement('div'); u.className = 'unit'; u.textContent = unit; d.appendChild(u);
  if (legend) d.appendChild(legend); d.appendChild(node); return d;
}
// ---- trends ----
const lineHost = document.getElementById('line-charts');
const lc = (key, extra) => lineChart({ series: LAYOUTS.map(l => ({ name: l.name, color: l.color, v: l[key], v2: extra && extra.dashed ? l[extra.dashed] : undefined })), ...extra });
lineHost.appendChild(card('输出吞吐：窗口内估计（实线）/ 含 grace（虚线）', 'tok/s，越高越好', lc('win', { dashed: 'thr' })));
lineHost.appendChild(card('每卡输出吞吐（窗口内估计）', 'tok/s/GPU（S1 32 卡，M1 / M2 16 卡）', lc('perGpu')));
lineHost.appendChild(card('TTFT 均值（实线）/ p90（虚线）', '秒，对数刻度，越低越好', lc('ttft', { dashed: 'ttftP90', log: true, yMin: 5, tickFmt: t => t + ' s' })));
lineHost.appendChild(card('ITL 均值', '毫秒，越低越好；M1 p128 † 无稳定工作点', lc('itl')));
lineHost.appendChild(card('P GPU 利用率均值', '%（发送窗口；P 两阶段全部卡的均值）', lineChart({ series: LAYOUTS.map(l => ({ name: l.name, color: l.color, v: l.pgpu })), yMax: 100, tickFmt: t => t + '%',
  tipFmt: v => fmt(v, 0) + '%' })));
lineHost.appendChild(card('D KV 占用均值（实线）/ P KV 占用均值（虚线）', '%（发送窗口；S1 容量大故占比低）', lc('dkv', { dashed: 'pkv', yMax: 100, tickFmt: t => t + '%' })));
document.getElementById('legend-line').appendChild(legendRow(LAYOUTS.map(l => `${l.name}（${l.gpus} 卡）`), LAYOUTS.map(l => l.color)));
// ---- bars ----
const barHost = document.getElementById('bar-charts');
const lvNames = LEVELS.map(l => 'p' + l);
const bl = () => legendRow(LAYOUTS.map(l => l.name), LAYOUTS.map(l => l.color), 'bar');
barHost.appendChild(card('P 新计算速率', 'tok/s（发送窗口；P 饱和后基本是常数；M1 p128 † 计数失真未画）', barChart({ groups: lvNames, series: LAYOUTS.map(l => ({ name: l.name, color: l.color, v: l.compute })), tipFmt: v => fmt(v, 0) + ' tok/s', label: v => fmt(v, 0) }), bl()));
barHost.appendChild(card('启动 KV 容量（每实例，最小阶段）', '百万 token：P（左组）与 D（右组）', barChart({ groups: ['P 实例', 'D 实例'],
  series: LAYOUTS.map(l => ({ name: l.name, color: l.color, v: [l.pkvTok.find(v => v), l.dkvTok.find(v => v)] })), tipFmt: v => fmt(v, 2) + 'M token', label: v => fmt(v, 2) + 'M' }), bl()));
barHost.appendChild(card('P→D KV 传输总量', 'GiB / 发送窗口（D 端 NIXL 统计；M1、S1 跨机 RDMA，M2 机内）', barChart({ groups: lvNames, series: LAYOUTS.map(l => ({ name: l.name, color: l.color, v: l.xfer })), tipFmt: v => fmt(v, 0) + ' GiB', label: v => fmt(v, 0) }), bl()));
barHost.appendChild(card('grace 结束被取消 / 错误', '条', barChart({ groups: lvNames, series: LAYOUTS.map(l => ({ name: l.name, color: l.color, v: l.cancel })),
  tipFmt: (v, s, li) => `${fmt(v, 0)} 条取消 / ${LAYOUTS.find(l => l.name === s.name).errors[li]} 错误`, label: v => fmt(v, 0) }), bl()));
const latSegs = [{ name: 'TTFT（P 排队 + prefill + 交接）', color: '#4e79a7' }, { name: '解码（首 token → 结束）', color: '#b07aa1' }];
barHost.appendChild(card('每请求时延分解（发送窗口内发出的请求均值）', '秒，堆叠柱：排队随并发快速增长，解码时长 S1 最短', stackChart({ groups: CASES.map(c => `${c.cfg.toUpperCase()}|p${c.level}${c.unstable ? '†' : ''}`),
  segs: [{ ...latSegs[0], v: CASES.map(c => c.lat.ttft_s) }, { ...latSegs[1], v: CASES.map(c => c.lat.decode_s) }], tipFmt: v => fmt(v, 1) + ' s' }), legendRow(latSegs.map(s => s.name), latSegs.map(s => s.color), 'bar')));
const compSegs = [{ name: 'GPU 前缀命中', color: '#59a14f' }, { name: 'store 命中', color: '#4e79a7' }, { name: '需计算', color: '#f28e2b' }];
const compCases = CASES.filter(c => c.comp);
barHost.appendChild(card('P prompt 构成', '%：工作集超过 P 本地缓存后，复用转由 MooncakeStore 提供；需计算比例 5.5–7.8%', stackChart({ groups: compCases.map(c => `${c.cfg.toUpperCase()}|p${c.level}`),
  segs: compSegs.map((s, i) => ({ ...s, v: compCases.map(c => c.comp[i]) })), yUnit: '%', yMax: 100, tipFmt: v => fmt(v, 1) + '%' }), legendRow(compSegs.map(s => s.name), compSegs.map(s => s.color), 'bar')));
const tsCases = CASES.filter(c => c.cfg === 's1' || (c.cfg === 'm2' && c.level === 128));
const nW = Math.max(...tsCases.map(c => c.win5_tok_s.length));
barHost.appendChild(card('分时段窗口输出速度', 'tok/s（每 5 分钟估计）；S1 窗口 20 分钟，M2 30 分钟', tsChart({ labels: Array.from({ length: nW }, (_, i) => `${i * 5}–${i * 5 + 5}`),
  series: tsCases.map(c => ({ name: `${c.cfg.toUpperCase()} p${c.level}`, color: c.cfg === 's1' ? (c.level === 256 ? '#e15759' : '#f28e2b') : '#59a14f', v: Array.from({ length: nW }, (_, i) => c.win5_tok_s[i] ?? null), dashed: c.cfg !== 's1' })) }),
  legendRow(tsCases.map(c => `${c.cfg.toUpperCase()} p${c.level}`), tsCases.map(c => c.cfg === 's1' ? (c.level === 256 ? '#e15759' : '#f28e2b') : '#59a14f'))));
// ---- bottleneck timeline ----
const CCLR = ['#e15759', '#4e79a7', '#b07aa1', '#9aa3ae'], CNAME = ['P', 'D', 'P、D', '负载节奏'];
const PANELS = [
  { title: 'P 侧（请求数 / GPU %）', keys: [['p_run', 'P 运行', '#1f77b4'], ['p_wait', 'P 排队', '#d62728'], ['p_def', 'P 等 store（deferred）', '#9467bd']], right: ['p_gpu', 'P GPU %', '#2ca02c'] },
  { title: 'D 侧（请求数 / GPU %）', keys: [['d_run', 'D 运行', '#1f77b4'], ['d_cap', 'D capacity（未被 D 接纳）', '#d62728'], ['d_def', 'D 等 KV（deferred）', '#ff7f0e']], right: ['d_gpu', 'D GPU %', '#2ca02c'] },
  { title: 'KV 占用 %', keys: [['d_kv', 'D KV', '#1f77b4'], ['p_kv', 'P KV', '#2ca02c']], pct: true },
  { title: '输出速度（tok/s）与 P 空转（台）', keys: [['out_tok_s', '输出 tok/s', '#e15759']], right: ['p_stall_d', 'P 因 D 反压停摆', '#1f77b4'], right2: ['p_store_idle', 'P 等 store 空转', '#9467bd'] },
];
const sel = document.getElementById('bn-sel');
CASES.forEach((c, i) => { const o = document.createElement('option'); o.value = i; o.textContent = `${c.name}（${c.gpus} 卡）· p${c.level}${c.unstable ? ' †' : ''}`; sel.appendChild(o); });
let ci = 0;
function draw() {
  const c = CASES[ci], host = document.getElementById('bn-svg'); host.innerHTML = '';
  const W = 1200, L = 56, R = 56, BH = 18, PH = 130, GAP = 26, T = 8;
  const H = T + BH + 10 + PANELS.length * (PH + GAP) + 10;
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` }, host); svg.style.width = '100%'; svg.style.display = 'block';
  const n = c.series.p_run.length, tmax = c.window_min, x = m => L + m / tmax * (W - L - R);
  c.bands.forEach(([a, b, code]) => { const rr = S('rect', { x: x(a), y: T, width: Math.max(0.5, x(b) - x(a)), height: BH, fill: CCLR[code] }, svg);
    S('title', {}, rr).textContent = `${a.toFixed(1)}–${b.toFixed(1)} 分钟：${CNAME[code]} 受限`; });
  S('text', { x: L - 6, y: T + 13, 'text-anchor': 'end', 'font-size': 11, fill: '#5b6472' }, svg).textContent = '判定';
  const tAt = i => (i + 0.5) * c.bin_s / 60;
  const panels = [];
  PANELS.forEach((p, pi) => {
    const y0 = T + BH + 10 + pi * (PH + GAP) + 14, y1 = y0 + PH - 14;
    S('text', { x: L, y: y0 - 4, 'font-size': 11.5, 'font-weight': 600, fill: '#22262e' }, svg).textContent = p.title;
    const vals = p.keys.flatMap(k => c.series[k[0]].filter(v => v != null));
    const lmax = p.pct ? 100 : Math.max(1, ...vals) * 1.1, ly = v => y1 - v / lmax * (y1 - y0);
    for (const t of niceTicks(0, lmax)) { S('line', { x1: L, x2: W - R, y1: ly(t), y2: ly(t), stroke: '#eceff4' }, svg);
      S('text', { x: L - 5, y: ly(t) + 3.5, 'text-anchor': 'end', 'font-size': 9.5, fill: '#8a919d' }, svg).textContent = t >= 1000 ? (t / 1000) + 'k' : +t.toFixed(1); }
    S('line', { x1: L, x2: W - R, y1: y1, y2: y1, stroke: '#c9cfd9' }, svg);
    for (const [k, , color] of p.keys) { const pts = c.series[k].map((v, i) => v == null ? null : `${x(tAt(i)).toFixed(1)},${ly(v).toFixed(1)}`).filter(Boolean);
      S('polyline', { points: pts.join(' '), fill: 'none', stroke: color, 'stroke-width': 1.4 }, svg); }
    const rights = [p.right, p.right2].filter(Boolean);
    let ry = null;
    if (rights.length) { const rmax = p.right[0].endsWith('gpu') ? 100 : Math.max(1, ...rights.flatMap(rk => c.series[rk[0]].filter(v => v != null))) * 1.1;
      ry = v => y1 - v / rmax * (y1 - y0);
      [0, rmax / 2, rmax].forEach(t => S('text', { x: W - R + 5, y: ry(t) + 3.5, 'font-size': 9.5, fill: p.right[2] }, svg).textContent = +t.toFixed(1));
      for (const [k, , color] of rights) { const pts = c.series[k].map((v, i) => v == null ? null : `${x(tAt(i)).toFixed(1)},${ry(v).toFixed(1)}`).filter(Boolean);
        S('polyline', { points: pts.join(' '), fill: 'none', stroke: color, 'stroke-width': 1.2, 'stroke-dasharray': '4 3' }, svg); } }
    panels.push({ p, y0, y1 });
  });
  for (let m = 0; m <= tmax + 1e-6; m += 2) S('text', { x: x(m), y: H - 6, 'text-anchor': 'middle', 'font-size': 10, fill: '#5b6472' }, svg).textContent = m + '′';
  (c.preempt_t || []).forEach(m => S('line', { x1: x(m), x2: x(m), y1: T + BH + 10, y2: H - 18, stroke: '#4e79a7', 'stroke-width': 1, 'stroke-dasharray': '2 3', opacity: 0.6 }, svg));
  const cursor = S('line', { x1: 0, x2: 0, y1: T, y2: H - 18, stroke: '#22262e', 'stroke-width': 0.8, opacity: 0 }, svg);
  const tip = document.getElementById('bn-tip'), hostEl = document.getElementById('bn-host');
  svg.addEventListener('mousemove', e => {
    const rect = svg.getBoundingClientRect(), sx = (e.clientX - rect.left) / rect.width * W;
    if (sx < L || sx > W - R) { tip.style.display = 'none'; cursor.setAttribute('opacity', 0); return; }
    const m = (sx - L) / (W - L - R) * tmax, i = Math.min(n - 1, Math.max(0, Math.floor(m * 60 / c.bin_s)));
    cursor.setAttribute('x1', sx); cursor.setAttribute('x2', sx); cursor.setAttribute('opacity', 0.5);
    const band = c.bands.find(b => m >= b[0] && m < b[1]);
    let rows = `<b>${Math.floor(m)}:${String(Math.round(m * 60) % 60).padStart(2, '0')}</b>${band ? ' · ' + CNAME[band[2]] + ' 受限' : ''}<br>`;
    for (const { p } of panels) for (const [k, name, color] of p.keys.concat([p.right, p.right2].filter(Boolean)))
      rows += `<i style="background:${color}"></i>${name}：${fmt(c.series[k][i], k.endsWith('gpu') || k.endsWith('kv') ? 0 : 1)}<br>`;
    tip.innerHTML = rows; tip.style.display = 'block';
    const hr = hostEl.getBoundingClientRect(); let tx = e.clientX - hr.left + 14; if (tx > hr.width - 270) tx = e.clientX - hr.left - 274;
    tip.style.left = tx + 'px'; tip.style.top = (e.clientY - hr.top + 10) + 'px';
  });
  svg.addEventListener('mouseleave', () => { tip.style.display = 'none'; cursor.setAttribute('opacity', 0); });
  const lg = document.getElementById('bn-stats');
  const mean = k => { const v = c.series[k].filter(x => x != null); return v.reduce((a, b) => a + b, 0) / v.length; };
  lg.innerHTML = `<b>${c.name} · p${c.level}</b>：P ${Math.round(c.share.p)}% · D ${Math.round(c.share.d)}% · P、D ${Math.round(c.share.both)}% · 节奏 ${Math.round(c.share.pace)}%　｜　
    窗口均值 P 运行 ${fmt(mean('p_run'))} / 排队 ${fmt(mean('p_wait'), 0)} / GPU ${fmt(mean('p_gpu'), 0)}%；D 运行 ${fmt(mean('d_run'))} / KV ${fmt(mean('d_kv'), 0)}%；抢占 ${(c.preempt_t || []).length} 次。`;
  document.querySelectorAll('table.bn-sum tbody tr').forEach((tr, i) => tr.classList.toggle('sel', i === ci));
}
(function () { const all = PANELS.flatMap(p => p.keys.concat([p.right, p.right2].filter(Boolean)));
  const lg = legendRow(all.map(k => k[1]), all.map(k => k[2])); const sp = document.createElement('span'); sp.textContent = '· 实线左轴，虚线右轴；蓝色竖虚线 = 抢占'; lg.appendChild(sp);
  document.getElementById('bn-legend').appendChild(lg); })();
sel.onchange = () => { ci = +sel.value; draw(); };
document.getElementById('bn-prev').onclick = () => { ci = (ci + CASES.length - 1) % CASES.length; sel.value = ci; draw(); };
document.getElementById('bn-next').onclick = () => { ci = (ci + 1) % CASES.length; sel.value = ci; draw(); };
// summary table
(function () {
  const t = document.createElement('table'); t.className = 'bn-sum';
  t.innerHTML = '<thead><tr><th>配置</th><th>并发</th><th>P %</th><th>D %</th><th>P、D %</th><th>节奏 %</th></tr></thead>';
  const tb = document.createElement('tbody'); t.appendChild(tb);
  CASES.forEach((c, i) => { const tr = document.createElement('tr');
    tr.innerHTML = `<td>${c.name}（${c.gpus} 卡）</td><td>p${c.level}${c.unstable ? ' †' : ''}</td>` + [c.share.p, c.share.d, c.share.both, c.share.pace].map((v, k) =>
      `<td style="${v > 0 ? `background:${CCLR[k]}22;color:${CCLR[k]};font-weight:${v >= 50 ? 700 : 400}` : ''}">${Math.round(v)}%</td>`).join('');
    tr.onclick = () => { ci = i; sel.value = i; draw(); document.getElementById('bn-host').scrollIntoView({ behavior: 'smooth', block: 'center' }); };
    tb.appendChild(tr); });
  document.getElementById('bn-sum').appendChild(t);
  const idle = document.createElement('table');
  idle.innerHTML = '<thead><tr><th>配置</th><th>并发</th><th>因 D 反压停摆</th><th>等 store 空转</th></tr></thead>';
  const ib = document.createElement('tbody'); idle.appendChild(ib);
  const m = (c, k) => 100 * c.series[k].reduce((a, b) => a + (b || 0), 0) / c.series[k].length;
  CASES.forEach(c => { const tr = document.createElement('tr');
    tr.innerHTML = `<td>${c.name}</td><td>p${c.level}${c.unstable ? ' †' : ''}</td><td>${fmt(m(c, 'p_stall_d'), 1)}%</td><td>${fmt(m(c, 'p_store_idle'), 1)}%</td>`; ib.appendChild(tr); });
  document.getElementById('bn-idle').appendChild(idle);
  const note = document.createElement('div'); note.className = 'unit'; note.style.marginTop = '6px';
  note.textContent = '只有 M1 p128 † 的 P 有大量空转（停摆与等 store，对应 stall valve 反复释放与重查前缀）；S1、M2 与 M1 p64 的 P 几乎不空转。M1 p64 的 D 受限体现为 D KV 打满、请求进不了 D，而不是 P 停摆。';
  document.getElementById('bn-idle').appendChild(note);
})();
// heatmap
(function () {
  const host = document.getElementById('bn-heat'), cols = 15, HW = 1200, HL = 230, CW = (HW - HL - 8) / cols, RH = 26, HT = 16;
  const svg = S('svg', { viewBox: `0 0 ${HW} ${HT + CASES.length * RH + 24}` }, host); svg.style.width = '100%'; svg.style.display = 'block';
  for (let i = 0; i < cols; i++) S('text', { x: HL + i * CW + CW / 2, y: 11, 'text-anchor': 'middle', 'font-size': 9.5, fill: '#8a919d' }, svg).textContent = (i * 2) + '′';
  CASES.forEach((c, ri) => {
    S('text', { x: HL - 8, y: HT + ri * RH + 17, 'text-anchor': 'end', 'font-size': 11.5, fill: '#22262e' }, svg).textContent = `${c.name} · p${c.level}${c.unstable ? ' †' : ''}`;
    for (let i = 0; i < cols; i++) {
      const a = i * 2, b = a + 2;
      if (a >= c.window_min - 1e-6) { S('rect', { x: HL + i * CW + 1, y: HT + ri * RH + 2, width: CW - 2, height: RH - 4, fill: '#f3f4f7', rx: 3 }, svg); continue; }
      const cnt = [0, 0, 0, 0];
      c.bands.forEach(([s0, s1, code]) => { const ov = Math.min(b, s1) - Math.max(a, s0); if (ov > 0) cnt[code] += ov; });
      const tot = cnt.reduce((p, q) => p + q, 0) || 1;
      const dom = cnt[1] + cnt[2] > 0 && (cnt[1] + cnt[2]) / tot >= 0.5 ? (cnt[2] >= cnt[1] ? 2 : 1) : cnt.indexOf(Math.max(...cnt));
      const rr = S('rect', { x: HL + i * CW + 1, y: HT + ri * RH + 2, width: CW - 2, height: RH - 4, fill: CCLR[dom], rx: 3, opacity: 0.35 + 0.65 * cnt[dom] / tot }, svg);
      S('title', {}, rr).textContent = `${c.name} p${c.level} · ${a}–${b} 分钟：` + cnt.map((v, k) => `${CNAME[k]} ${Math.round(100 * v / tot)}%`).join(' · ');
    }
  });
  const lg = legendRow(CNAME.map(n => n + ' 受限'), CCLR, 'bar'); host.appendChild(lg);
})();
draw();
// ---- tables ----
const tables = document.getElementById('tables');
function mkTable(head, rows) {
  const t = document.createElement('table'); const tr = t.createTHead().insertRow();
  head.forEach(h => { const th = document.createElement('th'); th.textContent = h; tr.appendChild(th); });
  const tb = t.createTBody(); rows.forEach(r => { const row = tb.insertRow(); r.forEach(c => { const td = row.insertCell(); if (c && c.__html) td.innerHTML = c.__html; else td.textContent = c; }); });
  return t;
}
const h2 = txt => { const h = document.createElement('h2'); h.textContent = txt; tables.appendChild(h); };
h2('输出吞吐 tok/s：窗口内估计 / 含 grace');
tables.appendChild(mkTable(['部署', ...LEVELS.map(l => 'p' + l)], LAYOUTS.map(l => [`${l.name}（${l.gpus} 卡）`, ...l.win.map((v, i) => {
  if (v == null) return '—'; const best = v === Math.max(...LAYOUTS.map(x => x.win[i] || 0));
  return { __html: `${best ? `<span class="best">${fmt(v)}</span>` : fmt(v)} / ${fmt(l.thr[i])}${l.key === 'm1' && LEVELS[i] === 128 ? ' <span class="warn">†</span>' : ''}` }; })])));
h2('关键指标（TTFT 均值秒 / ITL 均值毫秒；取消 / 错误；P GPU；D KV；D 运行）');
const rows = [];
LAYOUTS.forEach(l => LEVELS.forEach((lv, i) => { if (l.win[i] == null) return;
  rows.push([`${l.name}`, `p${lv}${l.key === 'm1' && lv === 128 ? ' †' : ''}`, `${fmt(l.ttft[i])} / ${fmt(l.itl[i])}`, `${l.cancel[i]} / ${l.errors[i]}`, `${fmt(l.pgpu[i], 0)}%`, `${fmt(l.dkv[i], 0)}%`, fmt(l.drun[i]),
    fmt(l.compute[i], 0), fmt(l.perGpu[i], 2)]); }));
tables.appendChild(mkTable(['部署', '档位', 'TTFT / ITL', '取消 / 错误', 'P GPU', 'D KV', 'D 运行', 'P 新计算 tok/s', '每卡 tok/s（窗口）'], rows));
h2('单请求 prefill（直发 P，max_tokens=1，中位数秒）');
tables.appendChild(mkTable(['负载', 'S1 P：PP2-TP8，分块 4096', 'M2 P：PP2×TP4，分块 8192', 'M1 P：TP8，分块 8192'], D.bench.map(r => [r[0], fmt(r[1], 2), fmt(r[2], 2), fmt(r[3], 2)])));
const notes = document.createElement('ul'); notes.className = 'notes';
notes.innerHTML = '<li>† M1 p128 在 10-31 报告中没有稳定工作点，只作参照。</li>' +
  '<li>S1 的 P→D 传输量由 D 端 NIXL 统计累计（两个 PP stage、16 个 worker 合计）；M2 的交接在同机内，M1、S1 跨机经 RoCE。</li>' +
  '<li>单请求 prefill 表中 S1 在冒烟时测得（分块 4096），M1 / M2 取 10-31 T0 的 8192 结果。</li>';
tables.appendChild(notes);
</script>
</body></html>
"""

if __name__ == '__main__':
    main()
