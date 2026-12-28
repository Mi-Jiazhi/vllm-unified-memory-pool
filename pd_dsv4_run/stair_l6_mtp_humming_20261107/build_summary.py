#!/usr/bin/env python3
"""Build summary_l6_mtp_humming.html: one self-contained page with every curve
of the 6-layer DSv4 Pro decode staircase (batch 4-256) of this round and of
2026-10-29. Every legend entry toggles its curve; the series panel at the top
toggles a series in every chart.

Usage: build_summary.py
"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIG = HERE / 'orig/agentx_pd_1p1d_stair_dsv4pro_L6gcfreeze16_20261029_1113/dsv4pro_stair_g4/staircase'
# id, staircase dir, name, color, dash, shown by default
CASES = [
    ('orig', ORIG, '10-29 Marlin（V1 runner，原 dashboard）', '#7f7f7f', '6 4', True),
    ('marlin', HERE / 'data/l6_marlin/staircase', 'Marlin', '#1f77b4', '', True),
    ('hum', HERE / 'data/l6_hum_r3/staircase', 'Humming W4A8', '#ff7f0e', '', True),
    ('mtp', HERE / 'data/l6_mtp2_hum/staircase', 'MTP k=2 + Humming', '#2ca02c', '', True),
    ('hum_r1', HERE / 'data/l6_hum.stuck240/staircase', 'Humming 重复①', '#e6a23c', '2 3', False),
    ('hum_r2', HERE / 'data/l6_hum_r2/staircase', 'Humming 重复②', '#a0522d', '2 3', False),
    ('marlin_nofix', HERE / 'data/l6_marlin.nofix/staircase', 'Marlin（无修正⑩⑪）', '#6baed6', '6 3', False),
    ('hum_nofix', HERE / 'data/l6_hum.nofix/staircase', 'Humming（无修正⑩⑪）', '#fdae6b', '6 3', False),
    ('mtp_nofix', HERE / 'data/l6_mtp2_hum.maxtok32k/staircase', 'MTP+Humming（无修正⑩⑪）', '#74c476', '6 3', False),
    ('hum_swab', HERE / 'data/l6_hum_swab_gt64/staircase', 'Humming + swap-AB（修正⑫，M>64）', '#d62728', '', True),
    ('hum_fix13', HERE / 'data/l6_hum_fix13/staircase', 'Humming + 共享专家先汇合（修正⑬）', '#8c564b', '', True),
    ('hum_swab13', HERE / 'data/l6_hum_swab13/staircase', 'Humming + 修正⑫⑬', '#9467bd', '', True),
    ('hum_v3', HERE / 'data/l6_hum_base_v3/staircase', 'Humming 同场基线', '#ff9896', '4 2', False),
    ('hum_swab_all', HERE / 'data/l6_hum_swab_v2/staircase', 'Humming + swap-AB（全表）', '#e377c2', '4 2', False),
    ('mtp_swab', HERE / 'data/l6_mtp2_hum_swab_r1/staircase', 'MTP+Humming + swap-AB（全表）', '#17becf', '', False),
]
BANDS = [(4, 16), (20, 64), (68, 128), (132, 192), (196, 232), (236, 256)]
POINTS = [4, 8, 16, 32, 64, 96, 128, 160, 192, 224, 252, 256]
AL = 2.21


def num(value):
    return round(float(value), 4) if value not in (None, '') else None


def load(path: Path) -> list:
    admit = {}
    for line in (path / 'plateaus.jsonl').open():
        p = json.loads(line)
        if p.get('admitted') is not None and p.get('dispatch') is not None:
            admit[p['requests']] = round(p['admitted'] - p['dispatch'], 3)
    rows = []
    for r in csv.DictReader((path / 'curve.csv').open()):
        bs = int(r['batch'])
        rows.append({'bs': bs, 'tok': num(r['server_tok_s']), 'step': num(r['step_ms_server']),
                     'p50': num(r['itl_ms_p50']), 'p90': num(r['itl_ms_p90']), 'p99': num(r['itl_ms_p99']),
                     'kv': num(r['kv_usage_max']), 'tpc': num(r['tokens_per_chunk']),
                     'ctx': num(r['context_mean']), 'admit': admit.get(bs)})
    return rows


def band(rows, key, lo, hi):
    vals = [r[key] for r in rows if lo <= r['bs'] <= hi and r[key] is not None]
    return sum(vals) / len(vals) if vals else None


def main() -> None:
    data = {cid: load(path) for cid, path, *_ in CASES}
    series = []
    for cid, _, name, color, dash, show in CASES:
        top = max(r['bs'] for r in data[cid])
        series.append({'id': cid, 'name': name + (f'（到 {top}）' if top < 256 else ''), 'color': color,
                       'dash': dash, 'show': show})
    bands = []
    for lo, hi in BANDS:
        t = {cid: band(data[cid], 'tok', lo, hi) for cid in data}
        s = {cid: band(data[cid], 'step', lo, hi) for cid in data}
        bands.append({'band': f'{lo}–{hi}', 'tok': t, 'step': s})
    points = []
    for b in POINTS:
        row = {'bs': b}
        for cid in ('orig', 'marlin', 'hum', 'mtp'):
            r = next((x for x in data[cid] if x['bs'] == b), None)
            row[cid] = {'tok': r['tok'], 'p50': r['p50']} if r else None
        points.append(row)
    payload = json.dumps({'data': data, 'series': series, 'bands': bands, 'points': points, 'al': AL},
                         ensure_ascii=False, separators=(',', ':'))
    html = TEMPLATE.replace('__PAYLOAD__', payload)
    out = HERE / 'summary_l6_mtp_humming.html'
    out.write_text(html, encoding='utf-8')
    print(out, len(html))


TEMPLATE = r'''<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>DSv4 Pro 6 层 decode staircase：Marlin / Humming W4A8 / MTP k=2 + Humming</title>
<style>
:root{--bd:#e2e2e2;--mut:#666;--bg:#f7f8fa}
*{box-sizing:border-box}
body{font-family:-apple-system,'PingFang SC','Microsoft YaHei',sans-serif;margin:0;background:var(--bg);color:#1f2328}
.wrap{max-width:1320px;margin:0 auto;padding:22px 26px 60px}
h1{font-size:22px;margin:0 0 6px} h2{font-size:17px;margin:30px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--bd)}
h3{font-size:14px;margin:14px 0 6px}
p,li{font-size:13.5px;line-height:1.7} .mut{color:var(--mut)} .small{font-size:12.5px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:14px 0}
.kcard{background:#fff;border:1px solid var(--bd);border-radius:10px;padding:12px 14px}
.kcard .v{font-size:24px;font-weight:650;margin:2px 0} .kcard .l{font-size:12.5px;color:var(--mut);line-height:1.5}
.box{background:#fff;border:1px solid var(--bd);border-radius:10px;padding:14px 18px;margin:10px 0}
.panel{position:sticky;top:0;z-index:20;background:rgba(247,248,250,.97);border-bottom:1px solid var(--bd);padding:8px 0 8px;margin:0 0 6px}
.panel .row{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.chip{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--bd);background:#fff;border-radius:16px;padding:3px 10px;font-size:12.5px;cursor:pointer;user-select:none}
.chip.off{opacity:.38;text-decoration:line-through}
.chip svg{flex:none}
.btn{border:1px solid #c9c9c9;background:#fff;border-radius:6px;padding:3px 10px;font-size:12.5px;cursor:pointer}
.btn:hover,.chip:hover{border-color:#999}
select,input[type=number]{font-size:12.5px;padding:2px 4px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.chart{background:#fff;border:1px solid var(--bd);border-radius:10px;padding:10px 12px 8px;position:relative}
.chart .t{font-weight:650;font-size:14px} .chart .sub{font-size:12px;color:var(--mut);margin:2px 0 4px;min-height:16px}
.chart .ctl{font-size:12px;color:#444;display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:4px 0}
.chart .ctl input[type=number]{width:58px}
.legend{display:flex;flex-wrap:wrap;gap:4px 12px;margin:4px 0 2px}
.li{display:inline-flex;align-items:center;gap:5px;font-size:12px;cursor:pointer;user-select:none;padding:1px 2px;border-radius:4px}
.li:hover{background:#f0f0f0} .li.off{opacity:.33;text-decoration:line-through}
.tip{position:absolute;display:none;pointer-events:none;background:rgba(28,28,30,.93);color:#fff;border-radius:7px;padding:7px 10px;font-size:12px;line-height:1.6;z-index:10;white-space:nowrap}
.tip .sw{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px;vertical-align:-1px}
table{border-collapse:collapse;font-size:12.5px;background:#fff}
td,th{border:1px solid var(--bd);padding:4px 9px;text-align:right;white-space:nowrap}
th{background:#f2f3f5;font-weight:600} td:first-child,th:first-child{text-align:left}
.up{color:#1a7f37;font-weight:600} .down{color:#cf222e;font-weight:600}
.tw{overflow-x:auto}
code{background:#f0f1f3;padding:0 4px;border-radius:4px;font-size:12px}
</style>
</head>
<body>
<div class="wrap">
<h1>DSv4 Pro 6 层模型 decode staircase（batch 4→256）：Marlin / Humming W4A8 / MTP k=2 + Humming</h1>
<p class="mut small">1P1D，P、D 各一台 8×H20（TP8/EP8），Mooncake RDMA；模型为 DeepSeek-V4-Pro b5968e91 第 3–8 层；2026-11-07。
与 2026-10-29 的 6 层 staircase 同一驱动与参数。</p>

<div class="cards">
 <div class="kcard"><div class="l">Humming W4A8 相对 Marlin（batch 4–192 分段均值）</div><div class="v up">+13% ~ +24%</div><div class="l">吞吐；大 batch 被下文的加请求卡顿干扰</div></div>
 <div class="kcard"><div class="l">MTP k=2 + Humming 相对单开 Humming，batch 4–16</div><div class="v up">1.13×</div><div class="l">相对 Marlin 1.28×；只有这一段获益</div></div>
 <div class="kcard"><div class="l">MTP k=2 + Humming 相对单开 Humming，batch 20–192</div><div class="v down">0.76× ~ 0.85×</div><div class="l">大 batch 趋近 接受长度÷(k+1)=2.21/3≈0.74×</div></div>
 <div class="kcard"><div class="l">同为 Marlin：本轮（V2 + 修正）相对 10-29（V1）</div><div class="v up">+10% ~ +26%</div><div class="l">batch ≥ 20；6 层每步只有 2.5–17 ms，CPU 开销占比大</div></div>
</div>

<div class="panel">
 <div class="row"><b style="font-size:13px;margin-right:4px">数据系列（作用于所有图）：</b><span id="chips"></span></div>
 <div class="row" style="margin-top:6px">
  <button class="btn" id="allOn">全部显示</button><button class="btn" id="reset">恢复默认</button>
  <span class="small mut" style="margin-left:10px">平滑：</span>
  <select id="smooth"><option value="0">原始数据</option><option value="1">滑动 3 档</option><option value="2">滑动 5 档</option></select>
  <span class="small mut" style="margin-left:10px">单击图下图例只切换该图；双击图例只显示该项（再双击恢复）；鼠标悬停看各曲线在该 batch 的数值。</span>
 </div>
</div>

<h2>1. 曲线</h2>
<div class="grid" id="charts"></div>

<h2>2. 分段均值与倍数</h2>
<p class="small mut">单档测量窗口只有 128 个 token（约 1–3 s），相邻档吞吐有 ±10% 量级的抖动，倍数以分段均值为准。</p>
<div class="tw"><table id="bandTable"></table></div>
<h3>选点：吞吐（tok/s）与 ITL p50（ms/token）</h3>
<div class="tw"><table id="pointTable"></table></div>
<h3>修正 ⑩⑪ 前后（分段吞吐均值，tok/s）</h3>
<div class="tw"><table id="fixTable"></table></div>

<h2>3. 结论</h2>
<div class="box">
<p><b>原理。</b>投机解码每轮对每个请求验证 k+1 个 token，再加上草稿前向与采样的固定开销。显存带宽受限的小 batch 下，一轮验证的代价接近普通一步，
收益接近接受长度；MoE 进入算力受限后，一轮的代价随 token 数线性增长，收益趋近 接受长度 ÷ (k+1)。截断成 6 层的模型里，
每步的固定开销（调度、草稿的整词表 head、拒绝采样）和 MTP 层本身在总计算中的占比被放大约 10 倍（MTP 层约占 1/6，满层约 1/61），
所以 6 层低估小 batch 收益；大 batch 的上限只取决于接受长度与 k，满层同样适用。</p>
<ol>
<li><b>Humming W4A8 相对 Marlin</b>：batch 4–192 吞吐 +13% ~ +24%（三次重复在 ≤192 的分段均值相差 ≤6%）。</li>
<li><b>MTP k=2 + Humming</b>（接受长度 2.21）只在 batch ≤ 16 获益：相对 Humming 1.13×、相对 Marlin 1.28×。batch 20 起比单开 Humming 慢（0.76–0.85×），
batch 68–192 不如 Marlin（0.91–0.93×）。一轮验证约是 Humming 一步的 1.6 倍（batch 4）到 2.7 倍（batch 128）；
batch 68–192 的 0.76–0.78× 正好落在 2.21/3 ≈ 0.74 的算力受限上限附近（见“吞吐倍数”图的参考线）。</li>
<li><b>与满层 AgentX 对照</b>：满层 1P1D AgentX（D 在跑 4–9 个）实测 MTP k=2 + Humming 的单用户解码速度是单开 Humming 的 1.85×，6 层同区间约 1.1×——
6 层低估了小 batch 收益；满层从获益转为亏损的 batch 位置需要用 14/30 层再测一次外推。</li>
<li><b>同为 Marlin</b>，本轮（V2 runner + 修正 ①–⑪）比 10-29（V1）在 batch ≥ 20 快 10–26%。</li>
<li><b>修正 ⑩⑪</b>（Marlin 按全局专家数选 block、每 16 步 gc.freeze，均为 10-29 那棵树上的补丁）缺失时，Marlin 在 batch ≥ 128 吞吐低 25–30%、
batch ≥ 224 的 ITL p99 到 280–300 ms（打开“无修正⑩⑪”系列对比）。</li>
</ol>
</div>

<h2>4. 设置</h2>
<div class="box">
<ul>
<li><b>负载</b>：bench_decode_staircase.py（10-29 原驱动，仅多抓 spec-decode 计数器）。每个请求 = 81,920 token 共享前缀 + 128 token 唯一后缀（随机 token），
ignore_eos；每次加 4 个请求，等它们出首 token 后跳过 16 个 token、测 128 个 token；D 无前缀缓存，每个请求的整段 KV 都经 Mooncake 从 P 传来。
max_tokens 65,536（10-29 为 32,768；MTP 下请求生成更快，32,768 会在 batch ~232 时先结束，见“MTP+Humming（无修正）”到 232 为止）。</li>
<li><b>模型</b>：b5968e91 第 3–8 层（<code>hf_overrides</code>：num_hidden_layers 6、num_hash_layers 0、compress_ratios [128,4,128,4,128,4,0]，与 10-29 相同）。
MTP 组另挂 b5968e91 的 MTP 模块（第 6 层，compress_ratio 0 即滑窗，与满层第 61 层一致）。</li>
<li><b>引擎</b>：vLLM cc1d020 + 修正 ①–⑪，Model Runner V2（10-29 为同一上游版本、V1 runner）。D：KV 固定 24 GiB、--max-num-batched-tokens 8192、
max-num-seqs 256、FULL_DECODE_ONLY（不开投机捕获 batch 4…256；MTP 每请求 3 个 token，捕获 12…768 token）。P：eager、显存 0.35、前缀缓存、retention 16384。</li>
<li><b>MTP 的接受率是设定值</b>：6 层模型的隐藏状态与 MTP 训练时不同、prompt 又是随机 token，自然接受率没有意义；用 vLLM 的 synthetic 拒绝采样，
把各位置接受率固定为满层模型 AgentX 实测的 0.80 / 0.41（接受长度 2.21，D 日志实测 2.21）。草稿两次前向与 3 token 验证照常执行，代价是真实的。</li>
<li><b>指标</b>：吞吐 = D 的 generation tokens/s；每 token step = 在跑请求数 ÷ 吞吐；ITL 按 chunk 间隔 ÷ 该 chunk 的 token 数（与 10-29 相同），
所以 MTP 的 ITL p50 是每 token 时间，p90/p99 接近一轮验证时间；“一轮时间” = MTP 每 token step × 2.21。</li>
</ul>
</div>

<h2>5. 口径与局限</h2>
<div class="box">
<ul>
<li><b>加请求卡顿</b>：每秒步数很高的组在 batch 232–256 出现新请求拿不到首 token（驱动 60–135 s 后重发）：Humming 三次都卡（止于 236 / 232 / 252），
Marlin 卡一次（252，71 s 后恢复）；MTP（每秒步数约少一半）与无修正的 Marlin（更慢）没卡。请求已到 D、D 显示 Waiting 0，疑似 V2 + MooncakeConnector
在高步频下新请求的 KV 加载完成迟迟不被处理，未深查。测量在新请求开始出 token 之后进行，但 196 以上的档受干扰，数值偏低、抖动大（见“加请求耗时”图）。</li>
<li><b>batch 68、132（196）的吞吐下降</b>：所有曲线在 batch 跨过 64 的整数倍时每步时间都跳一级（64→68 +0.35–0.62 ms，128→132 约 +0.6 ms）。
D 的 torch trace 显示增量全在稠密 GEMM（DeepGEMM FP8 494→722 µs/步、cuBLASLt 373→522、mHC TF32 68→100，Marlin 64→68），
MoE、稀疏 MLA、indexer 平滑增长：decode 时 GEMM 的 M = batch，M 刚过 64 时内核换成 128 行 tile 或两个 64 行 tile，
受权重带宽限制的 GEMM 有效带宽下降 30–45%。MTP 的草稿前向 M = batch，同样在 68 跳。详见 RESULTS.md。
<b>修正⑫</b>（M &gt; 64 的 FP8 GEMM 换成 FlashInfer/TensorRT-LLM 的 swap-AB kernel，结果与 DeepGEMM 逐位相同）：D 每步 FP8 GEMM 在 batch 68 由 695 降到 578 µs，
但 68–72 只快 1.5%：76–128 的 −5% 主要来自共享专家（aux stream）不再撞上路由专家的 w13。
<b>修正⑬</b>（共享专家在 top-k 之后启动、在路由专家之前汇合）消除这一碰撞：单开 68–72 −4.1%、76–128 −4.0~−4.7%；
⑫⑬ 都开 68–72 −5.8%，64 → 68 的跳由 +0.55 ms 降到 +0.27 ms（见“修正⑫/⑬ 吞吐倍数”图）。</li>
<li>全部档位 P / D 抢占为 0；中断的 Humming 运行由已测档位重算曲线（结尾的抢占计数没读到，所以驱动标为 INVALID）。</li>
<li>每个配置的主曲线各一次；Humming 另有两次重复。</li>
</ul>
<p class="small mut">数据：<code>pd_dsv4_run/stair_l6_mtp_humming_20261107/data/</code>（l6_marlin、l6_hum_r3、l6_mtp2_hum、l6_hum.stuck240、l6_hum_r2、*.nofix、l6_mtp2_hum.maxtok32k）；
10-29：28.12.25.181:/dockerdata/evalscope/agentx_pd_1p1d_stair_dsv4pro_L6gcfreeze16_20261029_1113（拷贝在 orig/）。本页由 build_summary.py 生成。</p>
</div>
</div>

<script>
const P = __PAYLOAD__;
const SER = Object.fromEntries(P.series.map(s => [s.id, s]));
const MAIN = ['orig', 'marlin', 'hum', 'mtp'];
const ALL = P.series.map(s => s.id);
const charts = [];
let smooth = 0;

const pts = (id, key) => (P.data[id] || []).filter(r => r[key] !== null && r[key] !== undefined).map(r => [r.bs, r[key]]);
function ratio(a, b) {
  const m = new Map(P.data[b].map(r => [r.bs, r.tok]));
  return P.data[a].filter(r => m.get(r.bs)).map(r => [r.bs, r.tok / m.get(r.bs)]);
}
const base = (id, key, scale) => ({key: id, base: id, name: SER[id].name, color: SER[id].color, dash: SER[id].dash,
  pts: pts(id, key).map(([x, y]) => [x, scale ? y * scale : y])});

const CFG = [
  {title: '吞吐（D generation tok/s）', unit: 'tok/s', fmt: v => v.toFixed(0), lines: () => ALL.map(id => base(id, 'tok'))},
  {title: 'ITL p50（ms/token）', unit: 'ms', fmt: v => v.toFixed(2), lines: () => ALL.map(id => base(id, 'p50'))},
  {title: 'ITL p90（ms）', unit: 'ms', sub: 'MTP 的 p90/p99 接近一轮验证时间（1-token chunk 的间隔）', fmt: v => v.toFixed(2), lines: () => ALL.map(id => base(id, 'p90'))},
  {title: 'ITL p99（ms）', unit: 'ms', log: true, sub: '无修正的 Marlin 在 batch ≥ 224 到 280–300 ms，默认对数轴', fmt: v => v.toFixed(1), lines: () => ALL.map(id => base(id, 'p99'))},
  {title: '吞吐倍数', unit: '×', fromZero: false, fmt: v => v.toFixed(3) + '×',
   sub: '参考线：1.0 与算力受限上限 2.21/3 ≈ 0.737',
   refs: [{y: 1, label: '1.0'}, {y: P.al / 3, label: '2.21/3'}],
   lines: () => [
     {key: 'r1', name: 'Humming / Marlin', color: '#ff7f0e', pts: ratio('hum', 'marlin')},
     {key: 'r2', name: 'MTP+Humming / Marlin', color: '#2ca02c', pts: ratio('mtp', 'marlin')},
     {key: 'r3', name: 'MTP+Humming / Humming', color: '#9467bd', pts: ratio('mtp', 'hum')},
     {key: 'r4', name: 'Marlin / 10-29 Marlin', color: '#1f77b4', dash: '6 4', pts: ratio('marlin', 'orig')},
     {key: 'r5', name: 'Marlin / Marlin 无修正', color: '#6baed6', dash: '2 3', pts: ratio('marlin', 'marlin_nofix'), off: true},
   ]},
  {title: '修正⑫（swap-AB FP8 GEMM）/ 修正⑬（共享专家先汇合）吞吐倍数', unit: '×', fromZero: false, fmt: v => v.toFixed(3) + '×',
   sub: '同一对机器（25.81 → 128.37），相对同场基线；Humming 三次基线在 batch 20–128 彼此相差 1–3%；同场基线从 176 起加请求卡顿，只画到 172',
   refs: [{y: 1, label: '1.0'}],
   lines: () => [
     {key: 'q0', name: 'Humming+修正⑫⑬ / 同场基线', color: '#9467bd', pts: ratio('hum_swab13', 'hum_v3').filter(([x]) => x <= 172)},
     {key: 'q5', name: 'Humming+修正⑬ / 同场基线', color: '#8c564b', pts: ratio('hum_fix13', 'hum_v3').filter(([x]) => x <= 172)},
     {key: 'q1', name: 'Humming+swap-AB(M>64) / 同场基线', color: '#d62728', pts: ratio('hum_swab', 'hum_v3').filter(([x]) => x <= 172)},
     {key: 'q2', name: 'Humming+swap-AB(M>64) / Humming r3', color: '#ff7f0e', dash: '4 2', pts: ratio('hum_swab', 'hum'), off: true},
     {key: 'q3', name: 'Humming+swap-AB(全表) / Humming r3', color: '#e377c2', dash: '2 3', pts: ratio('hum_swab_all', 'hum'), off: true},
     {key: 'q4', name: 'MTP+Humming+swap-AB(全表) / MTP+Humming', color: '#17becf', pts: ratio('mtp_swab', 'mtp')},
   ]},
  {title: '每步 / 每轮时间（ms）', unit: 'ms', fmt: v => v.toFixed(2),
   sub: 'MTP 一轮 = 每 token step × 2.21；其余为不开投机的一步（在跑数 ÷ 吞吐）',
   lines: () => [
     {key: 's_orig', base: 'orig', name: '10-29 Marlin 一步', color: SER.orig.color, dash: SER.orig.dash, pts: pts('orig', 'step')},
     {key: 's_marlin', base: 'marlin', name: 'Marlin 一步', color: SER.marlin.color, pts: pts('marlin', 'step')},
     {key: 's_hum', base: 'hum', name: 'Humming 一步', color: SER.hum.color, pts: pts('hum', 'step')},
     {key: 's_mtp_round', base: 'mtp', name: 'MTP+Humming 一轮', color: SER.mtp.color, pts: pts('mtp', 'step').map(([x, y]) => [x, y * P.al])},
     {key: 's_mtp_tok', base: 'mtp', name: 'MTP+Humming 每 token', color: SER.mtp.color, dash: '2 3', pts: pts('mtp', 'step')},
   ]},
  {title: '每 token step（ms，在跑数 ÷ 吞吐）', unit: 'ms', fmt: v => v.toFixed(2), lines: () => ALL.map(id => base(id, 'step'))},
  {title: '加请求耗时（s，每档 4 个请求从发出到全部出首 token）', unit: 's', log: true,
   sub: '高于约 5 s 即出现卡顿；默认对数轴', fmt: v => v.toFixed(2), lines: () => ALL.map(id => base(id, 'admit'))},
  {title: 'D KV 使用率（max，%）', unit: '%', fmt: v => v.toFixed(1), lines: () => ALL.map(id => base(id, 'kv', 100))},
  {title: '每 chunk token 数', unit: 'tok', fromZero: true, sub: 'MTP 约 2.25（接受长度 2.21）；不开投机为 1', fmt: v => v.toFixed(2), lines: () => ALL.map(id => base(id, 'tpc'))},
];

function smoothPts(p) {
  if (!smooth) return p;
  return p.map((q, i) => {
    const lo = Math.max(0, i - smooth), hi = Math.min(p.length - 1, i + smooth);
    let s = 0; for (let j = lo; j <= hi; j++) s += p[j][1];
    return [q[0], s / (hi - lo + 1)];
  });
}
function niceTicks(lo, hi, n) {
  const span = hi - lo || 1, raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || 10 * mag;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function logTicks(lo, hi) {
  const out = []; for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
    for (const m of [1, 2, 5]) { const v = m * Math.pow(10, e); if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
  return out;
}
const svgEl = (tag, attrs) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
const swatch = (color, dash) => `<svg width="22" height="10"><line x1="1" y1="5" x2="21" y2="5" stroke="${color}" stroke-width="2.5" ${dash ? `stroke-dasharray="${dash}"` : ''}/></svg>`;

function makeChart(grid, cfg) {
  const lines = cfg.lines().filter(l => l.pts.length);
  const ch = {cfg, lines, hidden: new Set(lines.filter(l => l.off || (l.base && !SER[l.base].show)).map(l => l.key)),
              solo: null, log: !!cfg.log, fromZero: cfg.fromZero !== false && !cfg.log, xr: [4, 256]};
  const card = document.createElement('div'); card.className = 'chart';
  card.innerHTML = `<div class="t">${cfg.title}</div><div class="sub">${cfg.sub || ''}</div>
   <div class="ctl">batch <input type="number" class="x0" value="4" step="4"> – <input type="number" class="x1" value="256" step="4">
   <label><input type="checkbox" class="logy" ${ch.log ? 'checked' : ''}> 对数 Y</label>
   <label><input type="checkbox" class="zero" ${ch.fromZero ? 'checked' : ''}> Y 从 0 开始</label>
   <span class="mut">显示 <span class="cnt"></span></span></div>
   <div class="svgbox"></div><div class="legend"></div><div class="tip"></div>`;
  grid.appendChild(card);
  ch.card = card; ch.box = card.querySelector('.svgbox'); ch.tip = card.querySelector('.tip'); ch.leg = card.querySelector('.legend');
  card.querySelector('.x0').addEventListener('change', e => { ch.xr[0] = +e.target.value; render(ch); });
  card.querySelector('.x1').addEventListener('change', e => { ch.xr[1] = +e.target.value; render(ch); });
  card.querySelector('.logy').addEventListener('change', e => { ch.log = e.target.checked; render(ch); });
  card.querySelector('.zero').addEventListener('change', e => { ch.fromZero = e.target.checked; render(ch); });
  for (const l of lines) {
    const it = document.createElement('span'); it.className = 'li'; it.innerHTML = swatch(l.color, l.dash) + l.name; l.el = it;
    let timer = null;
    it.addEventListener('click', () => { clearTimeout(timer); timer = setTimeout(() => {
      ch.solo = null; ch.hidden.has(l.key) ? ch.hidden.delete(l.key) : ch.hidden.add(l.key); render(ch); }, 220); });
    it.addEventListener('dblclick', () => { clearTimeout(timer);
      if (ch.solo === l.key) { ch.hidden = ch.prevHidden; ch.solo = null; }
      else { if (!ch.solo) ch.prevHidden = new Set(ch.hidden); ch.hidden = new Set(lines.filter(x => x.key !== l.key).map(x => x.key)); ch.solo = l.key; }
      render(ch); });
    ch.leg.appendChild(it);
  }
  charts.push(ch); render(ch);
}

function render(ch) {
  const W = 610, H = 300, ML = 58, MR = 14, MT = 10, MB = 34;
  const [x0, x1] = ch.xr; const cfg = ch.cfg;
  const vis = ch.lines.filter(l => !ch.hidden.has(l.key)).map(l => ({...l, sp: smoothPts(l.pts).filter(p => p[0] >= x0 && p[0] <= x1 && (!ch.log || p[1] > 0))}));
  ch.lines.forEach(l => l.el.classList.toggle('off', ch.hidden.has(l.key)));
  ch.card.querySelector('.cnt').textContent = `${vis.length} / ${ch.lines.length}`;
  ch.box.innerHTML = '';
  const svg = svgEl('svg', {width: W, height: H, viewBox: `0 0 ${W} ${H}`, style: 'max-width:100%;height:auto'});
  ch.box.appendChild(svg);
  const ys = vis.flatMap(l => l.sp.map(p => p[1])).concat((cfg.refs || []).map(r => r.y));
  if (!vis.some(l => l.sp.length)) { svg.appendChild(svgEl('text', {x: W / 2, y: H / 2, 'text-anchor': 'middle', fill: '#999', 'font-size': 13})).textContent = '没有显示的曲线（点击图例打开）'; return; }
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (ch.log) { y0 = Math.max(y0 * 0.85, 1e-3); y1 = y1 * 1.15; }
  else { const pad = (y1 - y0) * 0.06 || Math.abs(y1) * 0.05 || 1; y0 = ch.fromZero ? Math.min(0, y0) : y0 - pad; y1 = y1 + pad; }
  const X = v => ML + (v - x0) / (x1 - x0 || 1) * (W - ML - MR);
  const Y = ch.log ? v => MT + (Math.log10(y1) - Math.log10(v)) / (Math.log10(y1) - Math.log10(y0)) * (H - MT - MB)
                   : v => MT + (y1 - v) / (y1 - y0) * (H - MT - MB);
  const g = svgEl('g', {}); svg.appendChild(g);
  const yt = ch.log ? logTicks(y0, y1) : niceTicks(y0, y1, 6);
  for (const t of yt) {
    g.appendChild(svgEl('line', {x1: ML, x2: W - MR, y1: Y(t), y2: Y(t), stroke: '#eee'}));
    const tx = svgEl('text', {x: ML - 6, y: Y(t) + 4, 'text-anchor': 'end', 'font-size': 11, fill: '#666'});
    tx.textContent = Math.abs(t) >= 1000 ? (t / 1000) + 'k' : +t.toPrecision(4); g.appendChild(tx);
  }
  for (const t of niceTicks(x0, x1, 8)) {
    g.appendChild(svgEl('line', {x1: X(t), x2: X(t), y1: H - MB, y2: H - MB + 4, stroke: '#999'}));
    const tx = svgEl('text', {x: X(t), y: H - MB + 16, 'text-anchor': 'middle', 'font-size': 11, fill: '#666'}); tx.textContent = t; g.appendChild(tx);
  }
  const xl = svgEl('text', {x: (ML + W - MR) / 2, y: H - 4, 'text-anchor': 'middle', 'font-size': 11.5, fill: '#444'}); xl.textContent = 'batch（D 在跑请求数）'; g.appendChild(xl);
  const yl = svgEl('text', {x: 12, y: (MT + H - MB) / 2, 'text-anchor': 'middle', 'font-size': 11.5, fill: '#444', transform: `rotate(-90 12 ${(MT + H - MB) / 2})`}); yl.textContent = cfg.unit; g.appendChild(yl);
  g.appendChild(svgEl('line', {x1: ML, x2: W - MR, y1: H - MB, y2: H - MB, stroke: '#999'}));
  g.appendChild(svgEl('line', {x1: ML, x2: ML, y1: MT, y2: H - MB, stroke: '#999'}));
  for (const r of cfg.refs || []) {
    if (r.y < y0 || r.y > y1) continue;
    g.appendChild(svgEl('line', {x1: ML, x2: W - MR, y1: Y(r.y), y2: Y(r.y), stroke: '#888', 'stroke-dasharray': '3 3'}));
    const t = svgEl('text', {x: W - MR - 2, y: Y(r.y) - 4, 'text-anchor': 'end', 'font-size': 10.5, fill: '#777'}); t.textContent = r.label; g.appendChild(t);
  }
  const clip = svgEl('clipPath', {id: 'c' + charts.indexOf(ch)}); clip.appendChild(svgEl('rect', {x: ML, y: MT, width: W - ML - MR, height: H - MT - MB}));
  svg.appendChild(clip);
  const lg = svgEl('g', {'clip-path': `url(#c${charts.indexOf(ch)})`}); svg.appendChild(lg);
  for (const l of vis) {
    if (!l.sp.length) continue;
    lg.appendChild(svgEl('polyline', {points: l.sp.map(p => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(' '), fill: 'none',
      stroke: l.color, 'stroke-width': 1.8, 'stroke-dasharray': l.dash || '', 'stroke-linejoin': 'round'}));
    if (!l.dash) for (const p of l.sp) lg.appendChild(svgEl('circle', {cx: X(p[0]), cy: Y(p[1]), r: 1.8, fill: l.color}));
  }
  const guide = svgEl('line', {y1: MT, y2: H - MB, stroke: '#bbb', visibility: 'hidden'}); svg.appendChild(guide);
  const dots = svgEl('g', {}); svg.appendChild(dots);
  const ov = svgEl('rect', {x: ML, y: MT, width: W - ML - MR, height: H - MT - MB, fill: 'transparent'}); svg.appendChild(ov);
  const xsAll = [...new Set(vis.flatMap(l => l.sp.map(p => p[0])))].sort((a, b) => a - b);
  ov.addEventListener('mousemove', ev => {
    const rect = svg.getBoundingClientRect(), scale = W / rect.width;
    const mx = (ev.clientX - rect.left) * scale, xv = x0 + (mx - ML) / (W - ML - MR) * (x1 - x0);
    let best = xsAll[0]; for (const x of xsAll) if (Math.abs(x - xv) < Math.abs(best - xv)) best = x;
    guide.setAttribute('x1', X(best)); guide.setAttribute('x2', X(best)); guide.setAttribute('visibility', 'visible');
    dots.innerHTML = '';
    const rows = [];
    for (const l of vis) { const p = l.sp.find(q => q[0] === best); if (!p) continue;
      dots.appendChild(svgEl('circle', {cx: X(p[0]), cy: Y(p[1]), r: 4, fill: '#fff', stroke: l.color, 'stroke-width': 2}));
      rows.push([p[1], `<span class="sw" style="background:${l.color}"></span>${l.name}：<b>${cfg.fmt(p[1])}</b>`]); }
    rows.sort((a, b) => b[0] - a[0]);
    ch.tip.innerHTML = `<b>batch ${best}</b>${smooth ? '（已平滑）' : ''}<br>` + rows.map(r => r[1]).join('<br>');
    ch.tip.style.display = 'block';
    const cr = ch.card.getBoundingClientRect(), left = ev.clientX - cr.left + 14;
    ch.tip.style.left = (left + ch.tip.offsetWidth > cr.width ? left - ch.tip.offsetWidth - 28 : left) + 'px';
    ch.tip.style.top = (ev.clientY - cr.top + 10) + 'px';
  });
  ov.addEventListener('mouseleave', () => { ch.tip.style.display = 'none'; guide.setAttribute('visibility', 'hidden'); dots.innerHTML = ''; });
}

// Series panel: toggles every line of that series (by base id) in all charts.
const state = Object.fromEntries(P.series.map(s => [s.id, s.show]));
function applyState() {
  for (const ch of charts) {
    ch.solo = null;
    for (const l of ch.lines) if (l.base) state[l.base] ? ch.hidden.delete(l.key) : ch.hidden.add(l.key);
    render(ch);
  }
  document.querySelectorAll('.chip').forEach(c => c.classList.toggle('off', !state[c.dataset.id]));
}
const chips = document.getElementById('chips');
for (const s of P.series) {
  const c = document.createElement('span'); c.className = 'chip'; c.dataset.id = s.id; c.innerHTML = swatch(s.color, s.dash) + s.name;
  c.addEventListener('click', () => { state[s.id] = !state[s.id]; applyState(); });
  chips.appendChild(c);
}
document.getElementById('allOn').addEventListener('click', () => { for (const k in state) state[k] = true; applyState(); });
document.getElementById('reset').addEventListener('click', () => {
  for (const s of P.series) state[s.id] = s.show;
  for (const ch of charts) for (const l of ch.lines) if (!l.base) l.off ? ch.hidden.add(l.key) : ch.hidden.delete(l.key);
  applyState(); });
document.getElementById('smooth').addEventListener('change', e => { smooth = +e.target.value; charts.forEach(render); });

const grid = document.getElementById('charts');
CFG.forEach(c => makeChart(grid, c));
applyState();

// Tables.
const f0 = v => v == null ? '—' : Math.round(v).toLocaleString();
const rat = (a, b) => { if (a == null || b == null) return '—'; const r = a / b; return `<span class="${r >= 1.02 ? 'up' : r <= 0.98 ? 'down' : ''}">${r.toFixed(2)}×</span>`; };
const tab = (id, head, rows) => { document.getElementById(id).innerHTML = '<tr>' + head.map(h => `<th>${h}</th>`).join('') + '</tr>' + rows.map(r => '<tr>' + r.map(c => `<td>${c}</td>`).join('') + '</tr>').join(''); };
tab('bandTable', ['batch 段', '10-29 Marlin', 'Marlin', 'Humming', 'MTP+Humming', 'Humming 重复① / ②', 'Humming / Marlin', 'MTP+Hum / Marlin', 'MTP+Hum / Humming', 'Marlin / 10-29'],
  P.bands.map(b => [b.band, f0(b.tok.orig), f0(b.tok.marlin), f0(b.tok.hum), f0(b.tok.mtp), `${f0(b.tok.hum_r1)} / ${f0(b.tok.hum_r2)}`,
    rat(b.tok.hum, b.tok.marlin), rat(b.tok.mtp, b.tok.marlin), rat(b.tok.mtp, b.tok.hum), rat(b.tok.marlin, b.tok.orig)]));
tab('pointTable', ['batch'].concat(MAIN.flatMap(id => [SER[id].name.split('（')[0] + ' tok/s', 'ITL p50'])),
  P.points.map(p => [p.bs].concat(MAIN.flatMap(id => p[id] ? [f0(p[id].tok), p[id].p50.toFixed(1)] : ['—', '—']))));
tab('fixTable', ['batch 段', 'Marlin 无修正', 'Marlin', '倍数', 'Humming 无修正', 'Humming', '倍数', 'MTP+Hum 无修正', 'MTP+Hum', '倍数'],
  P.bands.map(b => [b.band, f0(b.tok.marlin_nofix), f0(b.tok.marlin), rat(b.tok.marlin, b.tok.marlin_nofix),
    f0(b.tok.hum_nofix), f0(b.tok.hum), rat(b.tok.hum, b.tok.hum_nofix), f0(b.tok.mtp_nofix), f0(b.tok.mtp), rat(b.tok.mtp, b.tok.mtp_nofix)]));
</script>
</body>
</html>
'''

if __name__ == '__main__':
    main()
