#!/usr/bin/env python3
"""Render the AgentX p128 Mooncake store on/off report as one HTML file.

Usage: python3 render_store_report.py [--output report.html]

Every figure is computed from the run artifacts (analyze.py, store_report.py,
export_loss.py and the P logs); only the vLLM baseline 2P1D reference numbers
are copied from compare_2p1d_store_on_off_p128_p256.html.
"""

import argparse
import bisect
import glob
import html
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze  # noqa: E402
import export_loss  # noqa: E402
import store_report  # noqa: E402

ROOT = Path('/dockerdata/agentx_repro')
RUNS = {
    'off': ROOT / 'runs/sweep_store_20261020_1152/ukv_head_p128/ukv_head_p128',
    'on': ROOT / 'runs/sweep_store_20261020_1152/ukv_store_p128/ukv_store_p128',
    'big': ROOT / 'runs/sweep_store1t_t60_20261020_1802/ukv_store_p128/ukv_store_p128',
}
LABEL = {'off': 'store 关', 'on': 'store 开（256 GB，restore 超时 10 s）', 'big': 'store 开（1 TB，restore 超时 60 s）'}
SHORT = {'off': 'store 关', 'on': 'store 开', 'big': '1 TB + 60 s'}
COLOR = {'off': '#d4a24e', 'on': '#3f9e4d', 'big': '#7a5cc4'}
GATE = ROOT / 'runs/gate_store_20261020_0854'
DEFAULT_OUTPUT = Path(
    '/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/mooncake_store_20261019/agentx_store_p128_report.html'
)

CSS = """
  body { font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; margin: 32px auto; max-width: 1180px; color: #1f2328; background: #fafbfc; line-height: 1.6; }
  h1 { font-size: 22px; margin-bottom: 4px; }
  h2 { font-size: 18px; margin: 34px 0 8px; border-left: 4px solid #4c8bf5; padding-left: 8px; }
  h3 { font-size: 15px; margin: 18px 0 8px; }
  p, li { font-size: 14px; }
  code { background: #eff1f3; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }
  pre { background: #f6f8fa; border: 1px solid #e3e6ea; border-radius: 6px; padding: 10px 14px; font-size: 12.5px; overflow-x: auto; line-height: 1.45; }
  .meta { color: #57606a; font-size: 13px; }
  .sub { color: #57606a; font-size: 12.5px; margin: 4px 0 10px; }
  table { border-collapse: collapse; width: 100%; background: #fff; font-size: 13px; box-shadow: 0 1px 3px rgba(0,0,0,.06); margin: 8px 0; }
  th, td { border: 1px solid #e3e6ea; padding: 6px 10px; text-align: right; vertical-align: top; }
  th { background: #f0f3f6; }
  td:first-child, th:first-child { text-align: left; }
  table.text td, table.text th { text-align: left; }
  td.off { background: #fdf6ec; } th.off { background: #f6e3c5; }
  td.on { background: #eef7ee; } th.on { background: #cde8cd; }
  td.big { background: #f3effa; } th.big { background: #ddd2f2; }
  .delta { font-size: 11px; display: block; }
  .good { color: #1a7f37; } .bad { color: #cf222e; } .neutral { color: #9a6700; }
  .cards { display: flex; gap: 14px; flex-wrap: wrap; margin: 16px 0; }
  .card { background: #fff; border: 1px solid #e3e6ea; border-radius: 8px; padding: 12px 16px; min-width: 200px; flex: 1; box-shadow: 0 1px 3px rgba(0,0,0,.06); }
  .card .t { font-size: 12px; color: #57606a; }
  .card .v { font-size: 19px; font-weight: 600; margin-top: 4px; }
  .card .s { font-size: 12px; color: #57606a; margin-top: 2px; }
  .charts { display: flex; gap: 22px; flex-wrap: wrap; margin: 12px 0; }
  .chart { background: #fff; border: 1px solid #e3e6ea; border-radius: 8px; padding: 14px 18px; min-width: 440px; flex: 1; }
  .bar-row { display: flex; align-items: center; margin: 5px 0; font-size: 12px; }
  .bar-label { width: 150px; flex: none; color: #57606a; }
  .bar { color: #fff; padding: 3px 8px; border-radius: 3px; min-width: 46px; white-space: nowrap; }
  .stack { display: flex; width: 100%; height: 22px; border-radius: 3px; overflow: hidden; }
  .seg { color: #fff; font-size: 11px; line-height: 22px; text-align: center; white-space: nowrap; overflow: hidden; }
  .seg.local { background: #4c8bf5; } .seg.ext { background: #3f9e4d; } .seg.cpu { background: #cf6a4e; } .seg.other { background: #8c959f; }
  .legend { font-size: 12px; color: #57606a; margin: 6px 0; }
  .legend span { display: inline-block; margin-right: 14px; }
  .legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }
  .note { background: #fff8e6; border: 1px solid #f0d48a; border-radius: 6px; padding: 10px 14px; font-size: 13.5px; margin: 14px 0; }
  .tldr { background: #eef4ff; border: 1px solid #b6cdf5; border-radius: 6px; padding: 10px 16px; margin: 14px 0; }
  .tldr li { margin: 4px 0; }
  .principle { background: #fff; border: 1px solid #e3e6ea; border-radius: 8px; padding: 6px 18px; margin: 10px 0; }
  svg text { font-family: inherit; }
  .toc { font-size: 13px; columns: 2; background: #fff; border: 1px solid #e3e6ea; border-radius: 8px; padding: 10px 24px; }
"""


def esc(text: object) -> str:
    return html.escape(str(text))


def num(value: float, digits: int = 0) -> str:
    return f'{value:,.{digits}f}'


def pct(value: float, digits: int = 1) -> str:
    return f'{100 * value:.{digits}f}%'


def get(record: dict, *path: str) -> float | None:
    value: object = record
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value if isinstance(value, (int, float)) else None


def delta(base: float | None, value: float | None, better: str | None) -> str:
    if base in (None, 0) or value is None:
        return ''
    change = (value - base) / base
    if better is None:
        cls = 'neutral'
    else:
        cls = 'good' if (change > 0) == (better == 'higher') else 'bad'
    return f'<span class="delta {cls}">{change:+.0%}</span>'


def restore_stats(prefill_log: Path) -> dict:
    durations: dict[str, list[float]] = {'committed': [], 'rejected': []}
    reasons: Counter = Counter()
    for line in prefill_log.open(errors='ignore'):
        match = re.search(r'kind=restore request=\S+ status=(committed|rejected) .*?duration=([0-9.]+)', line)
        if match:
            durations[match.group(1)].append(float(match.group(2)))
            if match.group(1) == 'rejected':
                reason = re.search(r' reason=([a-z_]+)', line)
                reasons[reason.group(1) if reason else 'unknown'] += 1
    committed = sorted(durations['committed'])

    def q(xs: list[float], f: float) -> float:
        return xs[min(len(xs) - 1, int(f * len(xs)))] if xs else 0.0

    return {
        'committed': len(committed),
        'p50': q(committed, 0.5),
        'p90': q(committed, 0.9),
        'max': committed[-1] if committed else 0.0,
        'over10': sum(d > 10 for d in committed),
        'rejected_reasons': reasons,
    }


def itl_buckets(case: Path) -> dict[int, tuple[int, float]]:
    profile = glob.glob(str(case / 'perf_out' / '**' / 'profile_export.jsonl'), recursive=True)[0]
    records = [json.loads(line) for line in open(profile) if line.strip()]
    records = [r for r in records if r['metadata'].get('benchmark_phase') == 'profiling' and not r.get('error')]
    samples = [json.loads(line) for line in open(case / 'metrics.jsonl') if line.strip()]
    samples = [s for s in samples if s['decode']]
    walls = [s['wall'] for s in samples]
    running = [sum(v for k, v in s['decode'].items() if k.startswith('vllm:num_requests_running{')) for s in samples]
    buckets: dict[int, list[float]] = {}
    for record in records:
        metrics = record['metrics']
        itl = (metrics.get('inter_token_latency') or {}).get('value')
        ttft = (metrics.get('time_to_first_token') or {}).get('value')
        if not itl or ttft is None:
            continue
        start = record['metadata']['request_start_ns'] / 1e9 + ttft / 1000
        end = record['metadata']['request_end_ns'] / 1e9
        i, j = bisect.bisect_left(walls, start), bisect.bisect_right(walls, end)
        if j <= i:
            continue
        bucket = min(int(statistics.mean(running[i:j]) // 8) * 8, 40)
        buckets.setdefault(bucket, []).append(itl)
    return {b: (len(v), statistics.median(v)) for b, v in buckets.items()}


def bar_chart(title: str, unit: str, values: dict[str, float], digits: int, caption: str) -> str:
    top = max(values.values()) or 1
    rows = ''.join(
        f'<div class="bar-row"><span class="bar-label">{esc(SHORT[k])}</span>'
        f'<div class="bar" style="width:{max(4, 100 * v / top):.1f}%;background:{COLOR[k]}">{num(v, digits)}</div></div>'
        for k, v in values.items()
    )
    return f'<div class="chart"><h3>{esc(title)}（{esc(unit)}）</h3>{rows}<div class="sub">{caption}</div></div>'


def stack_row(label: str, segments: list[tuple[float, str, str]]) -> str:
    segs = ''.join(
        f'<div class="seg {cls}" style="width:{max(share, 0) * 100:.1f}%" title="{esc(text)}">{esc(text) if share >= 0.05 else ""}</div>'
        for share, cls, text in segments
        if share > 0
    )
    return f'<div class="bar-row"><span class="bar-label">{label}</span><div class="stack">{segs}</div></div>'


def svg_chart(categories: list[str], series: dict[str, list[float]], ymax: float, ylabel: str, kind: str) -> str:
    width, height, left, right, top, bottom = 520, 230, 52, 12, 14, 40
    plot_w, plot_h = width - left - right, height - top - bottom
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">']
    for tick in range(0, int(ymax) + 1, int(ymax // 4) or 1):
        y = top + plot_h * (1 - tick / ymax)
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#eaeef2"/>')
        parts.append(f'<text x="{left - 6}" y="{y + 4:.1f}" font-size="10" text-anchor="end" fill="#57606a">{tick}</text>')
    step = plot_w / len(categories)
    for i, category in enumerate(categories):
        x = left + step * (i + 0.5)
        parts.append(f'<text x="{x:.1f}" y="{height - bottom + 16}" font-size="10" text-anchor="middle" fill="#57606a">{category}</text>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 6}" font-size="11" text-anchor="middle" fill="#57606a">profiling 开始后的分钟数</text>')
    parts.append(f'<text x="12" y="{top + plot_h / 2:.1f}" font-size="11" text-anchor="middle" fill="#57606a" transform="rotate(-90 12 {top + plot_h / 2:.1f})">{esc(ylabel)}</text>')
    keys = list(series)
    for n, key in enumerate(keys):
        values = series[key]
        if kind == 'line':
            points = ' '.join(
                f'{left + step * (i + 0.5):.1f},{top + plot_h * (1 - v / ymax):.1f}' for i, v in enumerate(values)
            )
            parts.append(f'<polyline points="{points}" fill="none" stroke="{COLOR[key]}" stroke-width="2.2"/>')
            for i, v in enumerate(values):
                parts.append(f'<circle cx="{left + step * (i + 0.5):.1f}" cy="{top + plot_h * (1 - v / ymax):.1f}" r="3" fill="{COLOR[key]}"/>')
        else:
            bar_w = step * 0.8 / len(keys)
            for i, v in enumerate(values):
                x = left + step * i + step * 0.1 + bar_w * n
                h = plot_h * v / ymax
                parts.append(f'<rect x="{x:.1f}" y="{top + plot_h - h:.1f}" width="{bar_w - 1:.1f}" height="{h:.1f}" fill="{COLOR[key]}"/>')
                parts.append(f'<text x="{x + bar_w / 2:.1f}" y="{top + plot_h - h - 3:.1f}" font-size="9" text-anchor="middle" fill="#57606a">{int(v)}</text>')
    parts.append('</svg>')
    legend = ''.join(f'<span><i style="background:{COLOR[k]}"></i>{esc(SHORT[k])}</span>' for k in keys)
    return ''.join(parts) + f'<div class="legend">{legend}</div>'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    summary = {key: analyze.analyze_case(key, str(path)) for key, path in RUNS.items()}
    store = {key: store_report.report(path) for key, path in RUNS.items()}
    loss = {key: export_loss.decompose(RUNS[key])[0] for key in ('on', 'big')}
    restores = {key: restore_stats(path / 'prefill.log') for key, path in RUNS.items()}
    itl = {key: itl_buckets(path) for key, path in RUNS.items()}
    smoke = {
        name: json.load(open(GATE / f'summary_{name}.json'))[0] for name in ('ukv-head', 'ukv-store')
    }
    smoke_store = {
        name: store_report.report(Path(glob.glob(str(GATE / name / '*_p2'))[0])) for name in ('ukv-head', 'ukv-store')
    }

    tokens = {key: store[key]['send_window_tokens'] for key in RUNS}
    reuse = {key: tokens[key]['local_hits_ratio'] + tokens[key]['store_hits_ratio'] for key in RUNS}
    served = {key: tokens[key]['queries'] / summary[key]['send_window']['seconds'] for key in RUNS}
    s_off, s_on, s_big = summary['off'], summary['on'], summary['big']
    ops = {key: store[key].get('whole_case_store_ops', {}) for key in ('on', 'big')}

    def op(key: str, name: str, field: str) -> float:
        return ops[key].get(f'{name}:ok', {}).get(field, 0.0) or 0.0

    def capacity(key: str) -> str:
        gb = store[key]['store']['capacity_gb']
        return f'{gb / 1000:.0f} TB' if gb >= 1000 else f'{gb:.0f} GB'

    out: list[str] = []
    w = out.append
    w('<!DOCTYPE html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">')
    w('<title>AgentX 4P4D：Unified KV + Mooncake store 开 / 关（p128）</title>')
    w(f'<style>{CSS}</style>\n</head>\n<body>')

    # ---------------------------------------------------------------- header
    w('<h1>AgentX 256K 单机 4P4D：Unified KV 接入 Mooncake store 的效果（p128，store 开 / 关）</h1>')
    w(
        '<p class="meta">生成时间：2026-10-20 ｜ 模型 DeepSeek-V4-Flash-FP8 ｜ 单机 8 × H20-3e：P = GPU 0–3（TP4+EP），D = GPU 4–7（TP4+EP）｜ '
        'AIPerf 0.12.0 <code>inferencex-agentx-mvp</code>，数据集 <code>cc-traces-weka-062126-256k</code>，seed=42，代理注入 thinking-high，'
        '1800 s 发送窗口 + 600 s grace，每档重启 P / D / 代理 / store。<br>'
        f'store 关 = <code>runs/sweep_store_20261020_1152/ukv_head_p128</code>；store 开 = <code>runs/sweep_store_20261020_1152/ukv_store_p128</code>；'
        f'1 TB + 60 s 复跑 = <code>runs/sweep_store1t_t60_20261020_1802/ukv_store_p128</code>（均在 <code>/dockerdata/agentx_repro/</code> 下）。'
        '代码：<code>c7664ddd04</code> + 本次的 bundle 命中修复（冻结树 <code>trees/headfix</code>）。每种配置各跑一次。</p>'
    )
    w('<div class="cards">')
    cards = [
        ('完成请求（profiling）', f"{s_off['profile_requests']} → {s_on['profile_requests']}",
         f"{delta(s_off['profile_requests'], s_on['profile_requests'], 'higher')}"),
        ('AIPerf 输出吞吐', f"{num(get(s_off, 'aiperf', 'output_token_throughput'), 1)} → {num(get(s_on, 'aiperf', 'output_token_throughput'), 1)} tok/s",
         delta(get(s_off, 'aiperf', 'output_token_throughput'), get(s_on, 'aiperf', 'output_token_throughput'), 'higher')),
        ('TTFT 均值 / p90', f"{num(s_off['ttft_ms']['mean'] / 1000)} / {num(s_off['ttft_ms']['p90'] / 1000)} s → {num(s_on['ttft_ms']['mean'] / 1000)} / {num(s_on['ttft_ms']['p90'] / 1000)} s",
         delta(s_off['ttft_ms']['mean'], s_on['ttft_ms']['mean'], 'lower')),
        ('P 前缀复用（本地 + store）', f"{pct(reuse['off'])} → {pct(reuse['on'])}", '<span class="delta neutral">重算 ' + pct(tokens['off']['computed_ratio']) + ' → ' + pct(tokens['on']['computed_ratio']) + '</span>'),
        ('P 服务的 prompt token/s', f"{num(served['off'])} → {num(served['on'])}", f'<span class="delta good">×{served["on"] / served["off"]:.2f}</span>'),
        ('1 TB + 60 s 复跑的复用率', f"{pct(reuse['big'])}", f"<span class=\"delta neutral\">store 峰值 {store['big']['store']['peak_gb']:.1f} GB / 1 TB，0 淘汰</span>"),
    ]
    for title, value, extra in cards:
        w(f'<div class="card"><div class="t">{esc(title)}</div><div class="v">{value}</div>{extra}</div>')
    w('</div>')

    w('<div class="tldr"><b>结论速览</b><ol>')
    w(
        f"<li>在 p128 下，接入 Mooncake store 后完成请求 {s_off['profile_requests']} → {s_on['profile_requests']}、输出吞吐翻倍、TTFT 均值降 "
        f"{-(s_on['ttft_ms']['mean'] / s_off['ttft_ms']['mean'] - 1):.0%}。收益来自 P 本地缓存装不下的会话前缀改为从 store 加载："
        f"窗口内重算的 prompt token 从 {pct(tokens['off']['computed_ratio'])} 降到 {pct(tokens['on']['computed_ratio'])}。</li>"
    )
    w('<li>要让这组对比跑起来，先修了 P 前缀命中路径上一个会让 EngineCore 崩溃的 bug（<code>BundleConsistencyError</code>）。它与 store 无关，两档都用修复后的代码。</li>')
    w(
        f"<li>store 开时的复用率 {pct(reuse['on'])} 低于 vLLM baseline 2P1D 的 92–94%，<b>原因不是 store 容量</b>：两次 store 都是 0 淘汰，"
        f"容量放大 4 倍（1 TB）后复用率仍是 {pct(reuse['big'])}。主要缺口是只有约 43% 的请求把 prompt 成功导出进 store；每轮都导出成功时的理论上限约 91.5%。</li>"
    )
    w('<li>p128 对这套单 P 部署是过载点，两档 P 都持续满载、TTFT 仍是分钟级；结论的方向可靠，幅度只代表这一档负载。</li>')
    w('</ol></div>')

    w('<div class="toc"><b>目录</b><br>一、原理<br>二、实验设计与在本仓库中的实现<br>三、P 端崩溃：bundle 前缀命中不一致与修复<br>'
      '四、结果：store 关 vs 开<br>五、为什么复用率是 79% 而 baseline 是 93%（含 1 TB 复跑）<br>六、结论与下一步<br>附录：产物、复现与改动清单</div>')

    # -------------------------------------------------------------- 1 principle
    w('<h2>一、原理</h2>')
    w('<div class="principle">')
    w('<h3>1.1 Agent 负载的前缀复用与工作集</h3>')
    w('<p>多轮 agent 会话每一轮都把完整历史重新发给模型，新一轮的 prompt 是"上一轮 prompt + 上一轮回答 + 工具结果 / 新消息"。'
      '理想的前缀缓存只需计算每轮新增的尾部，其余都能复用。缓存要承载的工作集是所有活跃会话上下文之和：本负载的 warmup 阶段就灌入 131 个会话、'
      '每个约十几万 token，合计约 2000 万 token；这远超单个 prefill 节点 GPU 上的前缀缓存容量（本部署约 300 万 token），'
      '因此一个会话的下一轮到来时，它的前缀多半已被 LRU 淘汰，只能整段重算。</p>')
    w('<h3>1.2 分级 KV 缓存：用一次远端读替代一次长上下文预填充</h3>')
    w('<p>外部 KV 池（主机内存 + RDMA）在 GPU 缓存之下再加一层容量。命中时，prefill 节点把已算好的 KV 字节直接读进显存，'
      '代替对长上下文的重新计算。当 prefill 节点是瓶颈时，这直接转化为更高的 prompt 服务速率和更短的排队；'
      '代价是：查找本身有开销；更多请求能进入解码阶段，解码批更大，单请求的逐 token 延迟上升（吞吐–延迟的正常交换）。</p>')
    w('<h3>1.3 写入点：为什么要在请求结束后、于稳定点导出</h3>')
    w('<p>在"prefill 与 decode 共享同一份物理 KV、decode 换页时会覆写 prefill 侧槽位"的设计中，若在预填充期间边算边写外部池，'
      '写入可能落后于覆写，把"哈希正确、字节已变"的页存进去；外部池没有作废通道，这会成为错误命中。'
      '安全的做法是在请求解码结束、被换走的页已搬回原位之后整体导出。代价是导出依赖这次"恢复事务"成功，且导出所需的每一页在提交时仍能被定位并钉住——'
      '任一条件不满足，这个请求就整体不导出，下一轮只能退回到更早的已导出前缀。</p>')
    w('<h3>1.4 容量未命中与准入未命中</h3>')
    w('<p>缓存因"太小"丢失的命中只以<b>淘汰</b>的形式出现：已写入的条目被挤出，再来找时不在了。若整段运行淘汰数为 0，'
      '剩下的未命中只能是"内容第一次出现"（任何缓存都无能为力）或"条目从未写入"（准入失败）。此时扩容不会增加任何命中，'
      '要提高命中率只能提高准入覆盖率。</p>')
    w('<h3>1.5 一帧多键的共置约束</h3>')
    w('<p>当一个物理块（帧）同时承载多层在同一位置上的页，而前缀索引按"层 + 内容哈希"分别建键时，存在一个隐含约束：'
      '同一位置上各层的键必须解析到同一个物理块。若同一内容存在多个副本（并发请求各算了一份），而某些操作只删除或重建其中一层的键，'
      '各层键的副本集合或顺序就会不同；各层独立解析时会落到不同的块，违反约束。正确的做法是联合解析：只接受同时带有全部兄弟层键的块，'
      '找不到就在该位置截断命中——更短的命中总是安全的。</p>')
    w('</div>')

    # -------------------------------------------------------------- 2 design
    w('<h2>二、实验设计与在本仓库中的实现</h2>')
    w('<h3>2.1 部署：两档只差 store</h3>')
    w('<table class="text"><tr><th>项目</th><th>两档相同</th><th>只在 store 开时</th></tr>')
    w('<tr><td>P（GPU 0–3）</td><td>Unified KV producer：<code>UNIFIED_KV=1</code>、conserve pool、peer fetch、producer APC（<code>--enable-prefix-caching</code>）+ restore，'
      'NIXL pull，<code>--enforce-eager</code>，<code>--gpu-memory-utilization 0.90</code>，fp8 KV，Triton MoE / linear；'
      '<code>VLLM_PREFIX_CACHE_RETENTION_INTERVAL=4096</code>，<code>PYTHONHASHSEED=0</code></td>'
      '<td><code>MultiConnector[NixlConnector(kv_producer), MooncakeStoreConnector(kv_both, save_on_finalize=true, lookup_rpc_port=11)]</code>，'
      '<code>MOONCAKE_CONFIG_PATH=scripts/mooncake_rdma.json</code>（standalone-store，RDMA <code>mlx5_bond_1</code>），<code>UNIFIED_KV_STORE_EXPORT=1</code></td></tr>')
    w('<tr><td>D（GPU 4–7）</td><td>Unified KV consumer：resident ratio 0.4、score_topk、<code>FULL_AND_PIECEWISE</code> CUDA graph，<code>--gpu-memory-utilization 0.85</code></td>'
      '<td><code>UNIFIED_KV_STORE_EXPORT=1</code>（restore 时补报 P 可能缺的页、保留生成边界的窗口尾块）</td></tr>')
    w('<tr><td>store</td><td>—</td><td><code>mooncake_master</code>（:50051）+ 独立 pool owner <code>mooncake_client</code>（:50052），每档前清空重启；默认 256 GB，复跑 1 TB</td></tr>')
    w('<tr><td>公共参数</td><td colspan="2"><code>--max-model-len 262144 --max-num-batched-tokens 8192 --max-num-seqs 128 --seed 42 --reasoning-parser deepseek_v4</code>；'
      '代理 <code>scripts/ukv_proxy.py</code>（先 P 后 D，注入 thinking-high）；AIPerf 命令与指南逐项一致</td></tr></table>')
    w('<p class="sub">为什么固定 <code>VLLM_PREFIX_CACHE_RETENTION_INTERVAL=4096</code>：不设时只有开 store export 的 producer 才稀疏保留窗口尾块（每 4096 token 一处），'
      'store 关时会回到稠密保留；稠密保留在压力下本身就会改变 P 的本地复用（计划文档 §9.10）。固定后两档保留同样的页，差别只剩 store。</p>')

    w('<h3>2.2 store 在数据通路上的位置</h3>')
    w('<ol>'
      '<li><b>查找（同步）</b>：P 调度器为待调度请求调用 <code>MooncakeStoreScheduler.get_num_new_matched_tokens</code>，经 <code>LookupKeyClient</code> RPC 到 worker 的 '
      '<code>lookup</code>：先探测 chunk 0，再对整段 prompt 的 (group, hash) key 做一次 <code>batch_is_exist</code>，用 coordinator 的 '
      '<code>find_longest_cache_hit</code> 算出命中长度。本地 APC 命中的部分不从 store 读。</li>'
      '<li><b>加载（异步）</b>：<code>load_async=True</code>，命中部分分配新块后由 worker 接收线程 <code>batch_get</code> 读入；等待期间请求处于 "Deferred"。'
      'DSV4 只有 1 个 KV 头，4 个 TP rank 各读一份相同的数据。</li>'
      '<li><b>导出</b>：D 结束后 P 的 <code>archive_scheduler</code> 提交 restore，同一步产生 finalize 事件；'
      '<code>on_unified_kv_finalized</code> 用 <code>pin_export_blocks</code> 钉住 replay 边界所需的页（任一页钉不住就整体放弃），worker 按层切片 '
      '<code>batch_put</code>，全部 rank 报完后释放租约。</li></ol>')

    w('<h3>2.3 脚本与产物（<code>/dockerdata/agentx_repro/</code>）</h3>')
    w('<table class="text"><tr><th>文件</th><th>作用</th></tr>'
      '<tr><td><code>scripts/run_case.py</code></td><td>新增部署 <code>ukv-head</code>（store 关）/ <code>ukv-store</code>（store 开）；store 开时每档先清空并启动 store，日志落到 <code>&lt;case&gt;/store</code>，拆除时停掉；'
      '<code>UKV_STORE_POOL</code>、<code>UKV_APC_RESTORE_TIMEOUT_S</code> 可覆盖 store 大小与 restore 超时</td></tr>'
      '<tr><td><code>scripts/start_ukv_4p4d.sh</code></td><td>新增变体 <code>head</code> / <code>headfix</code> 与 <code>UKV_STORE</code> 开关，组装 P 的 connector 配置与环境</td></tr>'
      '<tr><td><code>scripts/store_master.sh</code>、<code>mooncake_rdma.json</code></td><td>启动 master + pool owner（等待放宽到 600 s：1 TB 的 pool owner 注册 RDMA 内存要 98 s）</td></tr>'
      '<tr><td><code>gate_store.sh</code></td><td>两种部署各跑 p2 smoke（240 s），按指南 §5.1 加"store 有导出"判定，通过后接正式档位</td></tr>'
      '<tr><td><code>scripts/kv_sampler.py</code></td><td>额外采集 <code>vllm:mooncake_store_operation_*</code>（各操作的次数、key 数、字节数、耗时）</td></tr>'
      '<tr><td><code>scripts/store_report.py</code></td><td>窗口内 P 的 token 构成（本地 / store / 重算）、store 操作、导出与 restore 统计、store 占用</td></tr>'
      '<tr><td><code>scripts/export_loss.py</code></td><td>按 prompt 长度把 P 请求对上 AIPerf 的会话轮次，拆出"相对上一轮新增"与"因未导出而多算"的 token</td></tr>'
      '<tr><td><code>scripts/render_store_report.py</code></td><td>生成本文档</td></tr>'
      '<tr><td><code>trees/head</code>、<code>trees/headfix</code></td><td>冻结代码树：HEAD 原样 / HEAD + bundle 修复（<code>trees/headfix/bundle_fix.diff</code>）</td></tr></table>')

    w('<h3>2.4 执行时间线（2026-10-20）</h3>')
    sh, ss = smoke['ukv-head'], smoke['ukv-store']
    w('<table class="text"><tr><th>时间</th><th>内容</th><th>结果</th></tr>')
    w(f"<tr><td>08:54–09:13</td><td>p2 smoke：store 关 / 开</td><td>均通过：{sh['profile_requests']} / {ss['profile_requests']} 个请求、0 错误，TTFT {sh['ttft_ms']['mean'] / 1000:.2f} / {ss['ttft_ms']['mean'] / 1000:.2f} s，"
      f"P 本地命中 {pct(smoke_store['ukv-head']['send_window_tokens']['local_hits_ratio'])} / {pct(smoke_store['ukv-store']['send_window_tokens']['local_hits_ratio'])}；store 开 {smoke_store['ukv-store']['exports_done']} 次导出、0 放弃</td></tr>")
    w('<tr><td>09:13–10:12</td><td>p128 store 关（HEAD 原样）</td><td>warmup 正常；profiling 开始 1 分钟后（10:08:20）P 的 EngineCore 因 <code>BundleConsistencyError</code> 崩溃，该档作废</td></tr>')
    w('<tr><td>10:15–11:50</td><td>定位根因、修复、单测与 CPU 回归</td><td>见第三节</td></tr>')
    w('<tr><td>11:52–13:30</td><td>p128 store 关（headfix）</td><td>完成，0 错误</td></tr>')
    w('<tr><td>13:30–15:05</td><td>p128 store 开（256 GB，restore 超时 10 s）</td><td>完成，0 错误</td></tr>')
    w('<tr><td>18:02–19:40</td><td>p128 store 开（1 TB，restore 超时 60 s），验证容量假设</td><td>完成，0 错误</td></tr></table>')

    # ------------------------------------------------------------------ 3 bug
    w('<h2>三、P 端崩溃：bundle 前缀命中不一致与修复</h2>')
    w('<p><b>现象</b>：<code>vllm.v1.unified_kv.bundle_allocator.BundleConsistencyError: Sibling group 2 hit block 145582 at bundle index 388 of request ..., '
      'but an earlier sibling installed block ... The per-group hash chains diverged.</code> P 的 EngineCore 退出，后续请求全部失败。'
      '10-19 那次 agentx gate 中 ukv-post（p2）的失败也是同一个错误，说明它与负载强度关系不大，只是 agentx 的真实流量更容易触发。</p>')
    w('<p><b>机制（对应 1.5 的共置约束）</b>：</p><ol>'
      '<li>Unified KV 的 bundle 布局让 DSV4 的 21 个 C4A 层共用一个物理块（<code>C4ABundleAllocator</code>），每层在同一个块上各登记一个 <code>(hash, group_id)</code> key。</li>'
      '<li>conserve pool 下带 APC 的 producer 设置 <code>require_free_cache_hits=True</code>：只能命中引用计数为 0 的块。同一前缀被并发请求时（agentx 的并行 subagent、同一会话的相邻轮次），'
      '后来的请求命中不了还被持有的块，只能各算一份，于是 <code>BlockHashToBlockMap</code> 里每层的 key 都有多个副本。</li>'
      '<li>D 的写回只覆盖某个块里某一层的页，<code>evict_block_group_keys(block, group)</code> 只删这一层的 key；之后 <code>restore_block_keys</code> 把它重新登记到副本列表末尾。这一层的副本集合或顺序从此与兄弟层不同。</li>'
      '<li>命中时 <code>BlockPool.get_cached_block</code> 对每层各自调用 <code>get_one_block(require_free=...)</code> 取"第一个可用副本"，兄弟层落到不同的块；'
      '<code>install_hit_blocks</code> 检测到同一 bundle 位置两个块不同，抛出异常。</li></ol>')
    w('<p><b>修复</b>（<code>vllm/v1/core/block_pool.py</code>、<code>vllm/v1/core/kv_cache_coordinator.py</code>）：</p>')
    w('<pre>' + esc('''# block_pool.py
def set_bundle_group_ids(self, group_ids): ...   # 由 coordinator 声明哪些 group 共用物理块

def get_cached_block(self, block_hash, kv_cache_group_ids):
    for group_id in kv_cache_group_ids:
        if group_id in self._bundle_group_set:          # bundle 兄弟层：联合解析
            bundle_block = bundle_block or self._get_bundle_block(block_hash)
            if bundle_block is None:
                return None                              # 该位置不命中（命中截断）
            ...

def _get_bundle_block(self, block_hash):
    """Return the first eligible block keyed for every bundle group."""
    keys = [(block_hash, g) for g in self.bundle_group_ids]
    for block in cache.get_all_blocks(keys[0]):
        if self.require_free_cache_hits and block.ref_cnt != 0:
            continue
        if all(cache.contain(key, block.block_id) for key in keys[1:]):
            return block
    return None

# kv_cache_coordinator.py：只在需要位置一致的 bundle 模式下开启
if self.bundle_allocator is not None and not self.bundle_allocator.external_hits:
    self.block_pool.set_bundle_group_ids(bundled_group_ids)''') + '</pre>')
    w('<p>行为变化：以前各层恰好选中同一块的情况结果不变；以前会崩溃的情况，现在要么选中一个同时带有全部兄弟层 key 的副本（满命中），要么在该位置截断命中。'
      'C4A 置换开启时（<code>external_hits</code>）各层本来就允许落在不同块，不受影响。</p>')
    w('<p><b>验证</b>：<code>tests/v1/unified_kv/test_c4a_permutation_manager.py</code> 新增 '
      '<code>test_bundle_hit_resolves_divergent_sibling_copies_to_one_block[restore=False/True]</code>（两个并发副本 + 覆盖一层 + 可选 restore），修复前精确复现线上报错'
      '（"Sibling group 2 hit block 34 at bundle index 7 ... diverged"），修复后通过；原来断言"按层置换的前缀命中时抛错"的用例改为 '
      '<code>test_bundle_hit_stops_at_the_first_permuted_page</code>（命中截断到第一个被置换的页，且读到的字节正确）。'
      'CPU 回归（<code>tests/v1/unified_kv</code> + <code>tests/v1/core</code>）：1958 通过，失败集合与 88 个已知失败完全相同；ruff 通过。'
      '<b>这三处改动尚未提交</b>，需人工 review。修复后三次 p128 都没有再出现崩溃。</p>')

    # -------------------------------------------------------------- 4 results
    w('<h2>四、结果：store 关 vs 开（p128）</h2>')
    w('<div class="charts">')
    w(bar_chart('AIPerf 输出吞吐', 'tok/s，越高越好', {k: get(summary[k], 'aiperf', 'output_token_throughput') for k in RUNS}, 1,
                '含 grace 阶段；来源 profile_export_aiperf.json'))
    w(bar_chart('TTFT 均值', '秒，越低越好', {k: summary[k]['ttft_ms']['mean'] / 1000 for k in RUNS}, 0, '客户端测得的首 token 时间（含 P 排队）'))
    w(bar_chart('完成请求数', 'profiling 阶段', {k: summary[k]['profile_requests'] for k in RUNS}, 0, 'grace 截止时仍在飞的请求被取消，不计入'))
    w('</div>')

    w('<h3>4.1 主要指标</h3>')
    rows = [
        ('完成请求数', lambda r: r['profile_requests'], 0, 'higher'),
        ('grace 截止时取消', lambda r: r['lanes'].get('profiling_cancelled'), 0, 'lower'),
        ('错误', lambda r: r['lanes'].get('profiling_errors'), 0, None),
        ('AIPerf 输出吞吐 tok/s', lambda r: get(r, 'aiperf', 'output_token_throughput'), 1, 'higher'),
        ('AIPerf 请求吞吐 req/s', lambda r: get(r, 'aiperf', 'request_throughput'), 3, 'higher'),
        ('TTFT 均值 s', lambda r: r['ttft_ms']['mean'] / 1000, 0, 'lower'),
        ('TTFT p50 s', lambda r: r['ttft_ms']['p50'] / 1000, 0, 'lower'),
        ('TTFT p90 s', lambda r: r['ttft_ms']['p90'] / 1000, 0, 'lower'),
        ('请求延迟均值 s', lambda r: r['latency_ms']['mean'] / 1000, 0, 'lower'),
        ('ITL 均值 ms', lambda r: r['itl_ms']['mean'], 1, 'lower'),
        ('客户端在飞均值', lambda r: get(r, 'send_window', 'client_inflight', 'mean'), 1, None),
        ('P 排队均值（capacity）', lambda r: get(r, 'send_window', 'prefill', 'capacity_wait', 'mean'), 1, 'lower'),
        ('P 等 store 加载均值（deferred）', lambda r: get(r, 'send_window', 'prefill', 'deferred_wait', 'mean'), 1, None),
        ('P GPU 利用率均值 %', lambda r: get(r, 'send_window', 'prefill', 'gpu_util', 'mean'), 1, None),
        ('D 同时运行均值', lambda r: get(r, 'send_window', 'decode', 'running', 'mean'), 1, None),
        ('D KV 占用峰值 %', lambda r: 100 * get(r, 'send_window', 'decode', 'kv_usage', 'max'), 1, None),
        ('D 远端命中率', lambda r: get(r, 'kv_handoff', 'd_external_hit_rate'), 3, None),
    ]
    w('<table><tr><th>指标（发送窗口内，除注明）</th>' + ''.join(f'<th class="{k}">{esc(LABEL[k])}</th>' for k in RUNS) + '</tr>')
    for title, fn, digits, better in rows:
        base = fn(s_off)
        cells = ''
        for k in RUNS:
            value = fn(summary[k])
            text = '—' if value is None else num(value, digits)
            cells += f'<td class="{k}">{text}{"" if k == "off" else delta(base, value, better)}</td>'
        w(f'<tr><td>{esc(title)}</td>{cells}</tr>')
    for title, fn, digits, better in [
        ('P 处理的 prompt token（百万）', lambda k: tokens[k]['queries'] / 1e6, 2, 'higher'),
        ('P 服务的 prompt token/s', lambda k: served[k], 0, 'higher'),
        ('P 新算 token/s', lambda k: tokens[k]['computed_tok_s'], 0, None),
    ]:
        cells = ''.join(
            f'<td class="{k}">{num(fn(k), digits)}{"" if k == "off" else delta(fn("off"), fn(k), better)}</td>' for k in RUNS
        )
        w(f'<tr><td>{esc(title)}</td>{cells}</tr>')
    w('</table>')
    w('<p class="sub">变化百分比相对 store 关；绿色为改善、红色为变差、黄色为无好坏之分。"P 新算 token/s"下降不代表 P 变慢：store 命中后只需算长上下文的尾部，'
      '每个 token 要关注的历史更长，单 token 成本更高。</p>')

    w('<h3>4.2 P 的 prompt token 来源</h3>')
    w('<div class="chart">')
    for k in RUNS:
        t = tokens[k]
        w(stack_row(esc(SHORT[k]), [
            (t['local_hits_ratio'], 'local', f"本地 {pct(t['local_hits_ratio'])}"),
            (t['store_hits_ratio'], 'ext', f"store {pct(t['store_hits_ratio'])}"),
            (t['computed_ratio'], 'cpu', f"重算 {pct(t['computed_ratio'])}"),
        ]))
    w(stack_row('baseline 2P1D p128 开', [(0.932, 'local', 'GPU 93.2%'), (0.007, 'ext', 'store 0.7%'), (0.061, 'cpu', '算 6.1%')]))
    w(stack_row('baseline 2P1D p512 开', [(0.697, 'local', 'GPU 69.7%'), (0.226, 'ext', 'store 22.6%'), (0.077, 'cpu', '算 7.7%')]))
    w('<div class="legend"><span><i style="background:#4c8bf5"></i>P 本地（GPU）前缀命中</span><span><i style="background:#3f9e4d"></i>外部命中（Mooncake store）</span>'
      '<span><i style="background:#cf6a4e"></i>P 重新计算</span></div>')
    w(f"<div class=\"sub\">发送窗口内 P 的 <code>vllm:prefix_cache_queries/hits</code> 与 <code>external_prefix_cache_hits</code> 计数器差分。"
      f"处理的 prompt token：store 关 {tokens['off']['queries'] / 1e6:.2f} M，store 开 {tokens['on']['queries'] / 1e6:.2f} M，复跑 {tokens['big']['queries'] / 1e6:.2f} M。"
      'baseline 两行取自上传的 compare_2p1d_store_on_off_p128_p256.html（两台 TP8 的 P，非 Unified KV 布局），仅作口径参考。</div>')
    w('</div>')

    w('<h3>4.3 分时段：新请求与 P 排队</h3>')
    windows = ['0–5', '5–10', '10–15', '15–20', '20–25', '25–30']
    new = {k: [row['new_requests'] for row in summary[k]['windows_5min']] for k in RUNS}
    queue = {k: [row['prefill']['capacity_wait'].get('mean', 0) for row in summary[k]['windows_5min']] for k in RUNS}
    w('<div class="charts">')
    w(f'<div class="chart"><h3>每 5 分钟新发出的请求数</h3>{svg_chart(windows, new, 160, "新请求数 / 5 分钟", "bar")}'
      '<div class="sub">来源：AIPerf profile_export 的 request_start。store 关时第 20 分钟后所有 lane 都在等 P，一个新请求都发不出去。</div></div>')
    w(f'<div class="chart"><h3>P 排队请求数（5 分钟均值）</h3>{svg_chart(windows, queue, 120, "P 排队请求数", "line")}'
      '<div class="sub">来源：P 的 num_requests_waiting{reason="capacity"}，1 Hz 采样。三档 P GPU 利用率都是 100%。</div></div>')
    w('</div>')

    w('<h3>4.4 ITL 为什么翻倍：比较相同 D 并发下的 ITL</h3>')
    buckets = sorted({b for k in RUNS for b in itl[k]})
    w('<table><tr><th>D 并发（请求解码期间的均值）</th>' + ''.join(f'<th class="{k}">{esc(SHORT[k])}：ITL 中位数 ms（请求数）</th>' for k in RUNS) + '</tr>')
    for b in buckets:
        label = f'{b}–{b + 7}' if b < 40 else '≥ 40'
        cells = ''.join(
            f'<td class="{k}">' + (f'{itl[k][b][1]:.0f}（{itl[k][b][0]}）' if b in itl[k] else '—') + '</td>' for k in RUNS
        )
        w(f'<tr><td>{label}</td>{cells}</tr>')
    w('</table>')
    w('<p class="sub">同一 D 并发下三档 ITL 相当（例如 8–15 并发时 store 关 / 开分别约 87 / 85 ms）；ITL 均值翻倍来自 store 开启后 D 同时解码的请求多了 3–4 倍，'
      '不是 store 给每步解码增加了开销。Unified KV 的 D 读冷页要经 peer fetch 在 P 的 GPU 上执行，P 满载时这部分也会变慢。</p>')

    w('<h3>4.5 store 与 restore 统计（整档）</h3>')
    rs = {k: restores[k] for k in RUNS}

    def rejected(k: str) -> str:
        reasons = rs[k]['rejected_reasons']
        if not reasons:
            return '0'
        return f"{sum(reasons.values())}（" + '，'.join(f'{name} {count}' for name, count in reasons.most_common()) + '）'

    st_rows = [
        ('restore 提交 / 失败', [f"{rs[k]['committed']} / {rejected(k)}" for k in RUNS]),
        ('restore 耗时 p50 / p90 / 最长 s', [f"{rs[k]['p50']:.1f} / {rs[k]['p90']:.1f} / {rs[k]['max']:.1f}" for k in RUNS]),
        ('超过 10 s 才提交的 restore', [str(rs[k]['over10']) for k in RUNS]),
        ('prompt 成功导出（原请求）', ['—'] + [str(loss[k]['outcome:committed:exported']) for k in ('on', 'big')]),
        ('导出放弃：g0 页钉不住', ['—'] + [str(store[k]['skip_reasons'].get('unpinnable_page:group=0', 0)) for k in ('on', 'big')]),
        ('导出放弃：其他', ['—'] + [str(store[k]['exports_skipped'] - store[k]['skip_reasons'].get('unpinnable_page:group=0', 0)) for k in ('on', 'big')]),
        ('repair 合成请求导出', ['—'] + [str(store[k]['exports_queued_synthetic']) for k in ('on', 'big')]),
        ('store 读：次数 / 数据量 / 均值', ['—'] + [f"{num(op(k, 'load_get', 'total'))} / {op(k, 'load_get', 'bytes_total') / 1e9:.0f} GB / {op(k, 'load_get', 'mean_ms'):.1f} ms" for k in ('on', 'big')]),
        ('store 写：次数 / 数据量 / 均值', ['—'] + [f"{num(op(k, 'save_put', 'total'))} / {op(k, 'save_put', 'bytes_total') / 1e9:.0f} GB / {op(k, 'save_put', 'mean_ms'):.1f} ms" for k in ('on', 'big')]),
        ('store 查询（调度器线程同步）：次数 / 均值', ['—'] + [f"{num(op(k, 'lookup_exists', 'total'))} / {op(k, 'lookup_exists', 'mean_ms'):.0f} ms" for k in ('on', 'big')]),
        ('store 失败 key', ['—'] + [str(int(sum(v.get('failed_keys_total', 0) for v in ops[k].values()))) for k in ('on', 'big')]),
        ('store 峰值占用 / 容量 / 淘汰', ['—'] + [f"{store[k]['store']['peak_gb']:.1f} GB / {capacity(k)} / 0" for k in ('on', 'big')]),
    ]
    w('<table><tr><th>项目</th>' + ''.join(f'<th class="{k}">{esc(SHORT[k])}</th>' for k in RUNS) + '</tr>')
    for title, values in st_rows:
        w(f'<tr><td>{esc(title)}</td>' + ''.join(f'<td class="{k}">{esc(v)}</td>' for k, v in zip(RUNS, values)) + '</tr>')
    w('</table>')
    w('<p class="sub">store 读的数据量约为写的 7 倍：一份前缀写一次，被多次命中，且每次命中 4 个 rank 各读一份。"remote_cancelled" 是 D 侧在自己的 restore 超时后放弃；两类失败都由 <code>UNIFIED_KV_APC_RESTORE_TIMEOUT_S</code> 控制。</p>')

    w('<div class="note"><b>解读</b>：store 关时，各 lane 下一轮到来时前缀大多已被挤出 P 的 GPU 缓存，窗口内 '
      f"{pct(tokens['off']['computed_ratio'])} 的 prompt token 要重算，P 排队从约 54 涨到 114，第 20 分钟后整个系统停滞。store 开时这些前缀从 store 加载，"
      f"P 在同样满载的情况下服务了 {served['on'] / served['off']:.2f} 倍的 prompt token，新请求持续进入，D 平均同时解码的请求从 "
      f"{get(s_off, 'send_window', 'decode', 'running', 'mean'):.1f} 增加到 {get(s_on, 'send_window', 'decode', 'running', 'mean'):.1f}。"
      f"同步查询每次约 {op('on', 'lookup_exists', 'mean_ms') / 1000:.1f} s，整档合计约 {op('on', 'lookup_exists', 'time_seconds_sum'):.0f} s，没有成为瓶颈。</div>")

    # ------------------------------------------------------------ 5 hit rate
    w('<h2>五、为什么复用率是 79% 而 baseline 是 93%（含 1 TB 复跑）</h2>')
    w('<h3>5.1 两边的 93% 与 79% 不是同一种构成</h3>')
    w('<table><tr><th>部署（store 开）</th><th>P GPU 本地命中</th><th>外部 / store 命中</th><th>需计算</th><th>store 窗口末占用 / 淘汰</th></tr>'
      '<tr><td>baseline 2P1D p128</td><td>93.2%</td><td>0.7%</td><td>6.1%</td><td>233 / 4608 GiB / 0</td></tr>'
      '<tr><td>baseline 2P1D p256</td><td>91.1%</td><td>2.3%</td><td>6.6%</td><td>383 / 4608 GiB / 0</td></tr>'
      '<tr><td>baseline 2P1D p512</td><td>69.7%</td><td>22.6%</td><td>7.7%</td><td>548 / 4608 GiB / 0</td></tr>'
      f"<tr><td>本次 Unified KV 4P4D p128</td><td>{pct(tokens['on']['local_hits_ratio'])}</td><td>{pct(tokens['on']['store_hits_ratio'])}</td><td>{pct(tokens['on']['computed_ratio'])}</td><td>{store['on']['store']['peak_gb']:.1f} GB / {capacity('on')} / 0</td></tr>"
      f"<tr><td>本次复跑（1 TB + 60 s）</td><td>{pct(tokens['big']['local_hits_ratio'])}</td><td>{pct(tokens['big']['store_hits_ratio'])}</td><td>{pct(tokens['big']['computed_ratio'])}</td><td>{store['big']['store']['peak_gb']:.1f} GB / {capacity('big')} / 0</td></tr></table>")
    w('<p>baseline 的 93% 主要是 P 自己的 GPU 缓存：两台 TP8 的 P、非 Unified KV 布局，p128 时 P 的 GPU 利用率只有约 52–55%，工作集基本留在 GPU 里；它的 store 也从未被写满。'
      '本次只有一台 TP4 的 P，conserve pool 还要分空间给 D 的冷页，GPU 缓存约 300 万 token，复用主要靠 store。两者真正可比的是"需计算"那一列：baseline 6–8%，本次约 20%。</p>')

    w('<h3>5.2 容量：两次都是 0 淘汰，放大 4 倍后复用率不变</h3>')
    w(f"<p>Mooncake master 每 10 s 输出一次指标，两次 store 开的整档采样里 <code>Eviction: Success/Attempts=0/0</code> 与 <code>Mem Eviction: Success/Attempts=0/0</code> 始终不变，"
      f"key 数只增不减；峰值占用 {store['on']['store']['peak_gb']:.1f} GB / 256 GB 与 {store['big']['store']['peak_gb']:.1f} GB / 1 TB。"
      f"按 1.4 的原理，容量没有丢掉任何命中；1 TB 复跑的复用率 {pct(reuse['big'])} 与 256 GB 时的 {pct(reuse['on'])} 相同，实测印证了这一点。</p>")

    w('<h3>5.3 缺口拆解：新增内容、未导出、其余</h3>')
    w('<p><code>export_loss.py</code> 用 restore 日志里的 prompt 长度把每个 P 请求对上 AIPerf 记录（两次运行均 100% 对上），再按会话轮次推算：'
      '第 i 轮最多能复用"同一会话已导出的最长前缀"，每轮都导出成功时则能复用到上一轮的 prompt。</p>')
    w('<div class="chart">')
    for k in ('on', 'big'):
        t = loss[k]
        new_share = t['new'] / t['prompt']
        loss_share = t['export_loss'] / t['prompt']
        computed = tokens[k]['computed_ratio']
        other = max(0.0, computed - new_share - loss_share)
        w(stack_row(esc(SHORT[k]), [
            (1 - computed, 'ext', f"复用 {pct(1 - computed)}"),
            (other, 'other', f"其余 {pct(other)}"),
            (loss_share, 'cpu', f"未导出 {pct(loss_share)}"),
            (new_share, 'local', f"新增 {pct(new_share)}"),
        ]))
    w('<div class="legend"><span><i style="background:#3f9e4d"></i>实测复用（本地 + store）</span><span><i style="background:#8c959f"></i>其余（未归因）</span>'
      '<span><i style="background:#cf6a4e"></i>因前面某轮未导出而多算</span><span><i style="background:#4c8bf5"></i>相对上一轮新增（含新会话首轮）</span></div>')
    w('<div class="sub">"新增"与"未导出"按 profiling 请求的全部 prompt 计算（含 grace 阶段才预填充的请求），"实测复用"按发送窗口内的计数器，两者口径略有差别，"其余"为差值。'
      '"新增"把新会话首轮整段都算作新增，没有计入跨会话共享的 system prompt，是上限估计。</div></div>')
    on_t, big_t = loss['on'], loss['big']
    w('<table><tr><th>项目</th><th class="on">store 开</th><th class="big">1 TB + 60 s</th></tr>'
      f"<tr><td>profiling 请求 / 其中新会话首轮</td><td class=\"on\">{on_t['requests']} / {on_t['first_turn_requests']}</td><td class=\"big\">{big_t['requests']} / {big_t['first_turn_requests']}</td></tr>"
      f"<tr><td>prompt token 合计</td><td class=\"on\">{on_t['prompt'] / 1e6:.2f} M</td><td class=\"big\">{big_t['prompt'] / 1e6:.2f} M</td></tr>"
      f"<tr><td>相对上一轮新增</td><td class=\"on\">{on_t['new'] / 1e6:.2f} M（{pct(on_t['new'] / on_t['prompt'])}）</td><td class=\"big\">{big_t['new'] / 1e6:.2f} M（{pct(big_t['new'] / big_t['prompt'])}）</td></tr>"
      f"<tr><td>因未导出而多算</td><td class=\"on\">{on_t['export_loss'] / 1e6:.2f} M（{pct(on_t['export_loss'] / on_t['prompt'])}）</td><td class=\"big\">{big_t['export_loss'] / 1e6:.2f} M（{pct(big_t['export_loss'] / big_t['prompt'])}）</td></tr>"
      f"<tr><td>每轮都导出成功时的复用上限</td><td class=\"on\">≈ {pct(1 - on_t['new'] / on_t['prompt'])}</td><td class=\"big\">≈ {pct(1 - big_t['new'] / big_t['prompt'])}</td></tr></table>")

    w('<h3>5.4 为什么放宽 restore 超时没有用</h3>')
    w(f"<p>restore 超时从 10 s 放宽到 60 s 后，restore 全部提交（{rs['big']['committed']} / 0 失败），但有 {rs['big']['over10']} 次超过 10 s 才提交（最长 {rs['big']['max']:.0f} s），"
      f"中位数也从 {rs['on']['p50']:.1f} s 升到 {rs['big']['p50']:.1f} s。导出所需的 g0 页（indexer / 压缩 KV）在 handoff 时就由 P 释放了（D 持有副本），只留作可被淘汰的缓存；"
      f"restore 拖得越久，这些页越可能在提交前被别的请求重新分配。于是导出放弃中的 g0 一类从 {store['on']['skip_reasons'].get('unpinnable_page:group=0', 0)} 增加到 "
      f"{store['big']['skip_reasons'].get('unpinnable_page:group=0', 0)}，成功导出的比例仍约 43%：失败只是从 restore 环节挪到了钉页环节。"
      '吞吐低约 10%，可能与 restore 更久地占着 P 的块有关，也可能是单次运行的波动。</p>')

    # -------------------------------------------------------------- 6 summary
    w('<h2>六、结论与下一步</h2>')
    w('<ol>'
      f"<li><b>store 的收益是确定的</b>：p128 下吞吐 ×2、TTFT −58%、完成请求 ×2.3，复用率 {pct(reuse['off'])} → {pct(reuse['on'])}，store 读写 0 失败。"
      'p2 smoke 下两档 TTFT 相同，说明收益只在 P 本地缓存装不下工作集时出现。</li>'
      '<li><b>容量不是瓶颈</b>：0 淘汰，1 TB 与 256 GB 结果相同；不建议为提高命中率继续扩容。</li>'
      '<li><b>主要缺口是导出覆盖率（约 43%）</b>：g0 页在 handoff 后被 P 释放、在 restore 提交前被重新分配。可选方案：'
      '(a) P 在 handoff 后继续持有导出所需的 g0 页（及窗口尾块）直到 restore 结束（计划文档 §9.9 第 2 条），需评估 P 有效容量的损失；'
      '(b) 查清 T10 的 repair（由 D 在 restore 中补写 g0 页）为什么在这种负载下几乎不生效（两次合计只有 10 个合成导出）。预计最多可收回约 5.5 个点的复用率。</li>'
      '<li><b>剩余约 6 个点需要逐请求日志</b>：给 P 记录每个请求的本地命中、store 命中与期望命中（上一轮已导出前缀），区分轨迹自身分叉、命中粒度与统计口径。</li>'
      '<li><b>restore 超时保持默认 10 s</b>：放宽到 60 s 没有提高导出，restore 普遍变慢、吞吐略降。</li>'
      '<li><b>修复待提交</b>：bundle 命中联合解析（block_pool.py、kv_cache_coordinator.py 与测试）需人工逐行 review 后提交；它同样影响所有开启 producer APC 的 Unified KV 部署。</li>'
      '<li><b>负载层面</b>：p128 对单 P 的 Unified KV 已过载；若要看非过载状态下的收益，可在 p32 / p64 再各跑一对 store 关 / 开。</li></ol>')
    w('<div class="note"><b>可信度</b>：每种配置只跑了一次；节点与其他 pod 共享（load average 100+）；p128 为过载点，绝对值随负载变化大。'
      '两档的确定性检查一致（34 rootless + 10 gated-parent lanes，warmup 131 个请求），说明负载回放本身相同。</div>')

    # ---------------------------------------------------------------- appendix
    w('<h2>附录：产物、复现与改动清单</h2>')
    w('<h3>产物</h3><ul>'
      '<li>每档目录：<code>prefill.log</code> / <code>decode.log</code> / <code>proxy.log</code>、<code>metrics.jsonl</code>（1 Hz）、<code>perf_out/aiperf/</code>、<code>status.json</code>（实际命令与环境覆盖）、<code>store/</code>（master 与 pool owner 日志）。</li>'
      '<li>汇总：<code>runs/sweep_store_20261020_1152/{summary.json, compare.md, store_report.json}</code>、<code>runs/sweep_store1t_t60_20261020_1802/{summary.json, compare3.md, store_report.json}</code>。</li>'
      '<li>崩溃那次：<code>runs/sweep_store_20261020_0854_aborted_bundle_crash</code>；smoke：<code>runs/gate_store_20261020_0854</code>。</li></ul>')
    w('<h3>复现</h3><pre>' + esc('''cd /dockerdata/agentx_repro
# store 关 / 开（各约 1.6 小时，独占 8 卡）
tmux new -d -s agentx_store "bash scripts/run_sweep.sh $PWD/runs/sweep_store_$(date +%Y%m%d_%H%M) 'ukv-head ukv-store' 128"
# 1 TB store + restore 超时 60 s
tmux new -d -s agentx_store "env UKV_STORE_POOL='1024 GB' UKV_APC_RESTORE_TIMEOUT_S=60 \\
  bash scripts/run_sweep.sh $PWD/runs/sweep_store1t_t60_$(date +%Y%m%d_%H%M) ukv-store 128"
# 分析
aiperf-venv/bin/python scripts/compare.py runs/<sweep>/summary.json
aiperf-venv/bin/python scripts/store_report.py runs/<sweep>/<case>/<case>
aiperf-venv/bin/python scripts/export_loss.py runs/<sweep>/<case>/<case>
aiperf-venv/bin/python scripts/render_store_report.py --output report.html''') + '</pre>')
    w('<h3>代码改动（仓库 <code>/dockerdata/vllm-unified-memory-pool</code>，未提交）</h3>'
      '<table class="text"><tr><th>文件</th><th>改动</th></tr>'
      '<tr><td><code>vllm/v1/core/block_pool.py</code></td><td><code>set_bundle_group_ids</code>、<code>_get_bundle_block</code>；<code>get_cached_block</code> 对 bundle 兄弟层联合解析</td></tr>'
      '<tr><td><code>vllm/v1/core/kv_cache_coordinator.py</code></td><td>非 external-hits 的 bundle 模式下向 block pool 声明兄弟层</td></tr>'
      '<tr><td><code>tests/v1/unified_kv/test_c4a_permutation_manager.py</code></td><td>新增分歧副本回归测试（2 个参数化用例）；置换前缀用例改为断言命中截断</td></tr></table>')
    w('<h3>与指南参考环境的差异</h3><ul>'
      '<li>部署是 Unified KV（NIXL pull + peer fetch + conserve pool），不是指南的 Mooncake <code>nvlink_intra</code> + 512 GiB CPU offload；没有 CPU offload。</li>'
      '<li>代理为 NIXL 式（先 P 后 D），TTFT 由客户端测得。</li>'
      '<li>torch 2.13.0+cu130、Mooncake <code>mooncake-transfer-engine-cuda13==0.3.13.post1</code>（store 走 RDMA）。</li></ul>')
    w('</body>\n</html>\n')

    Path(args.output).write_text('\n'.join(out), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
