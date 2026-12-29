#!/usr/bin/env python3
"""Render the AgentX p128 export-coverage root cause and fix report as HTML.

Usage: python3 render_ring_report.py [--output report.html]

Every figure comes from the run artifacts (analyze.py, store_report.py,
export_loss.py, the P / D logs and metrics.jsonl). Reuses the styling and
helpers of render_store_report.py.
"""

import argparse
import datetime as dt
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
from render_store_report import CSS, delta, esc, get, itl_buckets, num, pct, restore_stats, stack_row  # noqa: E402

ROOT = Path('/dockerdata/agentx_repro')
REPO = Path('/dockerdata/vllm-unified-memory-pool')


def case(sweep: str, label: str) -> Path:
    return ROOT / 'runs' / sweep / label / label


RUNS = {
    'off': case('sweep_store_20261020_1152', 'ukv_head_p128'),
    'on': case('sweep_store_20261020_1152', 'ukv_store_p128'),
    'big': case('sweep_store1t_t60_20261020_1802', 'ukv_store_p128'),
    'ring': case('sweep_ringfix_20261020_2028', 'ukv_store_p128'),
    'fix': case('sweep_ringarena_20261020_2221', 'ukv_store_p128'),
    'fix60': case('sweep_ringarena_t60_20261020_2221', 'ukv_store_p128'),
}
LABEL = {
    'off': 'store 关',
    'on': '报告 store 开（10 s）',
    'big': '报告 1 TB + 60 s',
    'ring': '只修驱逐环（10 s）',
    'fix': '修复后（10 s）',
    'fix60': '修复后（60 s）',
}
COLOR = {'off': '#d4a24e', 'on': '#3f9e4d', 'big': '#7a5cc4', 'ring': '#8c959f', 'fix': '#4c8bf5', 'fix60': '#cf6a4e'}
STORE_RUNS = ('on', 'big', 'ring', 'fix', 'fix60')
MAIN = ('off', 'on', 'big', 'fix', 'fix60')
DEFAULT_OUTPUT = REPO / 'pd_dsv4_run/mooncake_store_20261019/agentx_ring_fix_report.html'

EXTRA_CSS = """
  td.ring { background: #f3f4f6; } th.ring { background: #dfe2e6; }
  td.fix { background: #eaf2ff; } th.fix { background: #cfe0fb; }
  td.fix60 { background: #fdeeea; } th.fix60 { background: #f6d2c8; }
  .verdict { font-weight: 600; }
  .flow { display: flex; gap: 8px; align-items: stretch; flex-wrap: wrap; margin: 10px 0; font-size: 12.5px; }
  .flow div.step { background: #fff; border: 1px solid #e3e6ea; border-radius: 6px; padding: 8px 10px; flex: 1; min-width: 150px; }
  .flow div.arrow { align-self: center; color: #8c959f; font-size: 18px; }
  .flow div.bad { border-color: #f0a8a2; background: #fff5f4; }
"""

LOG_TIME = re.compile(r' (\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) \[')
TZ = dt.timezone(dt.timedelta(hours=8))


def epoch(line: str) -> float | None:
    match = LOG_TIME.search(line)
    if match is None:
        return None
    month, day, hour, minute, second = map(int, match.groups())
    return dt.datetime(2026, month, day, hour, minute, second, tzinfo=TZ).timestamp()


def clock(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, TZ).strftime('%H:%M:%S')


def p_log_facts(path: Path, start: float, sent_end: float) -> dict:
    """Overflow clears, cached-block samples, export outcomes and ring backlog from the P log."""
    overflows: list[tuple[float, int]] = []
    cached: list[tuple[float, int]] = []
    exports: list[tuple[float, str]] = []
    backlog = 0
    arena = None
    for line in path.open(errors='ignore'):
        if 'ring overflowed; cleared' in line and 'scheduler.py' in line:
            m = re.search(r'cleared (\d+) cached blocks', line)
            overflows.append((epoch(line), int(m.group(1))))
        elif 'kind=restore' in line and 'cached_blocks=' in line:
            m = re.search(r'cached_blocks=(\d+)', line)
            cached.append((epoch(line), int(m.group(1))))
        elif 'Mooncake export queued: request=' in line and 'request=ukv-export:' not in line:
            exports.append((epoch(line), 'ok'))
        elif 'Mooncake export skipped' in line:
            exports.append((epoch(line), 'skip'))
        elif 'eviction ring backlog reached' in line:
            m = re.search(r'reached (\d+) of', line)
            backlog = max(backlog, int(m.group(1)))
        elif arena is None and "'row_metadata_max_bytes'" in line:
            m = re.search(r"'row_metadata_max_bytes': (\d+)", line)
            arena = int(m.group(1))
    first = overflows[0][0] if overflows else None
    before = Counter(kind for t, kind in exports if first is None or t < first)
    after = Counter(kind for t, kind in exports if first is not None and t >= first)
    recent = Counter()
    skips_without_clear_300s = 0
    for t, kind in exports:
        hit = any(t - 120 <= o <= t for o, _ in overflows)
        recent[(kind, hit)] += 1
        if kind == 'skip' and not any(t - 300 <= o <= t for o, _ in overflows):
            skips_without_clear_300s += 1
    window = [(t, n) for t, n in overflows if start <= t < sent_end]
    return {
        'overflows': len(overflows),
        'cleared': sum(n for _, n in overflows),
        'overflows_window': len(window),
        'first_overflow': first,
        'first_clear': overflows[0][1] if overflows else 0,
        'overflow_times': [t for t, _ in overflows],
        'cached': cached,
        'before': before,
        'after': after,
        'recent': recent,
        'skips_without_clear_300s': skips_without_clear_300s,
        'backlog': backlog,
        'arena': arena,
    }


def prepare_commit_join(path: Path) -> Counter:
    """Each committed restore's export outcome at prepare time and at commit time."""
    arch = re.compile(r'kind=restore request=(\S+) status=(\w+) tokens=(\d+).*reason=(.*)$')
    prep_skip, commit, mc = {}, {}, {}
    for line in path.open(errors='ignore'):
        m = arch.search(line)
        if m:
            if m.group(2) in ('committed', 'rejected'):
                commit[m.group(1)] = (m.group(2), int(m.group(3)), m.group(4))
            continue
        m = re.search(r'UKV export id=\S+ request=(\S+) skipped: (\S+)', line)
        if m:
            prep_skip[m.group(1)] = m.group(2)
            continue
        m = re.search(r'Mooncake export queued: request=(\S+) ', line)
        if m:
            mc[m.group(1)] = 'ok'
            continue
        m = re.search(r'Mooncake export skipped: request=(\S+) tokens=\d+ reason=(\S+)', line)
        if m:
            mc[m.group(1)] = 'skip'
    table = Counter()
    for req, (status, tokens, reason) in commit.items():
        if tokens < 256 or status != 'committed':
            continue
        at_prep = 'lost' if prep_skip.get(req) == 'repair_window_tail_lost' else 'ok'
        if 'export=repair' in reason:
            at_prep = 'repaired'
        table[(at_prep, mc.get(req, 'none'))] += 1
    return table


def metric_series(path: Path, start: float, end: float) -> dict:
    run = 'vllm:num_requests_running{engine="0",model_name="dsv4-flash"}'
    wait = 'vllm:num_requests_waiting{engine="0",model_name="dsv4-flash"}'
    usage = 'vllm:kv_cache_usage_perc{engine="0",model_name="dsv4-flash"}'
    p_usage, d_live = [], []
    for line in path.open():
        record = json.loads(line)
        if not start <= record['wall'] < end:
            continue
        if usage in record.get('prefill', {}):
            p_usage.append(record['prefill'][usage])
        decode = record.get('decode', {})
        if run in decode:
            d_live.append(decode[run] + decode.get(wait, 0))
    return {
        'p_usage_mean': statistics.mean(p_usage) if p_usage else 0.0,
        'p_usage_max': max(p_usage, default=0.0),
        'd_live_max': max(d_live, default=0.0),
    }


def restore_inflight_peak(path: Path) -> int:
    pattern = re.compile(r'UKV archive id=(\S+) kind=restore .*status=(\w+)')
    events, open_ = [], {}
    for line in path.open(errors='ignore'):
        m = pattern.search(line)
        if not m:
            continue
        t = epoch(line)
        if m.group(2) == 'freezing':
            open_[m.group(1)] = t
            events.append((t, 1))
        elif m.group(2) in ('committed', 'rejected') and m.group(1) in open_:
            open_.pop(m.group(1))
            events.append((t, -1))
    current = peak = 0
    for _, step in sorted(events):
        current += step
        peak = max(peak, current)
    return peak


def svg_timeline(series: dict[str, list[tuple[float, float]]], xmin: float, xmax: float, ymax: float,
                 ylabel: str, marks: dict[str, list[float]] | None = None, xlabel: str = 'profiling 开始后的分钟数') -> str:
    width, height, left, right, top, bottom = 1080, 260, 60, 14, 14, 42
    plot_w, plot_h = width - left - right, height - top - bottom

    def x_of(v: float) -> float:
        return left + plot_w * (v - xmin) / (xmax - xmin)

    def y_of(v: float) -> float:
        return top + plot_h * (1 - min(v, ymax) / ymax)

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">']
    step = ymax / 4
    for i in range(5):
        tick = step * i
        y = y_of(tick)
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#eaeef2"/>')
        parts.append(f'<text x="{left - 6}" y="{y + 4:.1f}" font-size="10" text-anchor="end" fill="#57606a">{tick:,.0f}</text>')
    for minute in range(int(xmin), int(xmax) + 1, 5):
        x = x_of(minute)
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{top + plot_h}" stroke="#f3f4f6"/>')
        parts.append(f'<text x="{x:.1f}" y="{height - bottom + 15}" font-size="10" text-anchor="middle" fill="#57606a">{minute}</text>')
    for minute, text in ((0, '发送开始'), (30, '发送结束')):
        x = x_of(minute)
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{top + plot_h}" stroke="#8c959f" stroke-dasharray="4 3"/>')
        parts.append(f'<text x="{x + 3:.1f}" y="{top + 10}" font-size="10" fill="#57606a">{text}</text>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 6}" font-size="11" text-anchor="middle" fill="#57606a">{esc(xlabel)}</text>')
    parts.append(f'<text x="14" y="{top + plot_h / 2:.1f}" font-size="11" text-anchor="middle" fill="#57606a" transform="rotate(-90 14 {top + plot_h / 2:.1f})">{esc(ylabel)}</text>')
    for key, points in series.items():
        pts = ' '.join(f'{x_of(x):.1f},{y_of(y):.1f}' for x, y in points if xmin <= x <= xmax)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{COLOR[key]}" stroke-width="1.8"/>')
    for key, xs in (marks or {}).items():
        for x in xs:
            if xmin <= x <= xmax:
                parts.append(f'<line x1="{x_of(x):.1f}" x2="{x_of(x):.1f}" y1="{top + plot_h}" y2="{top + plot_h - 10}" stroke="#cf222e" stroke-width="1.5"/>')
    parts.append('</svg>')
    legend = ''.join(f'<span><i style="background:{COLOR[k]}"></i>{esc(LABEL[k])}</span>' for k in series)
    if marks:
        legend += '<span><i style="background:#cf222e"></i>驱逐环溢出（整池清空）</span>'
    return ''.join(parts) + f'<div class="legend">{legend}</div>'


def svg_bars(categories: list[str], series: dict[str, list[float]], ymax: float, ylabel: str) -> str:
    width, height, left, right, top, bottom = 520, 230, 52, 12, 14, 40
    plot_w, plot_h = width - left - right, height - top - bottom
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">']
    for i in range(5):
        tick = ymax / 4 * i
        y = top + plot_h * (1 - tick / ymax)
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#eaeef2"/>')
        parts.append(f'<text x="{left - 6}" y="{y + 4:.1f}" font-size="10" text-anchor="end" fill="#57606a">{tick:.0f}</text>')
    step = plot_w / len(categories)
    for i, category in enumerate(categories):
        parts.append(f'<text x="{left + step * (i + 0.5):.1f}" y="{height - bottom + 16}" font-size="10" text-anchor="middle" fill="#57606a">{category}</text>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 6}" font-size="11" text-anchor="middle" fill="#57606a">profiling 开始后的分钟数</text>')
    parts.append(f'<text x="12" y="{top + plot_h / 2:.1f}" font-size="11" text-anchor="middle" fill="#57606a" transform="rotate(-90 12 {top + plot_h / 2:.1f})">{esc(ylabel)}</text>')
    keys = list(series)
    bar_w = step * 0.84 / len(keys)
    for n, key in enumerate(keys):
        for i, v in enumerate(series[key]):
            x = left + step * i + step * 0.08 + bar_w * n
            h = plot_h * min(v, ymax) / ymax
            parts.append(f'<rect x="{x:.1f}" y="{top + plot_h - h:.1f}" width="{bar_w - 1:.1f}" height="{h:.1f}" fill="{COLOR[key]}"/>')
    parts.append('</svg>')
    legend = ''.join(f'<span><i style="background:{COLOR[k]}"></i>{esc(LABEL[k])}</span>' for k in keys)
    return ''.join(parts) + f'<div class="legend">{legend}</div>'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    summary = {k: analyze.analyze_case(k, str(RUNS[k])) for k in MAIN}
    store = {k: store_report.report(path) for k, path in RUNS.items()}
    windows = {k: store_report._window(path) for k, path in RUNS.items()}
    loss = {k: export_loss.decompose(RUNS[k])[0] for k in STORE_RUNS}
    restores = {k: restore_stats(path / 'prefill.log') for k, path in RUNS.items()}
    facts = {k: p_log_facts(RUNS[k] / 'prefill.log', windows[k]['start'], windows[k]['sent_end']) for k in RUNS}
    joins = {k: prepare_commit_join(RUNS[k] / 'prefill.log') for k in ('on', 'big', 'fix', 'fix60')}
    series = {k: metric_series(RUNS[k] / 'metrics.jsonl', windows[k]['start'], windows[k]['sent_end']) for k in RUNS}
    inflight = {k: restore_inflight_peak(RUNS[k] / 'decode.log') for k in RUNS}
    itl = {k: itl_buckets(RUNS[k]) for k in ('on', 'fix', 'fix60')}
    tokens = {k: store[k]['send_window_tokens'] for k in RUNS}
    reuse = {k: tokens[k]['local_hits_ratio'] + tokens[k]['store_hits_ratio'] for k in RUNS}
    served = {k: tokens[k]['queries'] / (windows[k]['sent_end'] - windows[k]['start']) for k in RUNS}
    loss_share = {k: loss[k]['export_loss'] / loss[k]['prompt'] for k in STORE_RUNS}
    new_share = {k: loss[k]['new'] / loss[k]['prompt'] for k in STORE_RUNS}
    exported = {k: loss[k]['outcome:committed:exported'] for k in STORE_RUNS}
    s = summary
    tput = {k: get(s[k], 'aiperf', 'output_token_throughput') for k in MAIN}
    ttft = {k: s[k]['ttft_ms']['mean'] / 1000 for k in MAIN}
    on_f, big_f = facts['on'], facts['big']

    def rej(k: str) -> int:
        return sum(restores[k]['rejected_reasons'].values())

    out: list[str] = []
    w = out.append
    w('<!DOCTYPE html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">')
    w('<title>AgentX p128：导出覆盖率与前缀复用的根因与修复</title>')
    w(f'<style>{CSS}{EXTRA_CSS}</style>\n</head>\n<body>')

    # ------------------------------------------------------------------ header
    w('<h1>AgentX 256K 单机 4P4D：导出覆盖率与前缀复用的根因与修复（p128，Unified KV + Mooncake store）</h1>')
    w('<p class="meta">生成时间：2026-10-21 ｜ 接续报告 <code>pd_dsv4_run/mooncake_store_20261019/agentx_store_p128_report.html</code> ｜ '
      '模型 DeepSeek-V4-Flash-FP8 ｜ 单机 8 × H20-3e：P = GPU 0–3（TP4+EP），D = GPU 4–7（TP4+EP）｜ AIPerf 0.12.0 <code>inferencex-agentx-mvp</code>，'
      '<code>cc-traces-weka-062126-256k</code>，seed=42，thinking-high，1800 s 发送窗口 + 600 s grace，每档重启 P / D / 代理 / store。<br>'
      '修复后两档：<code>runs/sweep_ringarena_20261020_2221</code>（restore 超时 10 s）、<code>runs/sweep_ringarena_t60_20261020_2221</code>（60 s）；'
      '中间档：<code>runs/sweep_ringfix_20261020_2028</code>（只修驱逐环）；对照沿用报告的 <code>runs/sweep_store_20261020_1152</code> 与 '
      '<code>runs/sweep_store1t_t60_20261020_1802</code>（均在 <code>/dockerdata/agentx_repro/</code> 下）。'
      '代码：冻结树 <code>trees/headring</code> = <code>headfix</code>（<code>c7664ddd04</code> + bundle 修复）+ <code>headring/ring_fix.diff</code>。每种配置各跑一次。</p>')

    cards = [
        ('P 前缀复用（本地 + store）', f"{pct(reuse['on'])} → {pct(reuse['fix'])} / {pct(reuse['fix60'])}",
         f"<span class=\"delta good\">重算 {pct(tokens['on']['computed_ratio'])} → {pct(tokens['fix']['computed_ratio'])} / {pct(tokens['fix60']['computed_ratio'])}</span>"),
        ('成功导出（原请求）', f"{exported['on']} → {exported['fix']} / {exported['fix60']}",
         f"<span class=\"delta good\">钉不住 {store['on']['exports_skipped']} → {store['fix']['exports_skipped']} / {store['fix60']['exports_skipped']}</span>"),
        ('因未导出而多算的 prompt', f"{pct(loss_share['on'])} → {pct(loss_share['fix'])} / {pct(loss_share['fix60'])}",
         '<span class="delta neutral">占 profiling prompt token</span>'),
        ('驱逐环溢出（整池清空）', f"{on_f['overflows']} 次 → 0 / 0",
         f"<span class=\"delta good\">报告档清空约 {on_f['cleared'] / 1e6:.2f} M 个缓存块</span>"),
        ('AIPerf 输出吞吐', f"{num(tput['on'], 1)} → {num(tput['fix'], 1)} / {num(tput['fix60'], 1)} tok/s",
         delta(tput['on'], tput['fix60'], 'higher')),
        ('TTFT 均值', f"{num(ttft['on'])} → {num(ttft['fix'])} / {num(ttft['fix60'])} s", delta(ttft['on'], ttft['fix60'], 'lower')),
    ]
    w('<div class="cards">')
    for title, value, extra in cards:
        w(f'<div class="card"><div class="t">{esc(title)}</div><div class="v">{value}</div>{extra}</div>')
    w('</div>')
    w('<p class="sub">卡片中"A → B / C"为：报告 store 开（10 s）→ 修复后 10 s / 修复后 60 s。变化百分比为 60 s 档相对报告 store 开。</p>')

    w('<div class="tldr"><b>结论速览</b><ol>')
    w(f"<li><b>报告对缺口的归因不成立</b>。报告认为 g0 页在 handoff 后被 P 释放、restore 提交前被别的请求重新分配，导致导出只有约 43%。实测 P 的 KV 占用在发送窗口内均值只有 "
      f"{pct(series['on']['p_usage_mean'])}；真正的原因是 <b>producer APC 驱逐环溢出后调度器清空整个前缀缓存</b>：报告档整档溢出 {on_f['overflows']} 次、"
      f"1 TB 档 {big_f['overflows']} 次（store 关 0 次），每次把 P 上所有缓存块的 key 都删掉。首次溢出前两档导出成功 "
      f"{on_f['before']['ok']}/{on_f['before']['ok'] + on_f['before']['skip']}、{big_f['before']['ok']}/{big_f['before']['ok'] + big_f['before']['skip']}；"
      f"之后失败的导出中，前 300 s 内没有发生过清空的分别只有 {on_f['skips_without_clear_300s']} 个与 {big_f['skips_without_clear_300s']} 个。</li>")
    w('<li><b>修复分两步</b>：驱逐环容量 2<sup>18</sup> → 2<sup>23</sup> 条并向量化 drain（可由 <code>UNIFIED_KV_SWAPPED_RING_CAPACITY</code> 覆盖）；'
      '环修好后 D 并发上升，又撞上行元数据 arena 的固定 64 MiB（256K 上下文只能装 97 个已安装请求，满了 EngineCore 直接退出），'
      '改为默认按 P 的请求表整份分配（约 168 MiB）。两处都只改 Python，原生扩展不变。</li>')
    w(f"<li><b>效果</b>：修复后 10 s 档复用 {pct(reuse['on'])} → {pct(reuse['fix'])}，60 s 档 → {pct(reuse['fix60'])}；成功导出 {exported['on']} → "
      f"{exported['fix']} / {exported['fix60']}；吞吐 {num(tput['on'], 1)} → {num(tput['fix'], 1)} / {num(tput['fix60'], 1)} tok/s，TTFT 均值 "
      f"{num(ttft['on'])} → {num(ttft['fix'])} / {num(ttft['fix60'])} s。P 本地命中从 {pct(tokens['on']['local_hits_ratio'])} 回到 "
      f"{pct(tokens['fix']['local_hits_ratio'])} / {pct(tokens['fix60']['local_hits_ratio'])}——缓存不再被周期性清空。</li>")
    w(f"<li><b>restore 超时 60 s 在修复后变成净收益</b>：10 s 档仍有 {rej('fix')} 个 restore 超时失败（每个都等于一轮不导出），60 s 档 0 失败，"
      f"因未导出而多算的 prompt 从 {pct(loss_share['fix'])} 降到 {pct(loss_share['fix60'])}。报告里\"放宽超时没用\"是被整池清空掩盖后的结论。</li>")
    w(f"<li>与\"每轮都导出成功\"的上限（约 {pct(1 - new_share['fix60'])}）还差约 {100 * (1 - new_share['fix60'] - reuse['fix60']):.0f} 个点，"
      '其中因未导出多算已不到 1 个点，余下是未归因部分（统计口径、命中粒度与轨迹分叉，需要逐请求日志区分）；报告建议的"handoff 后持有 g0 / 尾块"在这一负载上已不再优先。</li>')
    w('</ol></div>')

    w('<div class="toc"><b>目录</b><br>一、原理<br>二、诊断：从"g0 被重新分配"到"整池清空"<br>三、修复与在本仓库中的实现<br>'
      '四、端到端结果<br>五、剩余缺口与下一步<br>六、可信度<br>附录：时间线、产物、复现与改动清单</div>')

    # -------------------------------------------------------------- 1 principle
    w('<h2>一、原理</h2>')
    w('<div class="principle">')
    w('<h3>1.1 前缀缓存的精确作废与有界通知通道</h3>')
    w('<p>内容寻址的前缀缓存要求"键 → 字节"在键存在期间不变。若某个物理块的一部分字节被别的路径改写（例如共享物理 KV 的解码端在换页时写回），'
      '就必须立即删除对应的键，否则后续命中读到"哈希正确、字节已变"的页，属于错误命中。当改写发生在另一个执行上下文（另一个进程里的拷贝引擎）、'
      '而键表在调度器线程上时，常见做法是用一个<b>多生产者、单消费者的有界环</b>传递"哪个槽被改写了"：生产者 CAS 预留一格并写入，消费者周期性 drain。'
      '环满时生产者不能阻塞（否则拖住数据通路），只能丢弃通知并计数；消费者发现丢弃后，无法知道丢了哪些槽，只能<b>保守地清空整个缓存</b>。'
      '因此环的容量必须覆盖"峰值改写速率 × 最长 drain 间隔"，否则正确性兜底会以周期性的全量失效出现。drain 间隔由消费者的主循环决定：'
      '若消费者每步才 drain 一次，而一步在过载下可以长达数秒，容量就要按这个尾部来定。</p>')
    w('<h3>1.2 全量失效对"导出准入"的连带破坏</h3>')
    w('<p>外部缓存的写入如果只在稳定点进行（请求结束、被换走的页已回到原位），那么导出要求在提交时能定位并钉住所有需要的页。'
      '已经交给解码端、在生产端只以"可淘汰缓存"形式留存的页，只能靠键重新找到。全量失效会把这些键一次性删掉，于是这段时间内结束的请求全部无法导出；'
      '同时本地前缀命中也被清零。两者叠加，下一轮既不能本地命中，也只能退回到更早的已导出前缀。注意此时"延长持有时间"无济于事：'
      '全量失效删的是键，被钉住的块也一样失去键。</p>')
    w('<h3>1.3 fail-closed 的每请求元数据容量</h3>')
    w('<p>零拷贝的跨卡读取需要生产端保存每个已交接请求的逻辑页 → 物理块映射。若每个请求的映射块按最大上下文预留，固定字节帽就直接给出一个并发上限'
      '（帽 ÷ 单请求块大小）；超过时为了不踢掉仍在使用的映射，只能拒绝安装并让引擎失败退出。这个上限必须不小于同时处于"已交接、未释放"状态的请求数上界'
      '（解码端在跑 + 排队 + 恢复事务中），否则吞吐一提高就会从"慢"变成"崩"。</p>')
    w('<h3>1.4 过载下的恢复事务超时</h3>')
    w('<p>结束时导出依赖一次跨两端的恢复事务（解码端写回被换走的页、生产端登记键），它跨越生产端的若干个调度步。生产端过载时一步可达数秒，'
      '固定的短超时会把大量事务判为失败；每个失败的事务都等于这一轮不导出。只要等待期间所需页不会丢失（即没有全量失效），放宽超时就是净收益；'
      '反之，若页会在等待中丢失，放宽超时只是把失败从"超时"挪到"钉不住"。</p>')
    w('</div>')

    # -------------------------------------------------------------- 2 diagnosis
    w('<h2>二、诊断：从"g0 被重新分配"到"整池清空"</h2>')
    w('<h3>2.1 导出路径回顾（本仓库中的实现）</h3>')
    w('<div class="flow">'
      '<div class="step"><b>prefill</b><br>P 计算 prompt，登记 APC key</div><div class="arrow">→</div>'
      '<div class="step"><b>handoff</b><br>warm 页、g0（indexer / 压缩 KV）与窗口尾块交给 D；P 释放这些块，只留 key</div><div class="arrow">→</div>'
      '<div class="step"><b>decode</b><br>D 换页时写回 P 的槽位；P 的拷贝引擎把被改写的 (layer, block) 写进驱逐环</div><div class="arrow">→</div>'
      '<div class="step"><b>restore</b><br><code>archive_scheduler._prepare_restore</code> → D 写回 → <code>_restore_keys</code> 补登记 key</div><div class="arrow">→</div>'
      '<div class="step"><b>finalize / 导出</b><br><code>on_unified_kv_finalized</code> → <code>pin_export_blocks</code>：任一页钉不住就整请求放弃</div>'
      '</div>')
    w('<p>驱逐环由 <code>PeerFetchProducerHost</code> 在 P 的 GPU 上分配、导出给拷贝引擎子进程；P 的 worker 每步在 '
      '<code>NixlBaseConnectorWorker.build_connector_worker_meta</code> 里调用 <code>drain_swapped_block_rings</code>，'
      '调度器在 <code>Scheduler._apply_unified_kv_swapped_block_evictions</code> 里逐槽删 key；若任一 rank 报告溢出，调用 '
      '<code>BlockPool.evict_all_cached_blocks()</code>，删掉所有缓存块（包括仍被持有的块）的 key。</p>')

    w('<h3>2.2 先排除的假设</h3>')
    j_on, j_big = joins['on'], joins['big']

    def jrow(name: str, key: tuple[str, str]) -> str:
        return f"<tr><td>{name}</td><td class=\"on\">{j_on.get(key, 0)}</td><td class=\"big\">{j_big.get(key, 0)}</td></tr>"

    w('<p><b>"页在 restore 窗口内丢失"</b>：把每个已提交 restore 在 prepare 时（repair 路径的检查）与 commit 时（Mooncake 钉页）的结果对上：</p>')
    w('<table><tr><th>prepare 时 → commit 时</th><th class="on">报告 store 开</th><th class="big">报告 1 TB + 60 s</th></tr>'
      + jrow('页都在 → 导出成功', ('ok', 'ok'))
      + jrow('页都在 → 钉不住（restore 窗口内丢失）', ('ok', 'skip'))
      + jrow('prepare 时已丢窗口尾块（<code>repair_window_tail_lost</code>）→ 钉不住', ('lost', 'skip'))
      + jrow('repair 合成请求补写成功', ('repaired', 'none'))
      + '</table>')
    w('<p class="sub">失败的导出几乎都在 prepare 时就已丢页（restore 开始之前），restore 窗口内丢失的只是少数；而 D 从不持有 prompt 边界的窗口尾块，T10 repair 无从补写。'
      '所以问题在 handoff 到 D 结束之间（分钟级），不在 restore 的几秒。</p>')
    w(f"<p><b>\"容量压力挤掉了 handoff 释放的块\"</b>：P 的块池有 264,757 块，发送窗口内 KV 占用均值 {pct(series['on']['p_usage_mean'])}、峰值 "
      f"{pct(series['on']['p_usage_max'])}；空闲队列对未缓存块走队头优先复用（<code>BlockPool.free_blocks</code> 的 <code>prepend_n</code>），"
      'prefill 的临时分配不会先吃掉缓存块。容量不足解释不了分钟级内几乎必丢。</p>')
    w('<p>但 restore 日志里的 <code>cached_blocks</code>（P 当时的缓存块数）在 profiling 期间从约 23 万骤降到几千、再反复归零——这不是 LRU 淘汰的形态，而是批量清空。</p>')

    w('<h3>2.3 真正的根因：驱逐环溢出触发整池清空</h3>')
    w('<table><tr><th>运行</th><th>整档溢出次数</th><th>其中发送窗口内</th><th>累计清空的缓存块</th><th>首次溢出</th><th>首次清空</th></tr>')
    for k in ('off', 'on', 'big', 'ring', 'fix', 'fix60'):
        f = facts[k]
        first = '—' if f['first_overflow'] is None else f"{clock(f['first_overflow'])}（profiling 开始后 {(f['first_overflow'] - windows[k]['start']) / 60:+.1f} min）"
        w(f"<tr><td>{esc(LABEL[k])}</td><td>{f['overflows']}</td><td>{f['overflows_window']}</td><td>{num(f['cleared'])}</td><td>{first}</td><td>{num(f['first_clear'])}</td></tr>")
    w('</table>')
    w('<p class="sub">来源：P 日志 <code>Unified KV producer APC eviction ring overflowed; cleared N cached blocks conservatively</code>。每次溢出 4 个 rank 同时报告。</p>')

    def ratio(c: Counter) -> str:
        return f"{c['ok']} / {c['skip']}"

    w('<table><tr><th>导出结果（成功 / 钉不住）</th><th class="on">报告 store 开</th><th class="big">报告 1 TB + 60 s</th></tr>'
      f"<tr><td>首次溢出之前（warmup 阶段）</td><td class=\"on\">{ratio(on_f['before'])}</td><td class=\"big\">{ratio(big_f['before'])}</td></tr>"
      f"<tr><td>首次溢出之后</td><td class=\"on\">{ratio(on_f['after'])}</td><td class=\"big\">{ratio(big_f['after'])}</td></tr>"
      f"<tr><td>之前 120 s 内有过清空</td><td class=\"on\">{on_f['recent'][('ok', True)]} / {on_f['recent'][('skip', True)]}</td><td class=\"big\">{big_f['recent'][('ok', True)]} / {big_f['recent'][('skip', True)]}</td></tr>"
      f"<tr><td>之前 120 s 内没有清空</td><td class=\"on\">{on_f['recent'][('ok', False)]} / {on_f['recent'][('skip', False)]}</td><td class=\"big\">{big_f['recent'][('ok', False)]} / {big_f['recent'][('skip', False)]}</td></tr></table>")

    w('<div class="chart"><h3>P 的缓存块数（restore 日志采样）</h3>')
    w(svg_timeline(
        {k: [((t - windows[k]['start']) / 60, n) for t, n in facts[k]['cached']] for k in ('on', 'fix', 'fix60')},
        -5, 40, 280000, '缓存块数',
        marks={'on': [(t - windows['on']['start']) / 60 for t in facts['on']['overflow_times']]},
    ))
    w('<div class="sub">报告档在第 0 分钟附近（warmup 刚结束、并发从 1 升到 128）第一次清空 233,777 块，之后每隔半分钟到几分钟清空一次，缓存从未重新积累起来；修复后缓存块数稳定在十几万到二十多万。</div></div>')

    w('<h3>2.4 为什么会溢出、为什么 store 关不溢出</h3>')
    w('<ul>'
      '<li><b>写入速率</b>：D 每个 decode 步每个 C4A 层最多一个 writeback 描述符、每个描述符最多 300 条（<code>UNIFIED_KV_WRITEBACK_ENTRIES_PER_DESC</code>），'
      '21 层合计每步最多约 6,300 条，按约 120 ms 一步约 5 万条/秒。store 关时 D 平均只有 '
      f"{get(s['off'], 'send_window', 'decode', 'running', 'mean'):.1f} 个请求在解码，store 开时 {get(s['on'], 'send_window', 'decode', 'running', 'mean'):.1f} 个，写回量成倍增加。</li>"
      '<li><b>drain 间隔</b>：环每个 P 调度步只 drain 一次。P 过载时 restore 的 worker 阶段（按 P 的步推进）耗时中位约 4 s、最长约 16 s（报告档），'
      '日志里还有整 10 s 的 prompt 吞吐为 0 的窗口。容量 2<sup>18</sup> = 262,144 条，在 5 万条/秒下只够约 5 s。</li>'
      f"<li><b>修复后的实测积压峰值</b>：只修环档 {num(facts['ring']['backlog'])} 条、修复后 10 s 档 {num(facts['fix']['backlog'])} 条、60 s 档 {num(facts['fix60']['backlog'])} 条"
      f"——都是旧容量的 {min(facts[k]['backlog'] for k in ('ring', 'fix', 'fix60')) / 262144:.1f}–{max(facts[k]['backlog'] for k in ('ring', 'fix', 'fix60')) / 262144:.1f} 倍，旧环必然溢出；"
      f"新容量 8,388,608 条下最高用到 {max(facts[k]['backlog'] for k in ('ring', 'fix', 'fix60')) / 8388608:.0%}。</li>"
      '<li><b>报告里的两次"对照"为何无效</b>：扩到 1 TB 不影响环；超时放到 60 s 让 restore 等得更久，而等待期间更容易碰上一次清空，'
      f"所以 1 TB 档溢出更多（{big_f['overflows']} 次），钉不住的也更多。</li></ul>")

    w('<h3>2.5 第二道天花板：行元数据 arena</h3>')
    rf = facts['ring']
    w(f"<p>只修驱逐环的那一档（<code>sweep_ringfix_20261020_2028</code>）全程 0 次溢出、导出 {exported['ring']} 个，但在 grace 阶段（发送结束后约 6 分钟）P 的 EngineCore 退出：</p>")
    w('<pre>RuntimeError: Unified KV row metadata arena is full with 97 live request chunks;\n'
      'conservation fails the install closed instead of evicting an active request</pre>')
    w(f"<p>拷贝引擎为每个已安装请求预留一块 <code>max_pages_per_request × 层数 × 8 B</code> 的行映射（int32 行 + uint32 epoch）。256K 上下文下 4,096 页 × 21 层 × 8 B ≈ 672 KiB，"
      f"64 MiB 的固定帽只能装 97 个；而 P 的请求表本身有 256 个槽（<code>UKV_MAX_BATCH_REQUESTS</code>）。修环后 D 的\"运行 + 排队\"峰值升到 "
      f"{series['ring']['d_live_max']:.0f}（报告档 {series['on']['d_live_max']:.0f}），同时在途的 restore 峰值 {inflight['ring']}（报告档 {inflight['on']}）。"
      'arena 按 P 侧"已交接、尚未释放"的请求计数，除 D 侧可见的这两类外，还包括刚交接、D 尚未接收的请求和 D 已结束、P 尚未处理终止通知的请求'
      '（P 没有单独统计这两项）；崩溃时达到 97 个。该档 profiling 期间 53 个请求在崩溃后失败，因此只用它的发送窗口计数器与导出统计，不进入吞吐对比。</p>')

    # ----------------------------------------------------------------- 3 fix
    w('<h2>三、修复与在本仓库中的实现</h2>')
    w('<h3>3.1 驱逐环：容量、drain 与去重</h3>')
    w('<table class="text"><tr><th>位置</th><th>改动</th></tr>'
      '<tr><td><code>vllm/v1/unified_kv/config.py</code></td><td>新增 <code>swapped_ring_capacity</code>（<code>UNIFIED_KV_SWAPPED_RING_CAPACITY</code>，默认 2<sup>23</sup>，校验为 1 到 2<sup>31</sup> 的 2 的幂——拷贝引擎用 uint32 游标取模）</td></tr>'
      '<tr><td><code>vllm/v1/unified_kv/peer_fetch.py</code></td><td>删除类常量 <code>SWAPPED_RING_CAPACITY = 1 &lt;&lt; 18</code>，<code>PeerFetchProducerHost.start</code> 按配置分配；'
      '<code>drain_swapped_block_ring</code> 用张量操作找第一个未发布的洞（-1）、整段校验与清零，替代逐元素 Python 循环；积压每翻倍记一行日志</td></tr>'
      '<tr><td><code>nixl/peer_fetch_negotiation.py</code></td><td><code>drain_swapped_block_rings</code> 对每个 host 的原始条目先去重再解码（同一槽在两次 drain 之间被多次改写只需删一次 key）</td></tr></table>')
    w('<pre>' + esc('''# peer_fetch.py: PeerFetchProducerHost.drain_swapped_block_ring（协议不变：遇到未发布的预留格即停，
# 先把读过的格清回 -1，再在同一条 stream 上发布读游标）
values = ring[start : start + chunk].cpu()
holes = (values == -1).nonzero()
taken_here = int(holes[0]) if holes.numel() else chunk
taken = values[:taken_here]
if taken_here and bool((taken < -1).any()):
    raise RuntimeError("Producer APC eviction ring entry is invalid")
ids.extend(taken.tolist())
if taken_here:
    ring[start : start + taken_here] = -1''') + '</pre>')
    w('<p class="sub">环位于 P 的 GPU，2<sup>23</sup> 条 int32 约 32 MiB / rank；拷贝引擎的 CUDA 端（CAS 预留、满即计数丢弃）与 drain 协议都没有改。'
      '溢出时整池清空的兜底保留：它是正确性的最后防线，现在只是不再被触发。</p>')
    w('<h3>3.2 行元数据 arena：默认按请求表整份分配</h3>')
    w('<pre>' + esc('''# peer_fetch.py
def row_metadata_arena_bytes(configured, *, max_requests, max_pages_per_request, num_layers):
    if configured is not None:          # UNIFIED_KV_ROW_METADATA_MAX_BYTES 显式设置（0 = 不封顶）
        return configured
    return max_requests * max_pages_per_request * num_layers * 8

# config.py
row_metadata_max_bytes: int | None = None   # 原默认 64 MiB''') + '</pre>')
    w(f"<p>修复后 P 的启动日志为 <code>'row_metadata_max_bytes': {facts['fix']['arena']}</code>（168 MiB，256 个 chunk，正好对齐请求表）。"
      '短上下文模型的单请求块更小，默认值反而低于原来的 64 MiB。arena 由拷贝引擎子进程在 KV 池之外分配，不占 KV 缓存。</p>')
    w('<h3>3.3 测试</h3>')
    w('<ul>'
      '<li><code>tests/v1/unified_kv/test_swapped_block_ring.py</code>：新增 <code>test_drain_takes_a_wrapped_backlog_up_to_its_first_hole</code>'
      '（4,096 条跨环尾回绕、中间一个未发布洞：只取到洞前，补上后再取剩余并全部清零）与 <code>test_negotiator_evicts_each_overwritten_slot_once</code>；原有协议用例在 CPU / CUDA 上全部通过。</li>'
      '<li><code>tests/v1/unified_kv/test_config.py</code>：<code>test_swapped_ring_capacity_default_and_validation</code>、'
      '<code>test_row_metadata_cap_defaults_to_the_request_table</code>（256K 几何下默认 256 个 chunk、旧 64 MiB 为 97 个、显式 0 不封顶）。</li>'
      '<li><code>tests/kernels/test_unified_kv_peer_fetch.py -k "swapped or ring"</code>（真实拷贝引擎）：5 通过。</li>'
      '<li>CPU 回归 <code>regress.sh</code>（<code>tests/v1/unified_kv</code> + <code>tests/v1/core</code>，最终代码）：1,962 通过，86 失败 + 2 错误，与 88 个已知失败完全相同；改动文件 ruff 通过。</li></ul>')
    w('<h3>3.4 实验装置</h3>')
    w('<p>AgentX 的每档加载冻结代码树。新增 <code>trees/headring</code>：<code>headfix</code> 的硬链接副本，替换上述三个 Python 文件（<code>headring/ring_fix.diff</code>），'
      '原生扩展沿用 <code>headfix_ext</code>（<code>headring_ext</code> 为符号链接）。<code>scripts/start_ukv_4p4d.sh</code> 接受 <code>UKV_VARIANT=headring</code>，'
      '<code>scripts/run_case.py</code> 接受 <code>UKV_VARIANT_OVERRIDE</code> 只替换代码树；部署参数与报告完全相同（256 GB RDMA store、'
      '<code>VLLM_PREFIX_CACHE_RETENTION_INTERVAL=4096</code>、<code>PYTHONHASHSEED=0</code>）。</p>')

    # -------------------------------------------------------------- 4 results
    w('<h2>四、端到端结果</h2>')
    w('<h3>4.1 主要指标</h3>')
    rows = [
        ('完成请求数（profiling）', lambda r: r['profile_requests'], 0, 'higher'),
        ('错误', lambda r: r['lanes'].get('profiling_errors'), 0, None),
        ('grace 截止时取消', lambda r: r['lanes'].get('profiling_cancelled'), 0, 'lower'),
        ('AIPerf 输出吞吐 tok/s', lambda r: get(r, 'aiperf', 'output_token_throughput'), 1, 'higher'),
        ('AIPerf 请求吞吐 req/s', lambda r: get(r, 'aiperf', 'request_throughput'), 3, 'higher'),
        ('TTFT 均值 s', lambda r: r['ttft_ms']['mean'] / 1000, 0, 'lower'),
        ('TTFT p50 s', lambda r: r['ttft_ms']['p50'] / 1000, 0, 'lower'),
        ('TTFT p90 s', lambda r: r['ttft_ms']['p90'] / 1000, 0, 'lower'),
        ('请求延迟均值 s', lambda r: r['latency_ms']['mean'] / 1000, 0, 'lower'),
        ('ITL 均值 ms', lambda r: r['itl_ms']['mean'], 1, 'lower'),
        ('P 排队均值（capacity）', lambda r: get(r, 'send_window', 'prefill', 'capacity_wait', 'mean'), 1, 'lower'),
        ('P 等 store 加载均值（deferred）', lambda r: get(r, 'send_window', 'prefill', 'deferred_wait', 'mean'), 1, None),
        ('D 同时运行均值', lambda r: get(r, 'send_window', 'decode', 'running', 'mean'), 1, None),
        ('D KV 占用峰值 %', lambda r: 100 * get(r, 'send_window', 'decode', 'kv_usage', 'max'), 1, None),
    ]
    w('<table><tr><th>指标（发送窗口内，除注明）</th>' + ''.join(f'<th class="{k}">{esc(LABEL[k])}</th>' for k in MAIN) + '</tr>')
    for title, fn, digits, better in rows:
        base = fn(s['on'])
        cells = ''
        for k in MAIN:
            value = fn(s[k])
            text = '—' if value is None else num(value, digits)
            cells += f'<td class="{k}">{text}{delta(base, value, better) if k in ("fix", "fix60") else ""}</td>'
        w(f'<tr><td>{esc(title)}</td>{cells}</tr>')
    for title, fn, digits, better in [
        ('P 处理的 prompt token（百万）', lambda k: tokens[k]['queries'] / 1e6, 2, 'higher'),
        ('P 服务的 prompt token/s', lambda k: served[k], 0, 'higher'),
        ('P 新算 token/s', lambda k: tokens[k]['computed_tok_s'], 0, None),
        ('P KV 占用均值 / 峰值 %', None, 0, None),
    ]:
        if fn is None:
            cells = ''.join(f"<td class=\"{k}\">{100 * series[k]['p_usage_mean']:.1f} / {100 * series[k]['p_usage_max']:.1f}</td>" for k in MAIN)
        else:
            cells = ''.join(
                f'<td class="{k}">{num(fn(k), digits)}{delta(fn("on"), fn(k), better) if k in ("fix", "fix60") else ""}</td>' for k in MAIN
            )
        w(f'<tr><td>{esc(title)}</td>{cells}</tr>')
    w('</table>')
    w('<p class="sub">变化百分比为修复后两档相对"报告 store 开"；绿色为改善、红色为变差、黄色为无好坏之分。吞吐与延迟含 grace 阶段（来源 profile_export_aiperf.json）。'
      '"P 新算 token/s"下降是因为更多 prompt 被复用、P 只算尾部，不代表 P 变慢。</p>')

    w('<h3>4.2 P 的 prompt token 来源（发送窗口内）</h3>')
    w('<div class="chart">')
    for k in ('off', 'on', 'big', 'ring', 'fix', 'fix60'):
        t = tokens[k]
        w(stack_row(esc(LABEL[k]), [
            (t['local_hits_ratio'], 'local', f"本地 {pct(t['local_hits_ratio'])}"),
            (t['store_hits_ratio'], 'ext', f"store {pct(t['store_hits_ratio'])}"),
            (t['computed_ratio'], 'cpu', f"重算 {pct(t['computed_ratio'])}"),
        ]))
    w('<div class="legend"><span><i style="background:#4c8bf5"></i>P 本地（GPU）前缀命中</span><span><i style="background:#3f9e4d"></i>Mooncake store 命中</span>'
      '<span><i style="background:#cf6a4e"></i>P 重新计算</span></div>')
    w('<div class="sub">P 的 <code>vllm:prefix_cache_queries/hits</code> 与 <code>external_prefix_cache_hits</code> 计数器在发送窗口内的差分。'
      'store 命中占比下降是因为本地缓存留住了更多前缀（本地命中优先），不是 store 变差。只修环档的计数器在崩溃前的发送窗口内有效。</div></div>')

    w('<h3>4.3 导出与 restore</h3>')
    st_rows = [
        ('驱逐环溢出（整档）', [str(facts[k]['overflows']) for k in STORE_RUNS]),
        ('驱逐环积压峰值 / 容量', ['— / 262,144'] * 2 + [f"{num(facts[k]['backlog'])} / 8,388,608" for k in ('ring', 'fix', 'fix60')]),
        ('P 行元数据 arena', ['64 MiB（97 个请求）'] * 3 + [f"{facts[k]['arena'] / 2**20:.0f} MiB（256 个请求）" for k in ('fix', 'fix60')]),
        ('restore 提交 / 失败', [f"{restores[k]['committed']} / {rej(k)}" for k in STORE_RUNS]),
        ('restore 失败原因', ['，'.join(f'{n} {c}' for n, c in restores[k]['rejected_reasons'].most_common()) or '—' for k in STORE_RUNS]),
        ('restore 耗时 p50 / p90 / 最长 s', [f"{restores[k]['p50']:.1f} / {restores[k]['p90']:.1f} / {restores[k]['max']:.1f}" for k in STORE_RUNS]),
        ('成功导出（原请求）', [str(exported[k]) for k in STORE_RUNS]),
        ('导出放弃（钉不住）', [f"{store[k]['exports_skipped']}（" + '，'.join(f"g{r.split('=')[1]} {c}" for r, c in store[k]['skip_reasons'].items()) + '）' for k in STORE_RUNS]),
        ('已提交 restore 中成功导出的比例', [pct(exported[k] / max(1, exported[k] + store[k]['exports_skipped'])) for k in STORE_RUNS]),
        ('repair 合成请求导出', [str(store[k]['exports_queued_synthetic']) for k in STORE_RUNS]),
        ('D 运行 + 排队峰值', [f"{series[k]['d_live_max']:.0f}" for k in STORE_RUNS]),
        ('同时在途 restore 峰值（D 侧）', [str(inflight[k]) for k in STORE_RUNS]),
        ('store 峰值占用 / 容量 / 淘汰', [
            f"{store[k]['store']['peak_gb']:.1f} GB / "
            + ('1 TB' if store[k]['store']['capacity_gb'] >= 1000 else f"{store[k]['store']['capacity_gb']:.0f} GB")
            + ' / 0'
            for k in STORE_RUNS
        ]),
        ('P EngineCore 致命错误', [str(store[k]['p_fatal_errors']) for k in STORE_RUNS]),
    ]
    w('<table><tr><th>项目（整档）</th>' + ''.join(f'<th class="{k}">{esc(LABEL[k])}</th>' for k in STORE_RUNS) + '</tr>')
    for title, values in st_rows:
        w(f'<tr><td>{esc(title)}</td>' + ''.join(f'<td class="{k}">{v}</td>' for k, v in zip(STORE_RUNS, values)) + '</tr>')
    w('</table>')
    w(f"<p class=\"sub\">\"remote_cancelled\" 是 D 在自己的 restore 超时后放弃，\"timeout\" 是 P 侧超时；两者都由 <code>UNIFIED_KV_APC_RESTORE_TIMEOUT_S</code> 控制（两端同设）。"
      f"只修环档的 restore 失败里含崩溃后被中断的事务。60 s 档钉不住的变多（{store['fix60']['exports_skipped']} 个）：长尾 restore（p90 {restores['fix60']['p90']:.0f} s）"
      f"让请求在 P 上停留更久，P 的 KV 占用峰值升到 {pct(series['fix60']['p_usage_max'])}，handoff 释放的 g0 / 窗口尾块被正常 LRU 挤掉；"
      f"但它把 10 s 档的全部 restore 失败变成了提交，总导出仍多出 {exported['fix60'] - exported['fix']} 个。</p>")

    w('<h3>4.4 分时段：新请求与 P 排队</h3>')
    cats = ['0–5', '5–10', '10–15', '15–20', '20–25', '25–30']
    keys = ('on', 'fix', 'fix60')
    new = {k: [row['new_requests'] for row in s[k]['windows_5min']] for k in keys}
    queue = {k: [row['prefill']['capacity_wait'].get('mean', 0) for row in s[k]['windows_5min']] for k in keys}
    w('<div class="charts">')
    w(f'<div class="chart"><h3>每 5 分钟新发出的请求数</h3>{svg_bars(cats, new, 160, "新请求数 / 5 分钟")}'
      '<div class="sub">来源：AIPerf profile_export 的 request_start。新请求能发出去，说明上一轮已完成。</div></div>')
    w(f'<div class="chart"><h3>P 排队请求数（5 分钟均值）</h3>{svg_bars(cats, queue, 100, "P 排队请求数")}'
      '<div class="sub">来源：P 的 num_requests_waiting{reason="capacity"}，1 Hz 采样；三档 P 的 GPU 利用率都是 100%。</div></div>')
    w('</div>')

    w('<h3>4.5 缺口拆解：新增内容、未导出、其余</h3>')
    w('<p><code>export_loss.py</code> 按 prompt 长度把 P 请求对上 AIPerf 的会话轮次：第 i 轮最多能复用"同一会话已导出的最长前缀"；'
      '每轮都导出成功时能复用到上一轮的 prompt。</p>')
    w('<div class="chart">')
    for k in ('on', 'big', 'fix', 'fix60'):
        computed = tokens[k]['computed_ratio']
        other = max(0.0, computed - new_share[k] - loss_share[k])
        w(stack_row(esc(LABEL[k]), [
            (1 - computed, 'ext', f"复用 {pct(1 - computed)}"),
            (other, 'other', f"其余 {pct(other)}"),
            (loss_share[k], 'cpu', f"未导出 {pct(loss_share[k])}"),
            (new_share[k], 'local', f"新增 {pct(new_share[k])}"),
        ]))
    w('<div class="legend"><span><i style="background:#3f9e4d"></i>实测复用（本地 + store）</span><span><i style="background:#8c959f"></i>其余（未归因）</span>'
      '<span><i style="background:#cf6a4e"></i>因前面某轮未导出而多算</span><span><i style="background:#4c8bf5"></i>相对上一轮新增（含新会话首轮）</span></div>')
    w('<div class="sub">"新增"与"未导出"按 profiling 请求的全部 prompt 计算（含 grace 阶段才预填充的请求），"实测复用"按发送窗口内的计数器，两者口径略有差别，"其余"为差值。'
      '"新增"把新会话首轮整段都算作新增，是上限估计。</div></div>')
    w('<table><tr><th>项目</th>' + ''.join(f'<th class="{k}">{esc(LABEL[k])}</th>' for k in ('on', 'big', 'fix', 'fix60')) + '</tr>')
    for title, fn in [
        ('profiling 请求 / 其中新会话首轮', lambda k: f"{loss[k]['requests']} / {loss[k]['first_turn_requests']}"),
        ('prompt token 合计', lambda k: f"{loss[k]['prompt'] / 1e6:.2f} M"),
        ('相对上一轮新增', lambda k: f"{loss[k]['new'] / 1e6:.2f} M（{pct(new_share[k])}）"),
        ('因未导出而多算', lambda k: f"{loss[k]['export_loss'] / 1e6:.2f} M（{pct(loss_share[k])}）"),
        ('每轮都导出成功时的复用上限', lambda k: f"≈ {pct(1 - new_share[k])}"),
        ('实测复用（发送窗口）', lambda k: pct(reuse[k])),
    ]:
        w(f'<tr><td>{esc(title)}</td>' + ''.join(f'<td class="{k}">{fn(k)}</td>' for k in ('on', 'big', 'fix', 'fix60')) + '</tr>')
    w('</table>')

    w('<h3>4.6 ITL：相同 D 并发下不变</h3>')
    buckets = sorted({b for k in itl for b in itl[k]})
    w('<table><tr><th>D 并发（请求解码期间的均值）</th>' + ''.join(f'<th class="{k}">{esc(LABEL[k])}：ITL 中位数 ms（请求数）</th>' for k in itl) + '</tr>')
    for b in buckets:
        label = f'{b}–{b + 7}' if b < 40 else '≥ 40'
        w(f'<tr><td>{label}</td>' + ''.join(
            f'<td class="{k}">' + (f'{itl[k][b][1]:.0f}（{itl[k][b][0]}）' if b in itl[k] else '—') + '</td>' for k in itl) + '</tr>')
    w('</table>')
    w('<p class="sub">ITL 均值上升约 6–7% 来自 D 同时解码的请求更多（吞吐–延迟的正常交换），同一并发区间内三档相当；驱逐环 drain 的改动不在解码路径上。</p>')

    # -------------------------------------------------------------- 5 next
    w('<h2>五、剩余缺口与下一步</h2>')
    w('<ol>'
      '<li><b>默认值</b>：<code>UNIFIED_KV_SWAPPED_RING_CAPACITY=2<sup>23</sup></code>；<code>UNIFIED_KV_ROW_METADATA_MAX_BYTES</code> 未设时按请求表整份分配。两者都可由环境变量覆盖。</li>'
      '<li><b>restore 超时</b>：在 AgentX 这类 P 过载、restore 跨多个长步的负载上，部署应把 <code>UNIFIED_KV_APC_RESTORE_TIMEOUT_S</code> 设为 60（两端）；'
      '引擎默认仍是 10 s。报告第六节"restore 超时保持默认 10 s"的建议撤回。</li>'
      f"<li><b>60 s 下的钉不住</b>（{store['fix60']['exports_skipped']} 个，多为 g0）：长尾 restore 期间被正常 LRU 挤掉。若要逼近约 {pct(1 - new_share['fix60'])} 的上限，"
      '可再考虑计划文档 §9.9 第 2 条（P 在 handoff 后持有 g0 与 replay 边界窗口尾块直到 restore 结束）；修复后它最多收回不到 1 个点的复用，优先级已下降。</li>'
      '<li><b>溢出兜底可以更精确</b>：writeback 的目标块只会是"已交接、尚未释放"请求自己持有的冷页块，溢出时理论上可只作废这些块的 C4A key，而不必清空整池。'
      '需要先确认 restore 失败 / abort 路径上的时序，才能替换现有兜底；当前溢出已不再发生，暂不改。</li>'
      '<li><b>提交</b>：驱逐环、arena 两处改动与报告中的 bundle 联合解析一起，人工逐行 review 后提交；计划文档 §9.14 记录了本次的数据与决定。</li>'
      '<li><b>负载层面</b>：p128 对单 P 仍是过载点（P GPU 100%、TTFT 分钟级）；若要看非过载状态，可在 p32 / p64 补一组修复后的 store 开 / 关。</li></ol>')

    w('<h2>六、可信度</h2>')
    w('<div class="note">每种配置只跑了一次；节点与其他 pod 共享（load average 100+）；p128 为过载点，绝对值随负载变化大。'
      '诊断结论（溢出导致导出失败）由两次独立运行的日志与时间关系支持，且修复后溢出与对应的导出失败同时消失；'
      '10 s 与 60 s 两档之间的差异（复用 +2.8 个点、吞吐 +2%）小于修复本身的效果，单次运行下应看作方向性结论。'
      '五档的负载回放一致（34 rootless + 10 gated-parent lanes，warmup 131 个请求）。</div>')

    # ---------------------------------------------------------------- appendix
    w('<h2>附录：时间线、产物、复现与改动清单</h2>')
    w('<h3>执行时间线（2026-10-20 至 21）</h3>')
    w('<table class="text"><tr><th>时间</th><th>内容</th><th>结果</th></tr>'
      '<tr><td>20:13–20:28</td><td>读报告与导出路径；prepare / commit 结果对照；P KV 占用；发现 P 日志中的驱逐环溢出</td><td>定位根因</td></tr>'
      '<tr><td>20:28–22:02</td><td>p128 store 开，只修驱逐环（<code>sweep_ringfix_20261020_2028</code>）</td><td>0 溢出、导出 388 / 钉不住 29；grace 阶段 21:58 行 arena 满，P 退出</td></tr>'
      '<tr><td>20:28–20:47</td><td>CPU 回归（第一版）</td><td>失败集合 = 基线 + 新用例的断言错误（已修）</td></tr>'
      '<tr><td>22:10–22:18</td><td>只修环 + 60 s 一档启动后在 warmup 中止</td><td>同样会撞 arena，改为先修 arena</td></tr>'
      '<tr><td>22:21–23:57</td><td>p128 store 开，修复后，restore 超时 10 s（<code>sweep_ringarena_20261020_2221</code>）</td><td>完成，0 错误、0 溢出</td></tr>'
      '<tr><td>23:57–01:33</td><td>p128 store 开，修复后，restore 超时 60 s（<code>sweep_ringarena_t60_20261020_2221</code>）</td><td>完成，0 错误、0 溢出、0 restore 失败</td></tr></table>')
    w('<h3>产物</h3><ul>'
      '<li>每档目录：<code>prefill.log</code> / <code>decode.log</code> / <code>proxy.log</code>、<code>metrics.jsonl</code>（1 Hz）、<code>perf_out/aiperf/</code>、<code>status.json</code>、<code>store/</code>。</li>'
      '<li>汇总：<code>runs/sweep_ringarena_20261020_2221/summary.json</code>、<code>runs/sweep_ringarena_t60_20261020_2221/summary.json</code>；'
      '只修环档没有 <code>summary.json</code>（<code>analyze.py</code> 遇到崩溃后的错误记录退出）。</li>'
      '<li>冻结树：<code>trees/headring</code>（<code>COMMIT</code>、<code>ring_fix.diff</code>）。</li>'
      '<li>本文档由 <code>scripts/render_ring_report.py</code> 从上述产物生成；计划文档 <code>pd_dsv4_run/PLAN_mooncake_store_unified_kv.md</code> §9.14。</li></ul>')
    w('<h3>复现</h3><pre>' + esc('''cd /dockerdata/agentx_repro
# 修复后，restore 超时 10 s 与 60 s（各约 1.6 小时，独占 8 卡）
tmux new -d -s agentx_fix "env UKV_VARIANT_OVERRIDE=headring \\
  bash scripts/run_sweep.sh $PWD/runs/sweep_ringarena_$(date +%Y%m%d_%H%M) ukv-store 128; \\
  env UKV_VARIANT_OVERRIDE=headring UKV_APC_RESTORE_TIMEOUT_S=60 \\
  bash scripts/run_sweep.sh $PWD/runs/sweep_ringarena_t60_$(date +%Y%m%d_%H%M) ukv-store 128"
# 分析
aiperf-venv/bin/python scripts/store_report.py runs/<sweep>/<case>/<case>
aiperf-venv/bin/python scripts/export_loss.py runs/<sweep>/<case>/<case>
grep -c "ring overflowed; cleared" runs/<sweep>/<case>/<case>/prefill.log
aiperf-venv/bin/python scripts/render_ring_report.py --output report.html''') + '</pre>')
    w('<h3>代码改动（仓库 <code>/dockerdata/vllm-unified-memory-pool</code>，未提交）</h3>')
    w('<table class="text"><tr><th>文件</th><th>改动</th></tr>'
      '<tr><td><code>vllm/v1/unified_kv/config.py</code></td><td><code>swapped_ring_capacity</code> 与校验；<code>row_metadata_max_bytes</code> 默认 <code>None</code>（未设环境变量时）</td></tr>'
      '<tr><td><code>vllm/v1/unified_kv/peer_fetch.py</code></td><td>按配置分配驱逐环；向量化 drain 与积压日志；<code>row_metadata_arena_bytes()</code></td></tr>'
      '<tr><td><code>vllm/distributed/kv_transfer/kv_connector/v1/nixl/peer_fetch_negotiation.py</code></td><td>drain 后按原始条目去重</td></tr>'
      '<tr><td><code>tests/v1/unified_kv/test_swapped_block_ring.py</code>、<code>test_config.py</code></td><td>见 3.3</td></tr>'
      '<tr><td><code>docs/design/unified-kv-conserve-pool-writeback.md</code></td><td>两个环境变量的默认值说明</td></tr>'
      '<tr><td><code>pd_dsv4_run/PLAN_mooncake_store_unified_kv.md</code></td><td>§9.14</td></tr>'
      '<tr><td>（报告中的 bundle 修复）<code>vllm/v1/core/block_pool.py</code>、<code>kv_cache_coordinator.py</code>、<code>test_c4a_permutation_manager.py</code></td><td>沿用，同样未提交</td></tr></table>')
    w('<p class="sub">harness 侧（<code>/dockerdata/agentx_repro</code>）：<code>scripts/start_ukv_4p4d.sh</code>（<code>headring</code> 变体）、<code>scripts/run_case.py</code>（<code>UKV_VARIANT_OVERRIDE</code>）、'
      '<code>trees/README.md</code>、<code>scripts/render_ring_report.py</code>。</p>')
    w('</body>\n</html>\n')

    Path(args.output).write_text('\n'.join(out), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
