#!/usr/bin/env python3
"""Render the one-page conclusions of the three-mode AgentX comparison.

Usage: render_conclusions.py OUTPUT_HTML
Numbers come from data/m{1,2,3}/summary.json and store_report.json (collect.sh).
"""

import html
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = [
    ('m1', '模式 1 · 原生 TP8 1P1D', '#4e79a7'),
    ('m2', '模式 2 · 原生 PP2×TP4', '#59a14f'),
    ('m3', '模式 3 · unified KV PP2×TP4', '#e15759'),
]
LEVELS = (64, 128)
UNSTABLE = {('m1', 128)}


def load() -> dict:
    runs = {}
    for key, _, _ in MODES:
        runs[key] = {int(e['case'].rsplit('_p', 1)[1]): e
                     for e in json.loads((HERE / 'data' / key / 'summary.json').read_text())}
    return runs


def bars(title: str, values: dict, unit: str, digits: int = 0) -> str:
    width, height, left, top, bottom = 460, 210, 44, 26, 30
    vmax = max(v for vs in values.values() for v in vs) * 1.2
    group_w = (width - left - 10) / len(LEVELS)
    bar_w = group_w / (len(MODES) + 1)
    out = [f'<svg viewBox="0 0 {width} {height}" class="chart"><text x="{left}" y="16" class="ct">{html.escape(title)}</text>'
           f'<text x="{width - 10}" y="16" class="ax" text-anchor="end">{unit}</text>']
    for i in range(5):
        y = top + (height - top - bottom) * i / 4
        out.append(f'<line x1="{left}" x2="{width - 10}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                   f'<text x="{left - 5}" y="{y + 4:.1f}" class="ax" text-anchor="end">{vmax * (1 - i / 4):,.0f}</text>')
    for li, level in enumerate(LEVELS):
        x0 = left + li * group_w + bar_w / 2
        out.append(f'<text x="{x0 + bar_w * len(MODES) / 2:.1f}" y="{height - 10}" class="ax" text-anchor="middle">p{level}</text>')
        for mi, (key, _, color) in enumerate(MODES):
            v = values[key][li]
            h = (height - top - bottom) * v / vmax
            x, y = x0 + mi * bar_w, height - bottom - h
            hatch = ' stroke="#333" stroke-dasharray="3,2"' if (key, level) in UNSTABLE else ''
            mark = '†' if (key, level) in UNSTABLE else ''
            out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w * 0.86:.1f}" height="{h:.1f}" fill="{color}"{hatch}/>'
                       f'<text x="{x + bar_w * 0.43:.1f}" y="{y - 4:.1f}" class="bv" text-anchor="middle">{v:,.{digits}f}{mark}</text>')
    out.append('</svg>')
    return ''.join(out)


def main() -> None:
    runs = load()

    def get(key, level, *path):
        node = runs[key][level]
        for p in path:
            node = node[p]
        return node

    thr = {k: [get(k, l, 'aiperf', 'output_token_throughput') for l in LEVELS] for k, _, _ in MODES}
    ttft = {k: [get(k, l, 'ttft_ms', 'mean') / 1e3 for l in LEVELS] for k, _, _ in MODES}
    rows = []
    for key, name, _ in MODES:
        for level in LEVELS:
            e = runs[key][level]
            w, lanes = e['send_window'], e['lanes']
            t = e['aiperf']['output_token_throughput']
            tag = ' †' if (key, level) in UNSTABLE else ''
            rows.append(
                f"<tr><td>{name}</td><td>p{level}{tag}</td><td><b>{t:.1f}</b></td><td>{w['output_tok_s_est']:.1f}</td>"
                f"<td>{t / 16:.1f}</td><td>{e['ttft_ms']['mean'] / 1e3:.1f} / {e['ttft_ms']['p90'] / 1e3:.1f}</td>"
                f"<td>{e['itl_ms']['mean']:.1f}</td><td>{e['profile_requests']} / {lanes['profiling_cancelled']}</td>"
                f"<td>{w['prefill']['gpu_util']['mean']:.0f}% / {w['decode']['gpu_util']['mean']:.0f}%</td>"
                f"<td>{100 * w['prefill']['kv_usage']['mean']:.0f}% / {100 * w['decode']['kv_usage']['mean']:.0f}%</td></tr>")

    charts = bars('输出吞吐（AIPerf，含 grace）', thr, 'tok/s', 1) + bars('TTFT 均值', ttft, 's', 0)
    legend = ''.join(f'<span><i style="background:{c}"></i>{n}</span>' for _, n, c in MODES)
    page = TEMPLATE.format(charts=charts, legend=legend, rows=''.join(rows))
    Path(sys.argv[1]).write_text(page, encoding='utf-8')
    print('wrote', sys.argv[1])


TEMPLATE = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>实验结论：双机完整 DSv4 Pro 三种 P/D 布局的 AgentX p64 / p128</title>
<style>
body{{font:14px/1.7 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1080px;margin:28px auto;padding:0 22px;color:#1f2328}}
h1{{font-size:22px;margin-bottom:4px}} h2{{font-size:17px;border-bottom:1px solid #d0d7de;padding-bottom:4px;margin-top:30px}}
.sub{{color:#57606a;font-size:13px}} .box{{background:#f6f8fa;border-left:4px solid #1a7f37;padding:10px 16px;margin:14px 0}}
.warn{{border-left-color:#bf8700}} table{{border-collapse:collapse;margin:10px 0;font-size:13px;width:100%}}
th,td{{border:1px solid #d0d7de;padding:5px 8px;text-align:right}} th{{background:#f6f8fa}} td:first-child,td:nth-child(2),th:first-child{{text-align:left}}
.charts{{display:grid;grid-template-columns:1fr 1fr;gap:12px}} .chart{{width:100%;border:1px solid #eaeef2}}
.ct{{font-size:13px;font-weight:600}} .ax{{font-size:11px;fill:#57606a}} .bv{{font-size:10px}} .grid{{stroke:#eaeef2}}
.legend span{{display:inline-block;margin-right:16px;font-size:13px}} .legend i{{display:inline-block;width:12px;height:12px;margin-right:5px;vertical-align:-1px}}
code{{background:#f6f8fa;padding:1px 4px;border-radius:3px;font-size:12.5px}} li{{margin:3px 0}}
</style></head><body>
<h1>实验结论：双机完整 DeepSeek V4 Pro，三种 P/D 布局的 AgentX p64 / p128</h1>
<p class="sub">2026-10-31 ～ 11-01 · 每组 2 台 8×H20-3e（16 卡）· AgentX 256K（AIPerf 0.12.0，seed 42，thinking=high，30 分钟发送窗口 + 10 分钟 grace）·
Mooncake store 全局 600 GB · chunked prefill 8192 · 详细数据见同目录 <code>report_agentx_3modes.html</code></p>

<div class="box">
<p><b>一句话结论：在同样 16 张卡、同一套代码与参数下，原生 PP2×TP4（模式 2）在 p64 和 p128 都明显最好。</b></p>
<ul>
<li>吞吐：模式 2 为 <b>334.8 / 383.2 tok/s</b>（p64 / p128），是 unified KV（模式 3）的 2.2 / 2.1 倍、原生 TP8 1P1D（模式 1）p64 的 1.6 倍。</li>
<li>首 token 延迟：模式 2 的 TTFT 均值 <b>12 s / 104 s</b>，模式 3 为 159 s / 407 s，模式 1 为 65 s（p64）。</li>
<li>模式 1 在 p128 下没有稳定工作点（表中 †）；模式 3 的瓶颈在 P，D 反而有余量。</li>
</ul></div>

<h2>1 结果</h2>
<div class="legend">{legend}</div>
<div class="charts">{charts}</div>
<table><thead><tr><th>模式</th><th>档位</th><th>输出 tok/s</th><th>窗口内估计</th><th>每卡 tok/s</th><th>TTFT 均值 / p90（s）</th>
<th>ITL 均值（ms）</th><th>完成 / 取消</th><th>GPU 利用率 P / D</th><th>KV 占用 P / D</th></tr></thead><tbody>{rows}</tbody></table>
<p class="sub">† 模式 1 p128：不再死锁，但调度器反复强制释放、重新加载，没有稳定工作点，数字只作记录。每卡吞吐按 16 卡计。取消为 grace 结束时仍未完成的请求，取消多的档位 TTFT 偏低（下界）。</p>

<h2>2 背后的原理</h2>
<ul>
<li><b>KV 容量取决于切分方式。</b>MLA 类注意力的 latent KV 在张量并行的各卡上是复制的，TP 不降低每卡每 token 的 KV；流水线并行按层切分，每卡只存一半层的 KV。
两种布局每卡权重相同（都是 1/8 模型），所以同样约 20 GiB 的 KV 显存，PP2×TP4 能装约 200 万 token，TP8 只有约 99 万（P）/ 85 万（D）。</li>
<li><b>多轮 agent 负载由“新算 token”决定 P 的能力。</b>AgentX 约 90% 的 prompt 是历史前缀。P 每秒能算的新 token 基本固定，前缀复用率越高，P 能服务的请求越多；复用率下降几个百分点，P 的有效能力就成倍下降。</li>
<li><b>部分驻留（unified KV）的代价落在 P 上。</b>它让 D 只常驻部分 KV 页、其余页留在 P 的显存直到请求结束，D 省了显存，但 P 的显存被 D 的冷页长期占用，存不下历史前缀。</li>
<li><b>闭环负载的瓶颈会传递。</b>每条会话的下一轮要等上一轮完成，任何一端饱和都会以排队的形式出现在 TTFT 上，并压低完成数与吞吐。</li>
</ul>

<h2>3 各模式的解读</h2>
<ul>
<li><b>模式 2（原生 PP2×TP4）：容量充足，两端负载均衡。</b>原生 P 交接完成即释放 KV，前缀缓存留得住：p64 时 P 本地前缀命中 87%、只需新算 5.5%，P 的 GPU 77% 有余量，D 跑满（GPU 100%，ITL 69 ms），是 D 受限。
p128 时 P 也接近饱和（GPU 95%，门外排队 40），P、D 两端同时到顶，吞吐只比 p64 高 14%，TTFT 从 12 s 升到 104 s。</li>
<li><b>模式 3（unified KV PP2×TP4）：P 是瓶颈，D 有余量。</b>静态容量与模式 2 相同，但 P 的 KV 被 D 的冷页占到 82%，本地前缀命中只剩 1–2%，复用几乎全靠 store（71–73%），每个 prompt 要新算 26–28%（模式 2 为 6–8%）。
P 的 GPU 100%，每秒只能处理约 2 万 prompt token（模式 2 约 4.3 万），门外排队 17 / 73、抢占 11 / 18 次。D 只用到 75% 的 GPU，ITL 64–70 ms 是三者中最低的——D 确实省了，但 P 先成了瓶颈。</li>
<li><b>模式 1（原生 TP8 1P1D）：D 的 KV 不够，p128 下 P 不稳定。</b>p64 时 D 的 KV 平均占 81%、GPU 98%、抢占 28 次，是 D 受限，吞吐 211.9 tok/s。
p128 时 TP8 的 P 显存池（只有 PP2 的一半）被一波异步 store 加载占满，调度器陷入下面所述的循环等待，修复后也只是在“强制释放—重新加载”之间反复抖动。</li>
</ul>

<h2>4 实验中发现并修复的调度器缺陷</h2>
<div class="box warn">
<p><b>现象。</b>模式 1 的 p128 在原代码上两次都在计时开始约 2 分钟时永久卡死：P 没有请求在运行，32 个请求停在“等外部加载”状态，占住 88% 的 KV。</p>
<p><b>原理。</b>调度器对异步加载外部 KV 的请求，在加载开始时就为整段前缀分配显存；加载完成后请求回到等待队列，再按先来先服务去算剩下的尾部。
队首请求分配失败时，调度循环立即退出，排在后面、加载已完成、占着显存的请求既不被放行，也不是“运行中”请求、不能被抢占——当它们占满显存且没有运行中的请求时，就形成永久的循环等待。</p>
<p><b>对应代码与修复（<code>trees/headrb1_fix</code>，只改 <code>vllm/v1/core/sched/scheduler.py</code>）。</b>
① 等待队列循环中 <code>allocate_slots()</code> 返回 <code>None</code> 时，若该请求已持有已加载前缀的显存，就跳过它继续检查后面的请求，而不是 <code>break</code>；
② 安全阀：P 连续 10 s 无运行、无调度且存在加载已完成的等待请求时，释放其中持有显存最多的一个（<code>VLLM_SCHED_STALL_EVICT_S</code>）。
附单测 <code>tests/v1/kv_connector/unit/test_stalled_load_eviction.py</code>；调度器与连接器相关测试在修复前后失败集合相同。</p>
<p><b>影响。</b>模式 1 p64 从 133.7 提到 211.9 tok/s（+58%），取消从 30 条降到 0；模式 2 两档变化 ≤ 2%（修复未触发）。p128 不再死锁，但仍不稳定，根本解决需要给异步 store 加载加准入上限、把 store 前缀查询改成异步，本次未做。</p>
</div>

<h2>5 其他结论</h2>
<ul>
<li><b>chunked prefill 分块保持 8192。</b>改为 4096 时 P/D 每卡 KV 多 8–10%，但 TP8 的四项 prefill 时延慢 7.6–10.8%，PP2 的 128K 冷 prefill 慢 7.0%，超过约定的 5% 判据；PP2 下短 prompt 与热前缀反而快约 7%。</li>
<li><b>600 GB store 从未成为瓶颈。</b>各档峰值占用 115–235 GB。</li>
<li><b>结果可复现、机器差异很小。</b>模式 3 p64 为 154.9 tok/s，与此前同配置的 157.1 / 155.0 相差 ≤ 1.4%；两对机器在同一布局下启动 KV 容量逐位相同、单请求 prefill 时延相差 &lt; 0.5%。</li>
</ul>

<h2>6 局限</h2>
<ul>
<li>每档只跑一次；三种模式分别在三对同型机器上并行运行。</li>
<li>模式 1、2 用修复后的代码，模式 3 用原代码（修复针对的情形在模式 3 中没有出现，影响预计很小，未实测）；模式 3 另有一组重跑在进行。</li>
<li>模式 1 的 p128 没有可用的稳定数据。</li>
<li>与 10-26 报告（evalscope 框架、不同代码与连接器）的数字只能作参照，不能用来比较布局本身。</li>
</ul>
</body></html>
"""

if __name__ == '__main__':
    main()
