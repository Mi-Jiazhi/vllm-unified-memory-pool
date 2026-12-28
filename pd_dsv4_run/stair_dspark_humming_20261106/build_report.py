#!/usr/bin/env python3
"""Render report_humming_dspark_decode.html (self-contained) from data/*.jsonl."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'

# key -> (file, short name, color)
RUNS = {
    'base': ('base_marlin', '基线：Marlin', '#4e79a7'),
    'humG': ('humming_w4a8', 'Humming W4A8（自动 = grouped GEMM）', '#bab0ac'),
    'humI': ('humming_w4a8_indexed', 'Humming W4A8（indexed GEMM）', '#59a14f'),
    'ds': ('dspark_k7_marlin', 'Dspark k=7（Marlin）', '#f28e2b'),
    'hds': ('dspark_k7_humming_w4a8_indexed', 'Humming W4A8 indexed + Dspark k=7', '#e15759'),
}
KV = {'base': 2723846, 'humG': 1674541, 'humI': 2723700, 'ds': 2083163, 'hds': 2082726}
# Acceptance length (incl. the bonus token) and per-position acceptance.
ACC = {
    'stair_ds': {'al': 6.92, 'rounds': 51215, 'pos': [0.983, 0.965, 0.954, 0.937, 0.874, 0.740, 0.471]},
    'stair_hds': {'al': 6.87, 'rounds': 96742, 'pos': [0.980, 0.960, 0.942, 0.916, 0.842, 0.738, 0.489]},
    'agentx': {'al': 2.99, 'rounds': 9896, 'pos': [0.702, 0.514, 0.368, 0.249, 0.161, 0.096, 0.058],
               'pos_rounds': 2355},
}


def load(name):
    return [json.loads(line) for line in (DATA / f'{name}.jsonl').read_text().splitlines() if line.strip()]


def main():
    runs = []
    for key, (f, name, color) in RUNS.items():
        rows = load(f)
        runs.append({
            'key': key, 'name': name, 'color': color, 'kv': KV[key],
            'rows': [{k: r[k] for k in ('bs', 'step', 'tok', 'kv', 'p50', 'p90', 'p99', 'running_mean', 'preempt_delta')}
                     for r in rows],
        })
    page = TEMPLATE.replace('/*DATA*/', json.dumps({'runs': runs, 'acc': ACC}, ensure_ascii=False))
    out = HERE / 'report_humming_dspark_decode.html'
    out.write_text(page, encoding='utf-8')
    print('wrote', out, len(page))


TEMPLATE = r'''<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>DSv4 Pro 解码侧优化验证：Humming W4A8 与 Dspark（TP8 D 阶梯测试）</title>
<style>
body { margin: 0; background: #f5f6f8; color: #1f2430; font: 14px/1.65 -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; }
main { max-width: 1240px; margin: 0 auto; padding: 24px 28px 56px; }
header { background: #1f2a44; color: #fff; padding: 22px 28px; }
header h1 { margin: 0 0 6px; font-size: 21px; }
header .sub { font-size: 12.5px; color: #c9d2e3; max-width: 1180px; }
h2 { font-size: 18px; margin: 30px 0 10px; border-left: 4px solid #4e79a7; padding-left: 10px; }
h3 { font-size: 15px; margin: 18px 0 6px; }
nav.toc { background: #fff; border: 1px solid #e4e7ec; border-radius: 10px; padding: 10px 16px; font-size: 13px; }
nav.toc a { color: #2b5aa8; text-decoration: none; margin-right: 14px; }
.box { background: #fff; border: 1px solid #e4e7ec; border-radius: 10px; padding: 12px 18px; margin: 10px 0; }
.box.blue { background: #f3f7ff; border-color: #c9d8f5; }
.box.amber { background: #fff8ec; border-color: #f0d9a8; }
table { border-collapse: collapse; width: 100%; background: #fff; font-size: 12.5px; margin: 8px 0; }
th, td { border: 1px solid #e4e7ec; padding: 4px 8px; text-align: right; white-space: nowrap; }
th { background: #f1f3f6; font-weight: 600; }
td:first-child, th:first-child { text-align: left; }
table.txt td, table.txt th { white-space: normal; text-align: left; vertical-align: top; }
.scroll { overflow-x: auto; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(540px, 1fr)); gap: 16px; }
.card { background: #fff; border: 1px solid #e4e7ec; border-radius: 10px; padding: 12px 14px; }
.card h3 { margin: 0 0 2px; font-size: 14px; }
.unit { font-size: 12px; color: #6b7280; margin-bottom: 4px; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 12px; font-size: 12px; margin: 4px 0 6px; }
.legend span { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; user-select: none; padding: 1px 5px; border-radius: 6px; }
.legend span:hover { background: #eef1f6; }
.legend span.off { opacity: .35; text-decoration: line-through; }
.legend i { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.legend i.bar { border-radius: 2px; }
.small { font-size: 12px; color: #6b7280; }
.good { color: #1a7f37; font-weight: 600; }
.bad { color: #c0392b; font-weight: 600; }
code { background: #eef1f5; padding: 0 4px; border-radius: 4px; font-size: 12.5px; }
ul.notes li { margin: 4px 0; }
footer { margin-top: 30px; font-size: 12px; color: #8a919d; }
</style></head><body>
<header>
  <h1>DeepSeek V4 Pro 解码侧优化验证：Humming W4A8 与 Dspark</h1>
  <div class="sub">单台 TP8 D（8 × H20-3e）解码阶梯测试 · 1P1D，P → D 走 MooncakeConnector · vLLM 上游 <code>cc1d020</code> + 修正 ①–⑥，全部实例 Model Runner V2 ·
    上下文 82–90K（81,920 token 共享前缀 + 唯一后缀，温度 0，ignore_eos，每请求 8192 token）· batch 4 → 52，每档 +4、稳定 3 s、测 15 s ·
    另以 AIPerf AgentX 负载实测 Dspark 接受率 · 2026-11-06，太极任务 1–3 的 6 台机器</div>
</header>
<main>
<nav class="toc">目录：<a href="#concl">核心结论</a><a href="#principle">原理</a><a href="#setup">实验设置</a><a href="#result">阶梯结果</a>
  <a href="#accept">Dspark 接受率与换算</a><a href="#humming">Humming 的 GEMM 选择</a><a href="#side">附带发现</a><a href="#caveat">口径与局限</a><a href="#repro">复现</a></nav>

<h2 id="concl">核心结论</h2>
<div class="box blue">
<ul class="notes">
  <li><b>Humming W4A8 对 D 有稳定收益，前提是用 indexed GEMM。</b>加 <code>VLLM_HUMMING_MOE_GEMM_TYPE=1</code> 后，每一档都比 Marlin 快：batch 4 时 1.13×，batch 20–52 时 1.23–1.29×，KV 容量不变。
    不加这个开关时 Humming 自动选 grouped GEMM，反而<span class="bad">慢 2–16%、KV 少 39%</span>。FP8 激活会改变数值（同一 prompt 输出不同），上线前需做精度评估。</li>
  <li><b>Dspark 的收益取决于接受率，阶梯负载严重高估。</b>阶梯负载（长文档续写，温度 0）接受长度 6.9 / 8，单开 Dspark 在 batch 4 时 3.4×；
    AIPerf AgentX 负载实测接受长度只有 <b>2.99</b>（草稿接受率 28%）。按 AgentX 接受率换算，单开 Dspark（Marlin）batch 4 时约 1.5×，
    batch 16–36 时<span class="bad">降到 0.71–0.50×</span>：每轮要验证 8 倍 token，Marlin 的 BF16 MoE 在 batch ≥ 12 后被算力封顶（约 900 tok/s）。</li>
  <li><b>两者叠加：Humming 让 Dspark 在大 batch 下不被算力封顶，但在 AgentX 接受率下，batch 20–35 时 Dspark 相对单开 Humming 已无增益。</b>
    阶梯负载下 4.2×（batch 4）→ 2.4×（batch 36）；按 AgentX 接受率换算为 1.84× → 1.04×（相对基线）、1.63× → 0.82×（相对单开 Humming）。
    k=7 的草稿在 AgentX 上大部分被拒，按实测各位置接受率，k=3 / k=2 的接受长度约 2.58 / 2.21，验证量只有一半左右，值得单独测。</li>
  <li><b>附带：D 的 <code>--max-num-batched-tokens</code> 决定了 D 的 KV 容量。</b>同一台 TP8 D，8192（此前正式实验的取值）时 KV 1,068,193 token，2048 时 2,723,846 token（2.55×）——
    D 只解码、用不到 8192 的 token 预算，却在显存探测时被按 8192 预留了激活显存。这对此前“TP8 D 被 KV 压力拖慢”的结论可能比上述两项都更直接。</li>
</ul>
</div>
<div class="scroll"><table>
  <tr><th>配置（单台 TP8 D）</th><th>KV token（日志值）</th><th>batch 4</th><th>batch 16</th><th>batch 24</th><th>batch 36</th><th>batch 52</th><th>AgentX 接受率换算（batch 16 / 36）</th></tr>
  <tbody id="concl-table"></tbody>
</table></div>
<p class="small">倍数为相对基线（Marlin）的 D 输出吞吐；“—”表示该配置未测到此 batch（KV 已满或停止）。换算列只对 Dspark 有意义，见第 5 节。</p>

<h2 id="principle">原理</h2>
<h3>解码一步的代价结构</h3>
<p>自回归解码每一步为 batch 里的每个请求各生成一个 token。小 batch 时，一步的时间主要花在把权重从显存读出来（MoE 专家权重尤其大），计算单元大部分空闲；
  batch 增大后，同一份权重被更多 token 共享，计算量随之上升，步长缓慢增长，单位时间产出的 token 数接近线性提高，直到计算或显存带宽饱和。
  长上下文的稀疏注意力还有一部分与上下文长度成正比的开销（索引器扫描压缩后的历史）。</p>
<h3>Humming W4A8：同样读 4 bit 权重，用 FP8 张量核计算</h3>
<p>DeepSeek V4 的专家权重以 MXFP4（4 bit 值 + 每 32 个元素一个 E8M0 缩放）存储。H20 没有 FP4 张量核：Marlin 走“只量化权重”（W4A16），在寄存器里把 4 bit 反量化成 BF16，再用 BF16 张量核计算；
  Humming 的 W4A8 同时把激活按 token 动态量化为 FP8，权重反量化为 FP8 后用 FP8 张量核计算——FP8 的峰值算力是 BF16 的两倍。两者读取的权重字节相同，
  所以纯访存受限的小 batch 收益有限，<b>每个专家分到的 token 越多（大 batch、投机解码的批量验证、prefill），W4A8 的优势越大</b>。
  MoE GEMM 有两种组织方式：grouped 按专家把 token 分组后做分组矩阵乘，indexed 按 token 索引直接取行计算；解码时每个专家只分到很少的 token，两者的效率与工作区开销差别很大（见第 6 节，实测为准）。</p>
<h3>Dspark：一次验证多个 token，换更少的解码步数</h3>
<p>投机解码先由一个小的草稿模型猜出后续 k 个 token，再让目标模型在一步内并行验证 k + 1 个位置，接受最长的正确前缀加一个修正 token。
  每轮产出的平均 token 数称为接受长度（含修正 token，上限 k + 1）。吞吐 ≈ batch × 接受长度 ÷ 每轮耗时：
  接受长度取决于内容有多“好猜”，每轮耗时随 batch ×（k + 1）增长。小 batch 时验证几乎免费，收益接近接受长度；batch 大到受算力约束后，被拒绝的草稿 token 白白占用算力，收益缩小甚至变负。
  Dspark 是 DeepSeek V4 自带的草稿模块：用目标模型第 58–60 层的隐藏状态，半自回归地一次生成一整块草稿（本检查点 <code>dspark_block_size=5</code>，推荐 k=7），带置信度头；
  上游后来加入的“自适应验证”可按置信度逐步裁剪验证长度，<b>cc1d020 没有这一功能</b>，本轮只能固定 k=7。</p>
<h3>为什么用解码阶梯而不是冷 prefill 微基准</h3>
<p>冷 prefill 微基准测的是 P 处理一段长 prompt 的时间，Dspark 只作用于解码，在那里看不到差别；Humming 若加在 P 上影响的是 prefill，加在 D 上影响的是解码。
  本轮要回答的是“D 的产出能提高多少”，所以用闭环阶梯：固定数量的请求“车道”各自循环发请求（完成即补），每档 batch +4，等 D 上实际在跑的请求数达到目标后，
  用 D 的生成计数器测 15 s 窗口的输出吞吐；等效单步时延 = batch ÷ 吞吐。上下文固定在 82–90K，与 AgentX 解码中请求的平均上下文（约 100K）同量级。</p>

<h2 id="setup">实验设置</h2>
<h3>机器与角色（2 个 P + 4 个 D）</h3>
<p>完整模型的权重约 865 GB，P 和 D 都至少要占一整台 8 卡，所以 6 台机器的分法是 2 个 P 服务 4 个 D。阶梯测试每个请求输出 8192 token，补请求很慢，一个 P 足够服务两个 D。
  Dspark 的草稿层有自己的滑窗 KV，P/D 交接时 KV 布局必须一致，所以 Dspark 的两个 D 配一个同样开了 Dspark 的 P。</p>
<table class="txt">
  <tr><th>角色</th><th>主机（太极任务）</th><th>配置</th></tr>
  <tr><td>P（普通）</td><td>28.12.27.241（任务 1）</td><td>Marlin、eager、前缀缓存，检查点间隔 16,384</td></tr>
  <tr><td>D 基线</td><td>28.12.27.103（任务 1）</td><td>Marlin</td></tr>
  <tr><td>D Humming</td><td>28.12.130.9（任务 1）</td><td>Humming W4A8：先自动（grouped），后 indexed（<code>VLLM_HUMMING_MOE_GEMM_TYPE=1</code>）</td></tr>
  <tr><td>P（Dspark）</td><td>28.12.24.230（任务 1）</td><td>Marlin、Dspark k=7、eager、前缀缓存，检查点间隔 2,048（16,384 时前缀命中只有 78%，见第 7 节）</td></tr>
  <tr><td>D Dspark</td><td>28.12.25.175（任务 2）</td><td>Marlin + Dspark k=7</td></tr>
  <tr><td>D Humming + Dspark</td><td>28.12.131.87（任务 3）</td><td>Humming W4A8 indexed + Dspark k=7</td></tr>
</table>
<h3>代码、模型与公共参数</h3>
<table class="txt">
  <tr><th>项</th><th>值</th></tr>
  <tr><td>vLLM</td><td>上游 <code>cc1d020</code> + 修正 ①–⑥（树 <code>/dockerdata/vllm_main_ab</code>），全部实例 <code>VLLM_USE_V2_MODEL_RUNNER=1</code>（Dspark 只支持 V2，统一 runner 以只差一个变量）；Humming 依赖 <code>humming-kernels 0.1.6</code></td></tr>
  <tr><td>模型</td><td>非 Dspark 实例：DeepSeek-V4-Pro <code>b5968e91</code>。Dspark 实例：<code>b5968e91</code> 的前 63 个分片 + DeepSeek-V4-Pro-DSpark（<code>7c09739f</code>）的第 64–66 分片（只含草稿模块 <code>mtp.*</code>）+ 其 config 与重建的 index。
    抽查 16 个主模型张量的字节与 <code>b5968e91</code> 完全一致；三个草稿分片 sha256 与 HF 一致</td></tr>
  <tr><td>D</td><td>TP8 + EP8、<code>FLASHMLA_SPARSE_DSV4</code>、<code>fp8_ds_mla</code> KV、FULL_DECODE_ONLY cudagraph（捕获到 512）、显存 0.93、<b>不开前缀缓存</b>（每个请求的完整上下文都从 P 拉）、<code>--max-num-batched-tokens 2048</code>（见第 7 节）</td></tr>
  <tr><td>交接</td><td>MooncakeConnector（RDMA，8 个 bond），不挂 store；代理 <code>mc_proxy.py</code></td></tr>
  <tr><td>Humming W4A8</td><td><code>--moe-backend humming</code> + <code>VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","group_size":0}'</code>（按 token 动态 FP8）</td></tr>
  <tr><td>Dspark</td><td><code>--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}'</code></td></tr>
  <tr><td>负载</td><td>L6 阶梯驱动的代理模式（<code>staircase_driver_mc.py</code>）：LongBench-v2 拼成的 81,920 token 前缀 + 唯一后缀，“续写”指令，温度 0，ignore_eos，max_tokens 8192</td></tr>
</table>

<h2 id="result">阶梯结果</h2>
<div class="legend" id="legend-global"></div>
<div class="grid" id="charts-main"></div>
<h3>逐档数据</h3>
<div class="scroll"><table id="stair-table"></table></div>
<p class="small">吞吐取 D 的生成计数器（Dspark 下只计被接受的 token）；Dspark 两组的“在跑”为窗口内 D 实际在跑请求数的均值（补请求期间略低于目标 batch）。
  基线在 batch 52 时 KV 达到 100%，Humming（grouped）在 batch 32 时达到 99%，两组 Dspark 在 batch 40 时填不满（KV 92–99% 或补请求跟不上）。</p>
<div class="box">
  <b>完整模型的纯解码在 batch 30 左右远未饱和。</b>基线 batch 32 的单步 42.5 ms，与 6 层模型阶梯外推到 61 层的 44.7 ms 吻合；batch 4 → 52 吞吐涨 4.7 倍。
  同一 batch 下 AgentX 正式实验里的等效单步（batch 27 时约 60 ms）明显更长，差别来自 D 的 KV 压力（抢占与重新加载），与此前的分析一致。
</div>

<h2 id="accept">Dspark 接受率与换算</h2>
<p>同一个 Dspark P/D 对，换成 AIPerf 的 AgentX 场景（<code>inferencex-agentx-mvp</code>，代理注入 thinking=high，16 并发，正式阶段 300 s），从 D 的计数器读取接受情况：
  9,896 轮草稿、19,715 个 token 被接受，<b>接受长度 2.99</b>（阶梯负载为 6.9），草稿接受率 28%。AIPerf 的 AgentX prompt 是按 token 数轨迹合成的，
  这是该基准下的接受率，不等同于真实 agent 流量。</p>
<div class="grid" id="charts-accept"></div>
<table id="est-table"></table>
<p class="small">换算方法：阶梯测得每轮耗时 = batch × 阶梯接受长度 ÷ 阶梯吞吐；AgentX 下吞吐 ≈ batch × 2.99 ÷ 每轮耗时（k 不变，每轮验证量不变）。
  忽略了接受长度变化对上下文增长的影响，属于估算。各位置接受率取自正式阶段中途的一次快照（2,355 轮）。</p>
<div class="box amber">
  <b>草稿长度。</b>AgentX 下第 1–7 个草稿位置的接受率是 0.70、0.51、0.37、0.25、0.16、0.10、0.06：后四个位置合计只多贡献 0.57 个 token，却占一半验证量。
  按这些接受率，k=3 时接受长度约 2.58、k=2 约 2.21，每轮验证量分别为 k=7 的 1/2 和 3/8。cc1d020 没有按置信度裁剪的自适应验证，固定 k 时，AgentX 这类负载应选短草稿；本轮未测 k&lt;7。
</div>

<h2 id="humming">Humming 的 GEMM 选择</h2>
<p>同一台机器（130.9）、同一份 Humming W4A8 配置，只改 <code>VLLM_HUMMING_MOE_GEMM_TYPE</code>：日志显示自动选择落在 grouped GEMM。</p>
<div class="grid" id="charts-humming"></div>
<ul class="notes">
  <li><b>KV 容量</b>：grouped 1,674,541 token，indexed 2,723,700 token（与 Marlin 的 2,723,846 相同）。grouped 在显存探测阶段占用了大得多的工作区——以默认的 <code>--max-num-batched-tokens 8192</code>，D 甚至在探测时 OOM。</li>
  <li><b>速度</b>：grouped 比 Marlin 慢 2–16%（batch 越大越慢），indexed 比 Marlin 快 13–29%。</li>
  <li><b>和 Dspark 叠加</b>：Dspark 每轮让每个专家分到约 8 倍的 token，W4A8 的 FP8 计算优势在这里最明显——阶梯负载下，Dspark + Humming 在 batch 36 时 1,899 tok/s，单开 Dspark（Marlin）只有 923 tok/s。</li>
</ul>

<h2 id="side">附带发现</h2>
<ul class="notes">
  <li><b>D 的 token 预算与 KV 容量。</b>vLLM 启动时按 <code>--max-num-batched-tokens</code> 跑一次假的前向来测激活显存，剩下的才给 KV。D 只解码（每步最多 batch ×（k + 1）个 token），
    8192 的预算毫无必要：同一台 TP8 D，8192 → 2048 后 KV 从 1,068,193 涨到 2,723,846 token（2.55×）。此前正式 AgentX 实验的 D 都用 8192，TP8 D 在 p256 时 KV 93–98%、频繁抢占，
    改为 2048 很可能直接缓解 KV 压力；需要注意 D 被抢占后若要本地重算，预算变小会让重算更慢。</li>
  <li><b>Dspark 占 D 的显存。</b>草稿模块（3 个约 14 GB 的分片，EP8 下每卡约 5 GB）让 D 的 KV 少 24%（2,723,846 → 2,083,163 token）。</li>
  <li><b>Dspark P 的前缀缓存。</b>检查点间隔 16,384 时，带 Dspark 的 P 前缀命中只有 78%（普通 P 为 99%），命中点停在 65,536 而不是 81,920，每个新请求要重算约 18K token；
    eager 模式下 prompt 吞吐约 3.3K tok/s，补请求跟不上，D 实际在跑的请求数掉到目标以下。改为 2,048 后命中约 97%。</li>
  <li><b>vLLM 缺陷：中断等 KV 的请求会让 D 引擎退出。</b>V2 + MooncakeConnector 下，请求在等 P 推送 KV 时被中断（客户端断连），之后 KV 才送达，
    <code>Scheduler._update_from_kv_xfer_finished</code> 中 <code>assert req_id in self.requests</code> 失败，EngineCore 退出（本轮停驱动时触发三次）。生产中客户端断连同样可能触发。</li>
  <li><b>同一 prompt 的输出因配置而异。</b>贪心解码下 Humming W4A8（FP8 激活）与 Dspark（多 token 并行验证改变了 GEMM 形状与舍入）的输出都与基线逐字不同；这不是精度评估。</li>
</ul>

<h2 id="caveat">口径与局限</h2>
<ul class="notes">
  <li>每个配置只跑一次；四台 D 分属三个太极任务的不同机器（同型号、软件逐字节一致）。</li>
  <li>D 统一用 Model Runner V2 与 <code>--max-num-batched-tokens 2048</code>，与此前正式 AgentX 实验（TP8 为 V1、8192）不同，绝对数不能直接对比，倍数可以参考。</li>
  <li>阶梯负载的接受率远高于 AgentX；第 5 节的 AgentX 换算假设每轮耗时只取决于 batch 与 k。AgentX 的 prompt 由 AIPerf 合成，真实 agent 流量的接受率可能不同。</li>
  <li>只测了 k=7，没有自适应验证；只测了 TP8 D，PP2×TP4 的 D 未测（自适应验证不支持流水线并行，cc1d020 的 V2 流水线并行 + Dspark 支持也在之后才合入上游）。</li>
  <li>Humming W4A8 改变数值，未做精度评估；Humming 用在 P 上（prefill）的效果未测。</li>
  <li>Dspark 两组为第五次运行的数据：前几次因被杀驱动遗留的工作进程继续发请求、残留的等 KV 请求导致 D 崩溃而作废（原始日志保留在各主机 <code>runs/r1/*try*</code>）。</li>
</ul>

<h2 id="repro">复现</h2>
<table class="txt">
  <tr><th>文件</th><th>作用</th></tr>
  <tr><td><code>start_stair.sh</code></td><td>启动单机 TP8 的 P 或 D：<code>STAIR_MOE_BACKEND</code>（marlin | humming）、<code>STAIR_W4A8</code>、<code>STAIR_SPEC_K</code>、<code>STAIR_RETENTION</code>、<code>STAIR_D_MAX_BATCHED_TOKENS</code>；额外环境变量（如 <code>VLLM_HUMMING_MOE_GEMM_TYPE=1</code>）直接传入</td></tr>
  <tr><td><code>launch.sh HOST ROLE TAG MODEL [KEY=VAL …]</code></td><td>从工作区机器远程启动一个实例（P 8100 / bootstrap 8998，D 8200）</td></tr>
  <tr><td><code>staircase_driver_mc.py</code></td><td>L6 阶梯驱动 + 代理模式（<code>--proxy-url</code>）、<code>--served-model</code>、<code>--parts-file</code>（预先编码的 prompt：<code>prompt_parts_81920.json</code>）</td></tr>
  <tr><td><code>make_merged_ckpt.py</code></td><td>拼装 <code>b5968e91</code> + Dspark 草稿分片的检查点（各 Dspark 主机 <code>/dockerdata/models/DeepSeek-V4-Pro-b5968e91-DSpark</code>）</td></tr>
  <tr><td><code>data/*.jsonl</code>、<code>RESULTS.md</code></td><td>各配置逐档结果（驱动的 <code>stairs.jsonl</code>）与文字摘要；原始日志在各主机 <code>/dockerdata/ukv3m/agentx_repro/stair_dsh/runs/{r1,r1b,r2}/</code></td></tr>
</table>
<p class="small">代理：<code>mc_proxy.py --port 18300 --prefiller-hosts P --prefiller-ports 8100 --prefiller-bootstrap-ports 8998 --decoder-hosts D --decoder-ports 8200</code>（各 D 主机本地）；
  驱动：<code>staircase_driver_mc.py --served-model dsv4-pro --proxy-url http://127.0.0.1:18300 --prefill-url http://P:8100 --decode-url http://127.0.0.1:8200 --parts-file prompt_parts_81920.json --start 4 --step 4 --max-bs N</code>。
  停止驱动时须连同其 multiprocessing 工作进程一起结束（按工作目录或进程组），否则遗留的工作进程会继续发请求。</p>
<footer>本页由 <code>pd_dsv4_run/stair_dspark_humming_20261106/build_report.py</code> 生成，数据与图表全部内嵌。</footer>
</main>
<script>
const D = /*DATA*/;
const NS = 'http://www.w3.org/2000/svg';
function S(tag, attrs, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
const fmt = (v, d = 0) => v == null ? '—' : Number(v).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const RUNS = D.runs, byKey = Object.fromEntries(RUNS.map(r => [r.key, r]));
const BS = [...new Set(RUNS.flatMap(r => r.rows.map(x => x.bs)))].sort((a, b) => a - b);
const val = (r, bs, f) => { const x = r.rows.find(y => y.bs === bs); return x ? f(x) : null; };
const base = byKey.base;
const AL_AGX = D.acc.agentx.al, ALS = { ds: D.acc.stair_ds.al, hds: D.acc.stair_hds.al };
const est = (key, bs) => { const t = val(byKey[key], bs, x => x.tok); return t == null ? null : t * AL_AGX / ALS[key]; };

// ---- interactive legend + charts ----
const listeners = [];
function legend(items, onChange, shape) {
  const hidden = new Set(), div = document.createElement('div'); div.className = 'legend';
  const spans = items.map(it => {
    const s = document.createElement('span'); s.title = '点击：显示 / 隐藏；双击：只看这一项';
    const i = document.createElement('i'); if (shape) i.className = shape; i.style.background = it.color;
    s.append(i, it.name); div.appendChild(s);
    s.onclick = () => { hidden.has(it.key) ? hidden.delete(it.key) : hidden.add(it.key); sync(); };
    s.ondblclick = () => { const solo = hidden.size === items.length - 1 && !hidden.has(it.key); hidden.clear(); if (!solo) items.forEach(o => o.key !== it.key && hidden.add(o.key)); sync(); };
    return [it.key, s];
  });
  const sync = () => { spans.forEach(([k, s]) => s.classList.toggle('off', hidden.has(k))); onChange(hidden); };
  return { el: div, hidden, set: (k, off) => { if (items.some(i => i.key === k)) off ? hidden.add(k) : hidden.delete(k); }, sync };
}
function lineChart(series, opt) {
  const W = 560, H = 290, L = 56, R = 14, T = 12, B = 30;
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  const pts = series.flatMap(s => s.pts.filter(p => p[1] != null));
  if (!pts.length) { S('text', { x: W / 2, y: H / 2, 'text-anchor': 'middle', fill: '#9aa1ad', 'font-size': 12 }, svg).textContent = '所有曲线已隐藏，点击图例恢复'; return svg; }
  const xs = opt.xs, xmin = xs[0], xmax = xs[xs.length - 1];
  let ymax = opt.yMax != null ? opt.yMax : Math.max(...pts.map(p => p[1])) * 1.08, ymin = opt.yMin || 0;
  const mag = Math.pow(10, Math.floor(Math.log10(ymax / 4))); const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => ymax / s <= 5);
  ymax = Math.ceil(ymax / step) * step;
  const x = v => L + (v - xmin) / (xmax - xmin) * (W - L - R), y = v => T + (1 - (v - ymin) / (ymax - ymin)) * (H - T - B);
  for (let v = ymin; v <= ymax + 1e-9; v += step) {
    S('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: '#eceff4' }, svg);
    S('text', { x: L - 6, y: y(v) + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: '#8a919d' }, svg).textContent = opt.yFmt ? opt.yFmt(v) : (v >= 1000 ? (v / 1000) + 'k' : +v.toFixed(2));
  }
  for (const v of xs) S('text', { x: x(v), y: H - 12, 'text-anchor': 'middle', 'font-size': 10, fill: '#5b6472' }, svg).textContent = v;
  S('text', { x: (L + W - R) / 2, y: H - 1, 'text-anchor': 'middle', 'font-size': 10, fill: '#8a919d' }, svg).textContent = opt.xLabel || '';
  if (opt.refY != null) S('line', { x1: L, x2: W - R, y1: y(opt.refY), y2: y(opt.refY), stroke: '#999', 'stroke-dasharray': '4 4' }, svg);
  S('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9cfd9' }, svg);
  for (const s of series) {
    const p = s.pts.filter(q => q[1] != null);
    S('polyline', { points: p.map(q => `${x(q[0])},${y(q[1])}`).join(' '), fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-dasharray': s.dash ? '6 4' : 'none' }, svg);
    for (const q of p) { const c = S('circle', { cx: x(q[0]), cy: y(q[1]), r: 3, fill: s.color, stroke: '#fff', 'stroke-width': 1 }, svg); S('title', {}, c).textContent = `${s.name} · ${opt.xLabel || ''} ${q[0]}：${opt.tip ? opt.tip(q[1]) : q[1]}`; }
  }
  return svg;
}
function barChart(groups, series, opt) {
  const W = 560, H = 290, L = 64, R = 10, T = 12, B = 34;
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  const vals = series.flatMap(s => s.v.filter(v => v != null));
  if (!vals.length) { S('text', { x: W / 2, y: H / 2, 'text-anchor': 'middle', fill: '#9aa1ad', 'font-size': 12 }, svg).textContent = '所有项已隐藏，点击图例恢复'; return svg; }
  let ymax = opt.yMax || Math.max(...vals) * 1.1; const mag = Math.pow(10, Math.floor(Math.log10(ymax / 4))); const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => ymax / s <= 5); ymax = Math.ceil(ymax / step) * step;
  const y = v => T + (1 - v / ymax) * (H - T - B), gw = (W - L - R) / groups.length, bw = Math.min(34, (gw - 12) / series.length);
  for (let v = 0; v <= ymax + 1e-9; v += step) { S('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: '#eceff4' }, svg); S('text', { x: L - 6, y: y(v) + 3.5, 'text-anchor': 'end', 'font-size': 10, fill: '#8a919d' }, svg).textContent = opt.yFmt ? opt.yFmt(v) : v; }
  groups.forEach((g, gi) => {
    const gx = L + gi * gw + gw / 2;
    S('text', { x: gx, y: H - 16, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#5b6472' }, svg).textContent = g;
    series.forEach((s, si) => {
      const v = s.v[gi]; if (v == null) return;
      const bx = gx - (series.length * bw) / 2 + si * bw;
      const r = S('rect', { x: bx + 1, y: y(v), width: bw - 2, height: H - B - y(v), fill: s.color, rx: 2 }, svg);
      S('title', {}, r).textContent = `${s.name} · ${g}：${opt.tip ? opt.tip(v) : v}`;
    });
  });
  S('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: '#c9cfd9' }, svg);
  return svg;
}
function card(host, title, unit, items, draw, opts = {}) {
  const d = document.createElement('div'); d.className = 'card';
  d.innerHTML = `<h3>${title}</h3><div class="unit">${unit}</div>`;
  const box = document.createElement('div');
  const lg = legend(items, h => box.replaceChildren(draw(h)), opts.shape);
  d.append(lg.el, box); box.appendChild(draw(lg.hidden)); host.appendChild(d);
  if (opts.linked) listeners.push((k, off) => { lg.set(k, off); lg.sync(); });
}
const items = rs => rs.map(r => ({ key: r.key, name: r.name, color: r.color }));
const vis = (rs, h) => rs.filter(r => !h.has(r.key));

// global legend (links every chart keyed by run)
{
  const g = legend(items(RUNS), () => {});
  g.el.querySelectorAll('span').forEach((s, i) => s.addEventListener('click', () => listeners.forEach(fn => fn(RUNS[i].key, g.hidden.has(RUNS[i].key)))));
  g.el.querySelectorAll('span').forEach(s => s.addEventListener('dblclick', () => RUNS.forEach(r => listeners.forEach(fn => fn(r.key, g.hidden.has(r.key))))));
  const lab = document.createElement('span'); lab.style.cursor = 'default'; lab.textContent = '全局图例（作用于本节所有图）：'; g.el.prepend(lab);
  document.getElementById('legend-global').replaceWith(g.el);
}
const main = document.getElementById('charts-main');
card(main, 'D 输出吞吐', 'tok/s，单台 TP8 D；Dspark 只计被接受的 token（阶梯负载接受率偏高，见第 5 节）', items(RUNS),
  h => lineChart(vis(RUNS, h).map(r => ({ name: r.name, color: r.color, pts: BS.map(bs => [bs, val(r, bs, x => x.tok)]) })), { xs: BS, xLabel: 'batch', tip: v => fmt(v) + ' tok/s' }), { linked: true });
card(main, '等效单步时延', 'ms / token = batch ÷ 吞吐（Dspark 为每个 token 的等效时间）', items(RUNS),
  h => lineChart(vis(RUNS, h).map(r => ({ name: r.name, color: r.color, pts: BS.map(bs => [bs, val(r, bs, x => x.step)]) })), { xs: BS, xLabel: 'batch', tip: v => fmt(v, 1) + ' ms' }), { linked: true });
card(main, '相对基线的吞吐倍数', '倍；虚线 = 1.0', items(RUNS.filter(r => r.key !== 'base')),
  h => lineChart(vis(RUNS.filter(r => r.key !== 'base'), h).map(r => ({ name: r.name, color: r.color, pts: BS.map(bs => { const b = val(base, bs, x => x.tok), t = val(r, bs, x => x.tok); return [bs, b && t ? t / b : null]; }) })), { xs: BS, xLabel: 'batch', refY: 1, yFmt: v => v.toFixed(1) + '×', tip: v => v.toFixed(2) + '×' }), { linked: true });
card(main, 'D 的 KV 容量', 'token（启动日志值），--max-num-batched-tokens 2048', items(RUNS),
  h => barChart(['KV token'], vis(RUNS, h).map(r => ({ name: r.name, color: r.color, v: [r.kv] })), { yFmt: v => (v / 1e6).toFixed(1) + 'M', tip: v => fmt(v) + ' token' }), { linked: true, shape: 'bar' });

// tables
{
  const tb = document.getElementById('concl-table');
  const cols = [4, 16, 24, 36, 52];
  for (const r of RUNS) {
    const tr = document.createElement('tr');
    const cells = cols.map(bs => { const b = val(base, bs, x => x.tok), t = val(r, bs, x => x.tok); if (!b || !t) return '—'; return r.key === 'base' ? fmt(t) + ' tok/s' : (t / b).toFixed(2) + '×'; });
    let estCell = '—';
    if (r.key === 'ds' || r.key === 'hds') estCell = [16, 36].map(bs => (est(r.key, bs) / val(base, bs, x => x.tok)).toFixed(2) + '×').join(' / ');
    tr.innerHTML = `<td>${r.name}</td><td>${fmt(r.kv)}</td>` + cells.map(c => `<td>${c}</td>`).join('') + `<td>${estCell}</td>`;
    tb.appendChild(tr);
  }
  const t = document.getElementById('stair-table');
  let head = '<tr><th>batch</th>' + RUNS.map(r => `<th style="color:${r.color}">${r.name}<br>tok/s · ms · KV</th>`).join('') + '</tr>';
  let body = BS.map(bs => '<tr><td>' + bs + '</td>' + RUNS.map(r => { const x = r.rows.find(y => y.bs === bs); return x ? `<td>${fmt(x.tok)} · ${fmt(x.step, 1)} · ${Math.round(x.kv * 100)}%${(r.key === 'ds' || r.key === 'hds') ? ' · 在跑 ' + fmt(x.running_mean, 1) : ''}</td>` : '<td>—</td>'; }).join('') + '</tr>').join('');
  t.innerHTML = head + body;
}

// acceptance
{
  const host = document.getElementById('charts-accept');
  const A = [{ key: 'stair_ds', name: `阶梯负载（Dspark Marlin，接受长度 ${D.acc.stair_ds.al}）`, color: '#f28e2b' },
             { key: 'stair_hds', name: `阶梯负载（Humming + Dspark，${D.acc.stair_hds.al}）`, color: '#e15759' },
             { key: 'agentx', name: `AgentX（接受长度 ${D.acc.agentx.al}）`, color: '#4e79a7' }];
  card(host, '各草稿位置的接受率', '第 i 个草稿 token 被接受的比例（k=7）', A,
    h => barChart([1, 2, 3, 4, 5, 6, 7].map(i => '位置 ' + i), A.filter(a => !h.has(a.key)).map(a => ({ name: a.name, color: a.color, v: D.acc[a.key].pos })), { yMax: 1, yFmt: v => Math.round(v * 100) + '%', tip: v => (v * 100).toFixed(1) + '%' }), { shape: 'bar' });
  const S2 = [{ key: 'base', name: '基线：Marlin', color: '#4e79a7', f: bs => val(base, bs, x => x.tok) },
              { key: 'humI', name: 'Humming W4A8 indexed', color: '#59a14f', f: bs => val(byKey.humI, bs, x => x.tok) },
              { key: 'ds', name: 'Dspark k=7（Marlin，AgentX 接受率换算）', color: '#f28e2b', f: bs => est('ds', bs), dash: true },
              { key: 'hds', name: 'Humming indexed + Dspark k=7（AgentX 换算）', color: '#e15759', f: bs => est('hds', bs), dash: true }];
  const xs = BS.filter(bs => bs <= 36);
  card(host, '按 AgentX 接受率换算的 D 吞吐', 'tok/s；虚线为换算值（阶梯每轮耗时 × 接受长度 2.99）', S2,
    h => lineChart(S2.filter(s => !h.has(s.key)).map(s => ({ name: s.name, color: s.color, dash: s.dash, pts: xs.map(bs => [bs, s.f(bs)]) })), { xs, xLabel: 'batch', tip: v => fmt(v) + ' tok/s' }));
  const t = document.getElementById('est-table');
  t.innerHTML = '<tr><th>batch</th><th>基线 tok/s</th><th>Humming indexed</th><th>Dspark（Marlin）阶梯 → AgentX 换算</th><th>Humming + Dspark 阶梯 → AgentX 换算</th><th>Humming + Dspark 相对单开 Humming（AgentX）</th></tr>' +
    xs.map(bs => { const b = val(base, bs, x => x.tok), hi = val(byKey.humI, bs, x => x.tok), ds = val(byKey.ds, bs, x => x.tok), hds = val(byKey.hds, bs, x => x.tok);
      const c = v => v == null ? '—' : `<span class="${v >= 1 ? 'good' : 'bad'}">${v.toFixed(2)}×</span>`;
      return `<tr><td>${bs}</td><td>${fmt(b)}</td><td>${c(hi / b)}</td><td>${(ds / b).toFixed(2)}× → ${c(est('ds', bs) / b)}</td><td>${(hds / b).toFixed(2)}× → ${c(est('hds', bs) / b)}</td><td>${c(est('hds', bs) / hi)}</td></tr>`; }).join('');
}

// humming grouped vs indexed
{
  const host = document.getElementById('charts-humming');
  const rs = [base, byKey.humG, byKey.humI];
  card(host, '等效单步时延：Marlin vs Humming grouped vs indexed', 'ms / token', items(rs),
    h => lineChart(vis(rs, h).map(r => ({ name: r.name, color: r.color, pts: BS.map(bs => [bs, val(r, bs, x => x.step)]) })), { xs: BS, xLabel: 'batch', tip: v => fmt(v, 1) + ' ms' }));
  card(host, 'KV 占用随 batch 的增长', '% of KV pool；grouped 的池子小 39%，batch 32 即用满', items(rs),
    h => lineChart(vis(rs, h).map(r => ({ name: r.name, color: r.color, pts: BS.map(bs => [bs, val(r, bs, x => x.kv * 100)]) })), { xs: BS, xLabel: 'batch', yMax: 100, yFmt: v => v + '%', tip: v => v.toFixed(0) + '%' }));
}
</script>
</body></html>
'''

if __name__ == '__main__':
    main()
