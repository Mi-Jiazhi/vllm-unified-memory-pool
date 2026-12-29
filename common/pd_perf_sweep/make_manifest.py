# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Write the report manifest (prose + derived tables) for build_html.py.

usage: make_manifest.py OUT.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import report_data as R  # noqa: E402

RUNS = "/dockerdata/perf_sweep/runs"
D = R.collect()
MICRO = D["micro"]


def f(v, d=1, unit=""):
    return "—" if v is None else f"{v:.{d}f}{unit}"


def itl(model, run, bs):
    row = D["models"][model]["e2e"].get(bs, {}).get(run)
    return row["itl"] if row and row["fits"] else None


def tput(model, run, bs):
    row = D["models"][model]["e2e"].get(bs, {}).get(run)
    return row["tput"] if row and row["fits"] else None


def ratio(a, b):
    return None if a is None or b is None else a / b


def cap(model, run):
    return D["models"][model]["capacity"].get(run, {})


def table(head, rows):
    h = "<table><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
    for r in rows:
        h += "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    return h + "</table>"


def e2e_rows(model, runs, labels, batches=("4", "8", "16", "24", "32", "48", "64")):
    rows = []
    for bs in batches:
        cells = [f"bs={bs}"]
        any_ = False
        for run in runs:
            row = D["models"][model]["e2e"].get(bs, {}).get(run)
            if not row:
                cells.append("—")
                continue
            any_ = True
            if row["fits"]:
                cells.append(f"{row['itl']:.1f} ms · {row['tput']:.0f} tok/s")
            else:
                cells.append(
                    f"<span class='up'>放不下：{row['running']:.0f} 运行 / "
                    f"{row['waiting']:.0f} 等待</span>"
                )
        if any_:
            rows.append(cells)
    return table(["目标批大小"] + labels, rows)


def capacity_table(model, runs, labels):
    rows = []
    for run, label in zip(runs, labels):
        c = cap(model, run)
        rows.append(
            [
                label,
                f"{c.get('pool_tokens') or 0:,}",
                f(c.get("slots_per_token"), 2),
                f"{(c.get('effective_tokens') or 0) / 1000:.0f}K",
                f(c.get("requests_at_14k"), 1),
                str(c.get("largest_batch_fit") or "—"),
            ]
        )
    return table(
        [
            "配置",
            "块池 token 数",
            "每 token 占用槽位",
            "有效 token 容量",
            "可容纳 14K 请求数",
            "实测能完整放下的最大批",
        ],
        rows,
    )


def ukv_table(model, run, base_run):
    rows = []
    for bs, o in D["models"][model]["ukv"].get(run, {}).items():
        b = itl(model, base_run, bs)
        rows.append(
            [
                f"bs={bs}",
                f(o["itl"]),
                f(b),
                f(ratio(o["itl"], b), 2, "×"),
                f(o["trace_step"]),
                f(o["host_wait"]),
                f(o["busy_frac"] * 100, 0, "%"),
                f(o["wait_completion"], 2),
                f(o["map_staging"], 2),
                f(o["mla_metadata"], 2),
                f(o["side_busy"], 1),
            ]
        )
    return table(
        [
            "批",
            "Unified KV ITL",
            "Baseline ITL",
            "倍数",
            "trace 单步",
            "等主机",
            "计算路径忙碌",
            "等 fetch 完成（内核）",
            "staging 索引映射",
            "FlashMLA 元数据",
            "旁路流忙碌",
        ],
        rows,
    )


def dense_table():
    rows = []
    for m, v in MICRO["dense_dsv32"].items():
        rows.append(
            [
                f"M={m}",
                f(v["vLLM CUTLASS"], 2),
                f(v["vLLM Triton"], 2),
                f(v["DeepGEMM"], 2),
                f(v["vLLM CUTLASS"] / v["DeepGEMM"], 2, "×"),
            ]
        )
    return table(
        [
            "M（批大小）",
            "CUTLASS（默认）",
            "Triton（默认配置）",
            "DeepGEMM",
            "DeepGEMM 加速比",
        ],
        rows,
    )


def moe_table(model):
    d, t = MICRO[f"moe_{model}_default"], MICRO[f"moe_{model}_tuned"]
    rows = []
    for m in d:
        rows.append(
            [f"M={m}", f(d[m], 0), f(t[m], 0), f((t[m] / d[m] - 1) * 100, 0, "%")]
        )
    return table(["M", "默认配置 µs/层", "调优配置 µs/层", "变化"], rows)


def raw_kernel_rows(model, runs, labels, pattern_key):
    rows = []
    for bs in ("4", "8", "16", "32", "48"):
        cells = [f"bs={bs}"]
        ok = False
        for run in runs:
            k = D["models"][model]["kernels"].get(run, {}).get(bs)
            if k:
                ok = True
                cells.append(f(k[pattern_key], 2))
            else:
                cells.append("—")
        if ok:
            rows.append(cells)
    return table(["批"] + labels, rows)


# --------------------------------------------------------------------------
DS = "dsv32"
M3 = "m3"
ds_b0, ds_b2, ds_u0, ds_u2 = "dsv32_base0", "dsv32_base2", "dsv32_ukv0", "dsv32_ukv2"
m3_b0, m3_b1, m3_u0, m3_u1 = "m3_base0", "m3_base1", "m3_ukv0", "m3_ukv1"

ds_cap = {r: cap(DS, r) for r in (ds_b0, ds_b2, ds_u0, ds_u2)}
m3_cap = {r: cap(M3, r) for r in (m3_b0, m3_b1, m3_u0, m3_u1)}


def pct(a, b):
    return None if a is None or b is None else (a / b - 1) * 100


INTRO = f"""
<div class="macro"><b>原理。</b>decode 一步的 GPU 时间可以拆成两部分：与批大小无关的固定部分（每层把稠密权重读一遍的 GEMM、每层两次张量并行
all-reduce 的往返延迟、内核发射与交接），以及随批大小增长的部分（注意力读 KV、MoE 被激活的专家数）。
把 KV 做<b>部分驻留</b>（只在 decode 侧保留被选中概率高的页，其余页留在 prefill 侧，按需经 NVLink 拉取）是用每步额外的
<b>取页（fetch）</b>、<b>拆分注意力 + 合并</b>与<b>主机侧簿记</b>（缺页检测、取页规划、准入）去换显存容量。它要划算，必须同时满足三点：
① 省下的显存真的变成了更大的批；② 常驻集合命中率足够高，取页量不随批大小线性增长；③ 取页与簿记不在关键路径上（被 CUDA graph 吸收、
或与计算重叠）。任何一点不成立，部分驻留都会让单步变慢而容量不增。</div>
<div class="micro"><b>总体结论（两个模型共同的形态）</b><ol style="margin:6px 0 0; padding-left:20px">
<li><b>算子优化先行，且收益集中在稠密 GEMM。</b>DeepSeek-V3.2 的稠密 FP8 block GEMM 默认走 CUTLASS，每步 366 次调用合计约 12 ms，
按每卡每步约 5 GB 权重算只有约 420 GB/s；换成 DeepGEMM 后降到约 2.7 ms，baseline 的 ITL 在 bs=4 从 {f(itl(DS, ds_b0, "4"))} ms 降到
{f(itl(DS, ds_b2, "4"))} ms（{f(pct(itl(DS, ds_b2, "4"), itl(DS, ds_b0, "4")), 0, "%")}），在 bs=48 从 {f(itl(DS, ds_b0, "48"))} 降到
{f(itl(DS, ds_b2, "48"))} ms。MoE 在 decode 区间已贴着 HBM 带宽（bs=32 时每卡每步读约 71 GB 专家权重 ≈ 4.8 TB/s × 14.8 ms），
Triton 调优只在 M≥64 有 11–30% 的收益（V3.2 在 M=96/128，M3 在 M=64/96/128），而两个模型的 baseline 分别只能放下约 48 和 24 个请求，
端到端看不到这部分收益。</li>
<li><b>Unified KV 的单步明显慢于 baseline。</b>同样能放下的批大小上（算子优化后），DeepSeek-V3.2 慢 {f(ratio(itl(DS, ds_u2, "4"), itl(DS, ds_b2, "4")), 1, "×")}（bs=4）到
{f(ratio(itl(DS, ds_u2, "24"), itl(DS, ds_b2, "24")), 1, "×")}（bs=24），MiniMax-M3 慢 {f(ratio(itl(M3, m3_u1, "4"), itl(M3, m3_b1, "4")), 1, "×")}（bs=4）到
{f(ratio(itl(M3, m3_u1, "24"), itl(M3, m3_b1, "24")), 1, "×")}（bs=24）。按各自能稳定运行的最大批比峰值吞吐：DeepSeek-V3.2 baseline 在 bs=48 为
{f(tput(DS, ds_b2, "48"), 0)} tok/s，Unified KV 在 bs=24 为 {f(tput(DS, ds_u2, "24"), 0)} tok/s；MiniMax-M3 baseline 在 bs=24 为 {f(tput(M3, m3_b1, "24"), 0)} tok/s，
Unified KV 在 bs=24 为 {f(tput(M3, m3_u1, "24"), 0)} tok/s。两者的共同根因是拆分 decode 的主机侧开销：每层在 CUDA graph 之外执行上百个张量算子
（V3.2 每步 11,210 个、baseline 178 个），GPU 大部分时间在等主机；V3.2 还要额外承担每步重复取页的等待（第一版关闭守恒池，缺页不准入、下一步重取），
其开销随批大小线性增长。</li>
<li><b>容量没有换回来。</b>按实测的"请求 token ÷ KV 占用率"折算，DeepSeek-V3.2 的有效 KV 容量从约 {f((ds_cap[ds_b2].get("effective_tokens") or 0) / 1000, 0)}K token
降到约 {f((ds_cap[ds_u2].get("effective_tokens") or 0) / 1000, 0)}K（indexer 区按主 KV 的页 stride 补齐，块池 token 数几乎减半，部分驻留省下的不足以弥补）；
MiniMax-M3 从约 {f((m3_cap[m3_b1].get("effective_tokens") or 0) / 1000, 0)}K 升到约 {f((m3_cap[m3_u1].get("effective_tokens") or 0) / 1000, 0)}K，只多出几个请求的余量。</li>
<li><b>超过容量后两者的失效方式不同。</b>baseline 会抢占请求并在 decode 侧本地重算 prefill，ITL 退化到秒级但服务不中断；Unified KV 要么因
staging 工作区覆盖不了当步缺页上界而报 peer-fetch 故障（fault 1002），要么在加大 staging 后因抢占后暖页 handoff 页数不一致而使 EngineCore 退出。</li>
</ol></div>
"""

DS_SUMMARY = f"""
<b>DeepSeek-V3.2（REAP-345B FP8，decode TP4 + EP，每卡 32 个本地专家）</b>
<ol style="margin:6px 0 0; padding-left:20px">
<li><b>baseline 的构成。</b>默认算子下 bs=4 单步约 {f(itl(DS, ds_b0, "4"))} ms，最大单项是稠密 FP8 GEMM（约 11.9 ms，45%），其次 MoE、TP 通信、
稀疏 MLA 与 indexer；bs 增大后 MoE（激活专家数）与稀疏 MLA（计算受限）线性增长，bs=48 时 MoE 约 18 ms、稀疏 MLA 约 11 ms。
GPU 始终不在等主机（主机领先 GPU 超过 20 ms）。</li>
<li><b>算子优化。</b>DeepGEMM 把稠密 GEMM 从约 12 ms 降到约 2.7–4.3 ms；吞吐在 bs=8/16/32/48 分别为
{f(tput(DS, ds_b2, "8"), 0)}/{f(tput(DS, ds_b2, "16"), 0)}/{f(tput(DS, ds_b2, "32"), 0)}/{f(tput(DS, ds_b2, "48"), 0)} tok/s（默认算子
{f(tput(DS, ds_b0, "8"), 0)}/{f(tput(DS, ds_b0, "16"), 0)}/{f(tput(DS, ds_b0, "32"), 0)}/{f(tput(DS, ds_b0, "48"), 0)}）。注意算子构成图里
MoE 在优化后"变长"是归因口径所致：shared expert 与 routed expert 在两条流上并行，并发时间按内核平分；稠密 GEMM 变快后重叠变少，
MoE 分到的时间变多，而 <code>fused_moe_kernel</code> 本身的耗时没有变（见第 7 节）。</li>
<li><b>Unified KV 的单步。</b>优化后算子下 bs=4/8/16/24 的 ITL 为 {f(itl(DS, ds_u2, "4"))}/{f(itl(DS, ds_u2, "8"))}/{f(itl(DS, ds_u2, "16"))}/{f(itl(DS, ds_u2, "24"))} ms，
baseline 为 {f(itl(DS, ds_b2, "4"))}/{f(itl(DS, ds_b2, "8"))}/{f(itl(DS, ds_b2, "16"))}/{f(itl(DS, ds_b2, "24"))} ms；bs=32 时 512 MiB 的 staging 覆盖不了缺页上界，服务报 fault 1002。增量由三块组成：主机侧（每步约 1,300 次内核发射、
63 段 graph，GPU 大量时间在等主机）、每层一次的取页完成等待（<code>ukv_wait_completion_in_graph_kernel</code>，随批大小线性增长）、
以及拆分注意力的额外内核（两次 FlashMLA、每层两次重算调度元数据、staging 索引映射）。bs=24 时准入线程上等待取页落地的内核每步约 130 ms，
单步已经被 peer-fetch 吞吐限住：守恒池关闭时缺页不进入常驻池，每一步都在重取。</li>
<li><b>容量与边界。</b>Unified KV 块池只有 baseline 的约一半（{ds_cap[ds_u2].get("pool_tokens") or 0:,} vs {ds_cap[ds_b2].get("pool_tokens") or 0:,} token），
每 token 只占 {f(ds_cap[ds_u2].get("slots_per_token"), 2)} 个槽位，折算有效容量约 {f(ds_cap[ds_u2].get("requests_at_14k"), 0)} 个 14K 请求，
baseline 约 {f(ds_cap[ds_b2].get("requests_at_14k"), 0)} 个。默认 512 MiB staging 只能覆盖约 24 个 decode 行的缺页上界。</li>
</ol>
"""

M3_SUMMARY = f"""
<b>MiniMax-M3（FP8-dynamic，decode TP4 + EP，块稀疏 GQA，每卡 32 个本地专家、top-4）</b>
<ol style="margin:6px 0 0; padding-left:20px">
<li><b>baseline 的构成。</b>bs=4/8/16/24 的 ITL 为 {f(itl(M3, m3_b0, "4"))}/{f(itl(M3, m3_b0, "8"))}/{f(itl(M3, m3_b0, "16"))}/{f(itl(M3, m3_b0, "24"))} ms，bs=32 起放不下。稠密层是 per-channel FP8
（CUTLASS scaled-mm，约 1.6 ms/步，已接近带宽），MoE 是主要的可变项；稀疏注意力与 indexer 都很轻。M3 的稀疏注意力在 baseline 下也会跳出
CUDA graph，所以 bs=4 时对 profiler 的主机开销敏感（trace 单步比 ITL 长约 35%，多出来的主要是 TP all-reduce 等最慢 rank）。</li>
<li><b>算子优化。</b>稠密层不适用 DeepGEMM（不是 128×128 block 量化）。MoE 调优在 M≤32 基本持平（±5%），在 M=64/96/128 降低 16%/14%/30%，
但 baseline 只能放下约 {f(m3_cap[m3_b1].get("requests_at_14k"), 0)} 个 14K 请求，端到端看不到这部分收益。</li>
<li><b>Unified KV 的单步。</b>bs=4/8/16/24 的 ITL 为 {f(itl(M3, m3_u1, "4"))}/{f(itl(M3, m3_u1, "8"))}/{f(itl(M3, m3_u1, "16"))}/{f(itl(M3, m3_u1, "24"))} ms（baseline
{f(itl(M3, m3_b1, "4"))}/{f(itl(M3, m3_b1, "8"))}/{f(itl(M3, m3_b1, "16"))}/{f(itl(M3, m3_b1, "24"))} ms）；随批大小增长得比 baseline 慢，因为固定的主机开销被更多请求分摊。
bs=32 时 KV 放不下，抢占后暖页 handoff 页数不一致，EngineCore 退出。与 V3.2 不同，M3 的 Unified KV 内核本身很轻（每步 1–4 ms），
几乎全部增量来自主机：每步约 1,500 次 CUDA runtime 调用、约 700 次内核发射（baseline 约 160 / 15），GPU 计算路径大量时间在等主机，
各 rank 主机进度不齐又让 all-reduce 在原地自旋。</li>
<li><b>容量与边界。</b>块池 {m3_cap[m3_u1].get("pool_tokens") or 0:,} vs {m3_cap[m3_b1].get("pool_tokens") or 0:,} token，每 token
{f(m3_cap[m3_u1].get("slots_per_token"), 2)} 个槽位，有效容量约 {f(m3_cap[m3_u1].get("requests_at_14k"), 0)} 个 14K 请求（baseline 约
{f(m3_cap[m3_b1].get("requests_at_14k"), 0)} 个）。M3 只有主 KV 部分驻留，index cache 与 3 个稠密层仍全量，可省的上限本来就有限。</li>
</ol>
"""


def extra(model):
    if model == DS:
        runs, labels = (
            [ds_b0, ds_u0, ds_b2, ds_u2],
            [
                "Baseline · 默认算子",
                "Unified KV · 默认算子",
                "Baseline · 算子优化",
                "Unified KV · 算子优化",
            ],
        )
        opt = f"""
<h3>7.1 稠密 FP8 block GEMM：CUTLASS / Triton / DeepGEMM（单卡微基准，按每步调用次数加权）</h3>
<div class="macro"><b>原理。</b>小 M 的 GEMM 是读权重受限的：理论下限是"权重字节 ÷ HBM 带宽"。tile 的 M 维远大于实际行数时，
大部分计算被浪费，线程块数也少，带宽用不满。专为小 M 设计的内核（交换 A/B、按 N 切更多块）能更接近带宽上限。</div>
{dense_table()}
<p class="note">形状取 DeepSeek-V3.2 在 TP4 下每步实际执行的 8 种稠密 FP8 GEMM（fused_qkv_a、q_b、indexer wq_b、o_proj 各 61 次，
shared expert 的 gate_up/down 各 58 次，前 3 层稠密 MLP 各 3 次，合计 366 次，与 trace 中的调用次数一致）。端到端 trace 中 CUTLASS 合计约 11.9 ms、
DeepGEMM 路径（<code>deep_gemm::fp8_gemm_kernel_swapAB</code> + 激活量化）约 2.7 ms。</p>
<h3>7.2 MoE Triton 调优（单卡微基准，每层 µs）</h3>
{moe_table("dsv32")}
<p class="note">调优在 decode 区间（M≤64）基本持平，因为此时 MoE 已经是读权重受限：bs=32 时每卡每步激活约 28/32 个本地专家、读约 71 GB，
14.8 ms 正好是 4.8 TB/s 的带宽时间。默认配置在 M>64 时切到 64 行 tile，调优后保持 16/32 行 tile，M=96/128 快 26%/11%。
另外，<code>benchmark_moe.py</code> 开 EP 时把专家数除以 4 而 top-k 仍为 8，路由密度是真实情况的 4 倍，小 M 的调优结论因此偏保守。</p>
<h3>7.3 原始内核耗时：MoE 没有变慢</h3>
{raw_kernel_rows(DS, [ds_b0, ds_b2], ["默认算子 fused_moe（ms/步）", "算子优化 fused_moe（ms/步）"], "moe_raw")}
<p class="note">第 4 节的算子构成按"并发内核平分重叠时间"计；这里是 <code>fused_moe_kernel</code> 的原始内核时长合计，优化前后基本一致。</p>
"""
        ukv = ukv_table(DS, ds_u2, ds_b2)
        cap_runs, cap_labels = [ds_b0, ds_u0, ds_b2, ds_u2], labels
    else:
        runs, labels = (
            [m3_b0, m3_u0, m3_b1, m3_u1],
            [
                "Baseline · 默认算子",
                "Unified KV · 默认算子",
                "Baseline · MoE 调优",
                "Unified KV · MoE 调优",
            ],
        )
        opt = f"""
<h3>7.1 MoE Triton 调优（单卡微基准，每层 µs）</h3>
{moe_table("m3")}
<p class="note">M3 的稠密层是 per-channel FP8（compressed-tensors），走 CUTLASS scaled-mm，每步约 1.6 ms，已接近带宽上限，DeepGEMM（128×128 block 量化）
不适用。MoE 调优只在 M≥48 有收益，而 baseline 能放下的批在 28 左右。</p>
"""
        ukv = ukv_table(M3, m3_u1, m3_b1)
        cap_runs, cap_labels = runs, labels
    return f"""
<h2>7. 算子优化、容量与 Unified KV 开销拆解</h2>
{opt}
<h3>{"7.4" if model == DS else "7.2"} 端到端：各配置在各批大小的 ITL 与吞吐</h3>
{e2e_rows(model, runs, labels)}
<h3>{"7.5" if model == DS else "7.3"} KV 容量</h3>
<div class="macro"><b>原理。</b>一个请求占用的 KV 显存 = 每 token 字节数 × 上下文长度；能同时 decode 的请求数 = 可用 KV 显存 ÷ 单请求占用。
部分驻留降低的是单请求占用，但如果为了支持它改变了 KV 的页几何（例如不同类型的 cache 被迫按同一页 stride 分配），块池本身也会缩小。
净效果要用"请求 token ÷ 占用率"直接测。</div>
{capacity_table(model, cap_runs, cap_labels)}
<p class="note">"有效 token 容量" = 批大小 × 被录时上下文中位数 ÷ KV 占用率（取 bs=4/8/16 的平均）；"每 token 占用槽位" = 块池 token 数 ÷ 有效 token 容量。
</p>
<h3>{"7.6" if model == DS else "7.4"} Unified KV 的单步开销拆解（{"算子优化后" if model == DS else "MoE 调优后"}）</h3>
{ukv}
<p class="note">ITL 为无 profiler 的稳态值；其余列取自 rank0 代表 step 的 trace（ms）。"等 fetch 完成"是计算流上每层一次的
<code>ukv_wait_completion_in_graph_kernel</code>（在流上自旋等取页落地）；"旁路流忙碌"几乎全部是准入线程上的 <code>ukv_wait_completion_kernel</code>，
可以看作每步 peer-fetch 从发起到落地的时长，它与计算路径并行，不直接计入单步。</p>
<h3>{"7.7" if model == DS else "7.5"} 可以继续优化的点</h3>
{OPPS[model]}
"""


OPPS = {
    DS: """<ol>
<li><b>把拆分 decode 的主机路径搬进 CUDA graph 或批量化。</b>每层约 184 个张量算子、22 次内核发射在 graph 之外执行，每步主机时间约等于单步时长。
缺页检测、源地址解析、元数据构造都可以按层预分配缓冲区后整体捕获（FULL graph），或至少把 61 层的规划合并成一次批处理。</li>
<li><b>打开准入 / 守恒池，避免每步重取。</b>第一版守恒池关闭，暖页全部 pin，缺页不进入常驻池，下一次被选中时重新取；取页等待因此随批大小线性增长
（bs=16 时每步约 90 ms 的 Unified KV 内核时间）。</li>
<li><b>FlashMLA 调度元数据每步算一次。</b>sparse FP8 decode 固定用 -1 补齐的 top-k，元数据与层无关；现在每层每个分支各算一次（122 次/步，约 2 ms），
baseline 每步只算 1 次（约 17 µs）。</li>
<li><b>indexer 区的页几何。</b>indexer K cache（每 token 132 B）按主 KV（656 B）的页 stride 补齐，块池 token 数因此几乎减半，抵消了部分驻留的收益；
indexer 与主 KV 分别成组、各用自己的页大小，才能把省下的显存变成容量。</li>
<li><b>staging 随并发的伸缩。</b>默认 512 MiB 只覆盖约 24 行；加到 2 GiB 后块池从 37.3 万降到 21.2 万 token。按实际缺页（而非静态上界）分配、
或让取页按批分段，都能避免 staging 吃掉容量。</li>
<li><b>抢占路径。</b>放不下时 baseline 会抢占重算，Unified KV 则因暖页 handoff 页数不一致而崩溃；需要让被抢占的 handoff 请求回退到完整传输或重新 handoff。</li>
</ol>""",
    M3: """<ol>
<li><b>主机路径。</b>M3 的 Unified KV 内核很轻，增量几乎全在主机：57 个稀疏层每层约 12 次内核发射和对应的 Python 簿记在 graph 之外执行。
与 V3.2 相同，把每层的缺页检测 / 源地址解析捕获进 graph 或跨层批量化是收益最大的方向。</li>
<li><b>rank 间同步。</b>主机进度不齐让 lamport all-reduce 自旋（trace 中 bs=4 时 TP 通信被放大到 20–35 ms）；主机路径变短后这部分会一起消失。</li>
<li><b>容量上限。</b>只有主 KV 部分驻留，index cache 与稠密层全量。若要明显扩容，需要评估 index cache 是否也能分层驻留，或降低其精度。</li>
<li><b>staging 行数与抢占。</b>原回归脚本把 decode 行数上限设为 16，只覆盖 bs≤16（bs=32 时报 fault 1002）；本报告用 32。超过 KV 容量时同样会因暖页
handoff 页数不一致而崩溃。</li>
</ol>""",
}

NOTES = """
<ul class="note">
<li><b>为什么换了权重。</b>原版 DeepSeek-V3.2（FP8，约 642 GiB）与 MiniMax-M3（bf16，约 795 GiB）在每个角色 4 张 H20 上都放不下，此前的适配脚本把路由专家放在主机内存经 UVA 读取。
这样 decode 被 PCIe 主导（实测 V3.2 bs=1 约 2.1 tok/s、M3 约 6 tok/s），KV 显存也毫无压力（V3.2 decode 侧 239 万 token），无法评估 Unified KV。
本报告改用能完整放进 4 卡的同架构权重：<code>cerebras/DeepSeek-V3.2-REAP-345B-A37B</code>（FP8 128×128 block，61 层、indexer 不变，路由专家 256→128、每 token 仍激活 8 个；
本地目录只把 <code>config.json</code> 的架构名改成 <code>DeepseekV32ForCausalLM</code>）与 <code>EmbeddedLLM/MiniMax-M3-FP8-dynamic</code>（权重 per-channel、激活 per-token 动态 FP8，专家数不变）。
两者的注意力、indexer 与 KV 布局与原版一致；REAP 在大批下激活的本地专家更少，MoE 时间略低于原版。</li>
<li><b>M3 FP8 的一处修复。</b>compressed-tensors 的 FP8 MoE 方法在构造量化配置时没有传 <code>swiglu_alpha</code>/<code>swiglu_beta</code>，M3 的 swigluoai 激活退化成 α=1、β=0，输出是乱码；
补上这两个参数后输出正常。修复前的数据已作废。</li>
<li><b>拓扑与负载。</b>prefill TP4（GPU 0–3，eager）、decode TP4 + EP（GPU 4–7），NIXL 传输；每请求 12,000 token（LongBench-v2 不同文档），<code>ignore_eos</code>，
<code>max_model_len</code>=32768 让请求一直 decode，测完由客户端断开中止。被录时上下文约 12.3K–16.4K（先到的请求已多解码了一段）。不开 prefix caching。</li>
<li><b>Baseline 与 Unified KV。</b>baseline 只开 P/D 分离（<code>UNIFIED_KV=0</code>），decode 全量驻留，FULL_AND_PIECEWISE CUDA graph。Unified KV 开 peer-fetch（MPS）、
暖页策略 score_topk、常驻比例 0.4、守恒池关闭（与适配文档第一版一致）；V3.2 decode 为 PIECEWISE graph，M3 为 FULL_AND_PIECEWISE 且稀疏注意力无条件跳出 graph。
staging：V3.2 用默认 512 MiB，M3 decode 行数上限 32。capture 档位 [1,2,4,8,16,32,64,96,128]，bs=24 补齐到 32 行。</li>
<li><b>算子配置。</b>"默认算子"：MoE 用 Triton 默认配置，V3.2 稠密层走 CUTLASS。"算子优化"（只作用于 decode 实例，prefill 保持一致）：MoE 用在 H20-3e 上调优的 Triton 配置
（M=1–256），V3.2 稠密层改用 DeepGEMM（<code>VLLM_USE_DEEP_GEMM=1</code>，MoE 仍为 Triton）。M3 只有 MoE 调优。</li>
<li><b>指标口径。</b>ITL 与吞吐取自 decode 引擎 Prometheus 计数器在 15 s 稳态窗口内的差分，窗口内不开 profiler；之后用 torch.profiler 无栈录 6 个 step（<code>max_iterations=5</code>），
取 4–5 个完整 step 的周期作为 step 时长。</li>
<li><b>profiler 口径。</b>DeepSeek-V3.2 的 baseline（bs=4–32）用 CPU+CUDA trace，以 <code>execute_context_*</code> 注解切分 step；其余（含全部 M3 与 Unified KV）用只开 CUDA activity 的 trace
（保留内核与 CUDA runtime 发射事件），以每步一次的 logits all-gather 切分 step。原因：CPU 算子跟踪每个算子要花微秒级主机时间，对主机受限的配置扰动很大
（V3.2 Unified KV bs=4 时 CPU+CUDA trace 单步 87 ms，无 profiler 的 ITL 63 ms）。第 2 节表格最后一列给出了每个数据点的 trace/ITL 比值。</li>
<li><b>计算路径与空闲。</b>计算路径 = 模型线程发射的全部内核（eager + 所有 graph 内核，含并行分支）；其他线程发射的内核（取页、准入、发布）计为旁路流。并发内核按时间平分。
空闲分三类：交接间隙（已排队、&lt;20 µs）、依赖等待（已排队、≥20 µs）、等主机发射（下一个内核的发射调用在空闲开始之后才结束）。</li>
<li><b>放不下的批大小。</b>baseline 超过容量时被抢占的请求要在 decode 侧本地重算 prefill，此时的 ITL 与 trace 主要反映抢占重算，只用于说明容量边界；
Unified KV 超过 staging 或 KV 容量时服务直接失败，对应批大小没有数据。</li>
<li><b>生成方式。</b><code>pd_perf_sweep/run_pd_perf.sh</code>（启动 + 扫描）、<code>bs_sweep_driver.py</code>（并发驱动、稳态窗口、有界 profile）、<code>step_breakdown.py</code>（每个 trace 一份分解）、
<code>report_data.py</code> + <code>make_manifest.py</code> + <code>build_html.py</code>（本报告）；MoE 调优用 <code>benchmarks/kernels/benchmark_moe.py</code>，稠密 GEMM 微基准用
<code>pd_perf_sweep/dense_microbench.py</code>。</li>
</ul>
"""


def model_entry(model):
    if model == DS:
        cfgs = [
            ("base0", "Baseline · 默认算子", ds_b0),
            ("ukv0", "Unified KV · 默认算子", ds_u0),
            ("base2", "Baseline · 算子优化", ds_b2),
            ("ukv2", "Unified KV · 算子优化", ds_u2),
        ]
        pairs = [
            ["base0", "ukv0", "默认算子：Baseline → Unified KV"],
            ["base2", "ukv2", "算子优化后：Baseline → Unified KV"],
            ["base0", "base2", "Baseline：默认算子 → 算子优化"],
        ]
        label, sub, summ = (
            "DeepSeek-V3.2",
            (
                "REAP-345B-A37B FP8 · 61 层 sparse MLA（DSA，top-2048）· decode TP4 + EP（每卡 32 专家）"
            ),
            DS_SUMMARY,
        )
    else:
        cfgs = [
            ("base0", "Baseline · 默认算子", m3_b0),
            ("ukv0", "Unified KV · 默认算子", m3_u0),
            ("base1", "Baseline · MoE 调优", m3_b1),
            ("ukv1", "Unified KV · MoE 调优", m3_u1),
        ]
        pairs = [
            ["base0", "ukv0", "默认算子：Baseline → Unified KV"],
            ["base1", "ukv1", "MoE 调优后：Baseline → Unified KV"],
            ["base0", "base1", "Baseline：默认算子 → MoE 调优"],
        ]
        label, sub, summ = (
            "MiniMax-M3",
            (
                "FP8-dynamic · 60 层（57 层块稀疏 GQA + 3 层稠密）· decode TP4 + EP（每卡 32 专家）"
            ),
            M3_SUMMARY,
        )
    return {
        "key": model,
        "label": label,
        "subtitle": sub,
        "summary_html": summ,
        "extra_html": extra(model),
        "configs": [
            {"key": k, "label": lab, "run": f"{RUNS}/{run}"} for k, lab, run in cfgs
        ],
        "baseline_pairs": pairs,
        "batches": ["4", "8", "16", "24", "32", "48", "64"],
    }


manifest = {
    "title": "DeepSeek-V3.2 / MiniMax-M3：Unified KV 与纯 P/D baseline 的 decode 批大小剖析",
    "subtitle": (
        "H20-3e × 8 · prefill TP4 / decode TP4 + EP · 每请求 12K 输入 · 在 decode 并发达到目标批大小时测稳态 ITL 并录 6 个 step · "
        "torch.profiler 无栈 trace · decode 算子优化：MoE Triton 调优 + DeepGEMM 稠密 GEMM"
    ),
    "intro_html": INTRO,
    "notes_html": NOTES,
    "models": [model_entry(DS), model_entry(M3)],
}
Path(sys.argv[1]).write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("ok")
