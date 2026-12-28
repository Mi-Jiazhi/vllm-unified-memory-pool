#!/usr/bin/env python3
"""report_hisparse_burst45.html: HiSparse on / off, P with Humming (burst45_hs2_S) and Marlin (burst45_hs3_S)."""

import html
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEAD = ['并发', '布局', 'HiSparse', '窗口 tok/s', 'req/s', 'TTFT 均值 / p90 s', 'ITL ms', 'D 每台在跑', 'D KV 均值 / 峰值',
        'D capacity', 'D 抢占', 'P 排队', 'P KV', '接受长度', '命中率', '主机→显存 GB/s', '瓶颈 P/D/同/节奏 %',
        '5 min 窗口（最大偏离）', '错误']


def rows(marlin: bool) -> list:
    args = [sys.executable, str(HERE / 'hs_table.py'), '--json'] + (['--marlin'] if marlin else [])
    return json.loads(subprocess.check_output(args))


def pct(a: float, b: float) -> float:
    return (b - a) / a * 100


def td(value) -> str:
    return f'<td>{html.escape(str(value))}</td>'


def table(rs: list) -> str:
    body = []
    for r in rs:
        hit = f"{100 * r['hs_hit']:.1f}%" if r['hs_hit'] is not None else '—'
        h2d = f"{r['hs_h2d_gb_s']:.1f}" if r['hs_h2d_gb_s'] is not None else '—'
        cells = [r['parallel'], r['layout'], r['arm'], f"{r['tok_s']:,.0f}", f"{r['req_s']:.2f}",
                 f"{r['ttft_s']:.1f} / {r['ttft_p90_s']:.1f}", f"{r['itl_ms']:.1f}", f"{r['d_running']:.1f}",
                 f"{100 * r['d_kv']:.0f}% / {100 * r['d_kv_max']:.0f}%", f"{r['d_capacity']:.1f}",
                 f"{r['d_preemptions']:.0f}", f"{r['p_waiting']:.1f}", f"{100 * r['p_kv']:.0f}%", f"{r['accept_len']:.2f}",
                 hit, h2d, '/'.join(f'{v:.0f}' for v in r['share']),
                 f"{r['win5_min']:,.0f}–{r['win5_max']:,.0f}（{100 * r['win5_dev']:.1f}%）", r['errors']]
        cls = ' class="on"' if r['arm'] == '开' else ''
        body.append(f'<tr{cls}>' + ''.join(td(c) for c in cells) + '</tr>')
    return '<table><tr>' + ''.join(f'<th>{h}</th>' for h in HEAD) + '</tr>' + ''.join(body) + '</table>'


def deltas(rs: list) -> str:
    out = []
    for off, on in zip(rs[::2], rs[1::2]):
        cells = [f"{off['parallel']} / {off['layout']}", f"{pct(off['tok_s'], on['tok_s']):+.1f}%",
                 f"{pct(off['req_s'], on['req_s']):+.1f}%", f"{pct(off['ttft_s'], on['ttft_s']):+.0f}%",
                 f"{pct(off['itl_ms'], on['itl_ms']):+.0f}%", f"{pct(off['d_running'], on['d_running']):+.0f}%",
                 f"{off['d_preemptions']:.0f} → {on['d_preemptions']:.0f}", f"{100 * off['d_kv']:.0f}% → {100 * on['d_kv']:.0f}%"]
        out.append('<tr>' + ''.join(td(c) for c in cells) + '</tr>')
    head = ['并发 / 布局', '窗口 tok/s', 'req/s', 'TTFT 均值', 'ITL', 'D 每台在跑', 'D 抢占', 'D KV 均值']
    return '<table><tr>' + ''.join(f'<th>{h}</th>' for h in head) + '</tr>' + ''.join(out) + '</table>'


def main() -> None:
    hum, mar = rows(False), rows(True)
    doc = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>DSv4 Pro HiSparse：AgentX burst 64 卡 D 开 / 关</title>
<style>body{{font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;margin:24px;max-width:1500px;color:#222}}
table{{border-collapse:collapse;margin:10px 0 22px;font-size:13px}}th,td{{border:1px solid #ccc;padding:4px 8px;text-align:right;white-space:nowrap}}
th{{background:#f2f4f7}}td:nth-child(-n+3){{text-align:left}}tr.on td{{background:#f4fbf4}}h2{{margin-top:30px}}code{{background:#f4f4f4;padding:1px 4px}}
.note{{color:#555;font-size:13px}}</style></head><body>
<h1>DeepSeek-V4-Pro HiSparse：64 卡 TP8 4P4D / 5P3D，AgentX burst p128 / p256，D 开 / 关</h1>
<p class="note">2026-11-09 / 11-10。代码：vLLM PR #53592（head <code>e75ab15c</code>，基线上游 main <code>d3a3230931</code>）+ 本地补丁 <code>pd_dsv4_run/hisparse_nixl_pd_fix.patch</code>（11 个文件）。
P→D 走 NIXL，P 与 D 都接 Mooncake store（1,800 GB）。共同配置：MTP k=2（probabilistic）、D Humming W4A8 indexed + CUDA graph（FULL_DECODE_ONLY）、D chunk 2048、P chunk 8192、retention 2048、
max-model-len 262144、<code>fp8_ds_mla</code>、EP、V2 runner。开档只在 D 的 MultiConnector 加 <code>HiSparseConnector(host_pool_gib=256)</code>。
两组只差 P 的 MXFP4 MoE 后端：本树默认 Humming（<code>burst45_hs2_S</code>），以及与 64 卡 burst 报告一致的 Marlin（<code>burst45_hs3_S</code>，<code>--moe-backend marlin</code>）。
负载：AIPerf <code>inferencex-agentx-mvp</code>，burst 起步，2,700 s + 600 s grace，统计第 15–45 min，seed 42。每档跑一次，单次波动约 ±2%，|差| &gt; 3% 才算差异。</p>
<h2>摘要</h2><ul>
<li><b>HiSparse 只在 D 受 KV 限制时有益</b>：唯一受限的一档是 P 用 Humming 的 p256 5P3D（关：D KV 96%、抢占 322），开后吞吐 +11.8%、TTFT −61%、抢占清零，ITL +49%。</li>
<li><b>P 用 Marlin 时 HiSparse 无收益</b>：P 慢、D 始终不受 KV 限制（p256 5P3D 关档 D KV 44%、抢占 0），开档吞吐 −4% ~ −8.5%（p256 5P3D 在波动内），ITL +30% ~ +52%。</li>
<li><b>P 用 Humming 时，D 不受限的三档</b>：p128 两布局 −5.8% / −6.9%，p256 4P4D 在波动内（−0.7%，P 受限）。</li>
<li><b>静态容量</b>：D 262K 并发上限 5.77x → 7.63x（+32%）；热缓冲命中率 95.2–95.5%。</li>
<li><b>与 64 卡 burst 报告</b>：P 用 Marlin 的 A8m p256 关档 2,103 vs 报告 2,067（+1.7%），两份报告的吞吐差距主要来自 P 的 MoE 后端（同树 A/B：Humming prefill 快 1.51–1.67 倍）。
B8m p256 关档 2,664 vs 2,412（+10%），报告里 Mooncake 下 D 被预留占满（KV 98%、抢占 555），本轮 NIXL 下 D KV 44%。</li></ul>
<h2>P 用 Humming（本树默认，<code>burst45_hs2_S</code>）</h2>{table(hum)}<h3>开相对关</h3>{deltas(hum)}
<h2>P 用 Marlin（与 64 卡 burst 报告一致，<code>burst45_hs3_S</code>）</h2>{table(mar)}<h3>开相对关</h3>{deltas(mar)}
<h2>D 静态容量（启动日志）</h2>
<table><tr><th>项</th><th>关</th><th>开</th></tr>
<tr><td>每卡 KV 显存</td><td>23.74 GiB</td><td>23.21 GiB + 主机池 255.8 GiB</td></tr>
<tr><td>262K 并发上限</td><td>5.77x（1,512,012 token）</td><td>7.63x（HiSparse 稳态 7.67x）</td></tr>
<tr><td>热缓冲</td><td>—</td><td>top_k 1024、每请求 4096 行</td></tr></table>
<h2>执行中修复的问题（均已进补丁 / 脚本）</h2><ol>
<li>store worker 用扩展前的 <code>cache_config.num_gpu_blocks</code> 注册 KV（本树默认开可扩展 KV cache）→ P 启动断言；改用 connector 的 <code>kv_cache_config.num_blocks</code>。</li>
<li>早先“跳过滑窗组”的 store 补丁是误诊（本树所有显存 KV 组共用一个块池），它让 SWA 组写入 <code>INVALID_PARAMS</code>、store 命中为 0；撤掉后 store 命中 21,760 / 21,900。</li>
<li>HiSparse D 每个 TP rank 注册 275 GB 共享主机池时，驱动的 order-10 连续页分配在碎片化主机上失败；启动前 <code>compact_memory</code>。</li>
<li>P 端调度停摆（持有已加载前缀的等待请求互相等块，在跑为 0）；移植原生修正 ④ 的停摆兜底（10 s 后释放持块最多的等待请求）。</li>
<li>代理 <code>mc_proxy.py --pd-protocol nixl</code>；<code>start_main.sh</code> 加 NIXL / HiSparse / PR 树运行时 / P MoE 后端开关。</li></ol>
<p class="note">口径：本树 P / D 的 token 容量约为原生 cc1d020 的一半到六成；与 <code>vllm_main_ab</code> + Mooncake 的结果只作量级参考。
P 用 Humming 组的 B8m 关 p128 为补跑（<code>B8m_5p3d_nx_b_r2</code>）。详细记录见 <code>pd_dsv4_run/PLAN_hisparse_dsv4_flash_1p1d.md</code> §10。</p>
</body></html>"""
    (HERE / 'report_hisparse_burst45.html').write_text(doc, encoding='utf-8')
    print('written', len(doc))


if __name__ == '__main__':
    main()
