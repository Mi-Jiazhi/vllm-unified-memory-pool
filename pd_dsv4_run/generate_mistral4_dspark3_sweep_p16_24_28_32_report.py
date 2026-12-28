#!/usr/bin/env python3
"""Generate 6-panel concurrency sweep figures (P=16, 24, 28, 32) and standalone HTML report
for 32-card (2P2D) Mistral-Large-4-1T-A52B-NVFP4 + DSpark (k=3) AgentX ISL~512K:
  - V2 Base DP8
  - V2 HiSparse DP8
  - V1-UKV TP4 (CSA16 + NVLS + FSG next_n=4 + SJF-Fix)
"""

import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")
FIG_DIR = REPO_DIR / "figures_mistral4_ukv_dspark3_isl512k_20261130"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SWEEP_JSON = Path(
    "/dockerdata/ukv3m/agentx_repro/runs12n/"
    "agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4/"
    "sweep_3sys_p16_24_28_32_dspark3_isl512k.json"
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.85,
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfdff",
    }
)

SYS_ORDER = ["base_dp8", "hisparse_dp8", "ukv_tp4"]
SYS_LABEL = {
    "base_dp8": "V2 Base DP8 (HBM Only)",
    "hisparse_dp8": "V2 HiSparse DP8 (HBM+64G Host)",
    "ukv_tp4": "V1-UKV TP4 (CSA16+NVLS+FSG4)",
}
SYS_COLOR = {
    "base_dp8": "#64748b",
    "hisparse_dp8": "#f59e0b",
    "ukv_tp4": "#059669",
}
SYS_MARKER = {"base_dp8": "s", "hisparse_dp8": "^", "ukv_tp4": "o"}
PS = ["16", "24", "28", "32"]
P_INT = [16, 24, 28, 32]


def plot_6panel_sweep(win_data: dict, title_tag: str, out_png: Path):
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 10.6), dpi=220)
    fig.suptitle(
        f"Mistral-Large-4-1T-A52B-NVFP4 + DSpark (k=3) | 32×H20-3e (2P2D) | "
        f"Concurrency Sweep P=16, 24, 28, 32 — {title_tag}",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )

    x = np.arange(len(PS))
    w = 0.26

    # --- (a) Raw Window Output Throughput & Completed Requests ---
    ax = axes[0, 0]
    for i, sk in enumerate(SYS_ORDER):
        vals = [win_data[sk][p]["send_window"]["output_tok_s_est"] for p in PS]
        reqs = [win_data[sk][p]["profile_requests"] for p in PS]
        bars = ax.bar(
            x + (i - 1) * w,
            vals,
            width=w,
            color=SYS_COLOR[sk],
            edgecolor="#1e293b",
            lw=0.65,
            label=SYS_LABEL[sk],
        )
        for b, v, r in zip(bars, vals, reqs):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 5,
                f"{v:.0f}\n({r}r)",
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
                linespacing=0.95,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([f"P={p}" for p in PS], fontweight="bold")
    ax.set_ylabel("Raw Window Gen Throughput (tok/s)")
    ax.set_ylim(0, max(480, ax.get_ylim()[1] * 1.18))
    ax.set_title("(a) Raw Output Throughput (tok/s) & Completed Reqs")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.93)

    # Helper for SLA Goodput + Attainment % grouped bar panels
    def sla_bar_panel(ax, tier_key: str, panel_title: str, ymax_floor: float):
        for i, sk in enumerate(SYS_ORDER):
            vals = [win_data[sk][p]["joint_sla"][tier_key]["joint_goodput_tok_s"] or 0.0 for p in PS]
            atts = [win_data[sk][p]["joint_sla"][tier_key]["joint_attainment_pct"] for p in PS]
            bars = ax.bar(
                x + (i - 1) * w,
                vals,
                width=w,
                color=SYS_COLOR[sk],
                edgecolor="#1e293b",
                lw=0.65,
                label=SYS_LABEL[sk],
            )
            for b, v, a in zip(bars, vals, atts):
                att_s = f"{a:.1f}%" if a < 10.0 else f"{a:.0f}%"
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 3,
                    f"{v:.0f}\n{att_s}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    linespacing=0.95,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([f"P={p}" for p in PS], fontweight="bold")
        ax.set_ylabel("Joint SLA Goodput (tok/s)")
        ax.set_ylim(0, max(ymax_floor, ax.get_ylim()[1] * 1.22))
        ax.set_title(panel_title)
        ax.grid(True, axis="y")

    sla_bar_panel(axes[0, 1], "standard_25ms_15s", "(b) Standard (ITL ≤ 25ms ∧ TTFT ≤ 15s) Goodput & Att%", 240)
    sla_bar_panel(axes[0, 2], "relaxed_28p6ms_30s", "(c) Relaxed (ITL ≤ 28.6ms ∧ TTFT ≤ 30s) Goodput & Att%", 380)
    sla_bar_panel(axes[1, 0], "longctx_28p6ms_60s", "(d) LongCtx (ITL ≤ 28.6ms ∧ TTFT ≤ 60s) Goodput & Att%", 410)

    # --- (e) Per-Request ITL P50 & P90 vs Concurrency ---
    ax = axes[1, 1]
    for sk in SYS_ORDER:
        p50 = [win_data[sk][p]["itl_ms"]["p50"] for p in PS]
        p90 = [win_data[sk][p]["itl_ms"]["p90"] for p in PS]
        ax.plot(P_INT, p50, color=SYS_COLOR[sk], marker=SYS_MARKER[sk], lw=2.2, ms=6.5, label=f"{SYS_LABEL[sk].split('(')[0].strip()} P50")
        ax.plot(P_INT, p90, color=SYS_COLOR[sk], marker=SYS_MARKER[sk], lw=1.4, ls="--", ms=5.0, alpha=0.75, label=f"{SYS_LABEL[sk].split('(')[0].strip()} P90")
        for px, v50 in zip(P_INT, p50):
            off = -1.6 if sk == "ukv_tp4" else (1.1 if sk == "hisparse_dp8" else 0.7)
            ax.text(px, v50 + off, f"{v50:.1f}", ha="center", fontsize=7.2, fontweight="bold", color=SYS_COLOR[sk])
    ax.axhline(20.0, color="#10b981", ls=":", lw=1.1, alpha=0.8)
    ax.text(16.2, 20.4, "20ms (50 t/s)", fontsize=7.3, color="#047857")
    ax.axhline(25.0, color="#d97706", ls=":", lw=1.1, alpha=0.8)
    ax.text(16.2, 25.4, "25ms (40 t/s)", fontsize=7.3, color="#b45309")
    ax.axhline(28.6, color="#dc2626", ls=":", lw=1.1, alpha=0.8)
    ax.text(16.2, 29.0, "28.6ms (35 t/s)", fontsize=7.3, color="#b91c1c")
    ax.set_xticks(P_INT)
    ax.set_xticklabels([f"P={p}" for p in PS], fontweight="bold")
    ax.set_ylabel("Per-Request ITL (ms)")
    ax.set_ylim(10, min(82, max(36, ax.get_ylim()[1] * 1.12)))
    ax.set_title("(e) Per-Request ITL P50 (solid) & P90 (dashed)")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.0, ncol=2, framealpha=0.92)

    # --- (f) Per-Request TTFT P50 & P90 (Log Scale) vs Concurrency ---
    ax = axes[1, 2]
    for sk in SYS_ORDER:
        p50 = [win_data[sk][p]["ttft_ms"]["p50"] / 1000.0 for p in PS]
        p90 = [win_data[sk][p]["ttft_ms"]["p90"] / 1000.0 for p in PS]
        ax.plot(P_INT, p50, color=SYS_COLOR[sk], marker=SYS_MARKER[sk], lw=2.2, ms=6.5, label=f"{SYS_LABEL[sk].split('(')[0].strip()} P50")
        ax.plot(P_INT, p90, color=SYS_COLOR[sk], marker=SYS_MARKER[sk], lw=1.5, ls="--", ms=5.0, alpha=0.8, label=f"{SYS_LABEL[sk].split('(')[0].strip()} P90")
        for px, v90 in zip(P_INT, p90):
            ax.text(px, v90 * 1.10, f"{v90:.0f}s", ha="center", fontsize=7.1, fontweight="bold", color=SYS_COLOR[sk])
    ax.axhline(15.0, color="#dc2626", ls=":", lw=1.1, alpha=0.8)
    ax.text(16.2, 15.8, "15s TTFT SLO", fontsize=7.3, color="#b91c1c")
    ax.axhline(30.0, color="#2563eb", ls=":", lw=1.1, alpha=0.8)
    ax.text(16.2, 31.5, "30s TTFT SLO", fontsize=7.3, color="#1d4ed8")
    ax.set_yscale("log")
    ax.set_xticks(P_INT)
    ax.set_xticklabels([f"P={p}" for p in PS], fontweight="bold")
    ax.set_ylabel("Per-Request TTFT (s, log scale)")
    ax.set_ylim(8, 2200)
    ax.set_title("(f) Per-Request TTFT P50 (solid) & P90 (dashed, Log Scale)")
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="lower right", fontsize=7.0, ncol=2, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.01, 1, 0.962])
    plt.savefig(out_png, dpi=220)
    plt.close(fig)
    print("Saved:", out_png)


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_sweep_html_and_md(data: dict, f_full: Path, f_steady: Path):
    def rows_for_window(win: str, html_mode: bool):
        lines = []
        for p in PS:
            for sk in SYS_ORDER:
                v = data[win][sk][p]
                sw = v["send_window"]
                js = v["joint_sla"]
                s20 = js["strict_20ms_10s"]
                s25 = js["standard_25ms_15s"]
                s28 = js["inferencex_28p6ms_15s"]
                srx = js["relaxed_28p6ms_30s"]
                slc = js["longctx_28p6ms_60s"]
                s50 = js["longctx_50ms_120s"]
                sd = sw.get("decode", {}).get("spec_decode", {}) or v.get("spec_decode", {})
                al = sd.get("accept_len", 0.0) or 0.0
                name = {"base_dp8": "V2 Base DP8", "hisparse_dp8": "V2 HiSparse DP8", "ukv_tp4": "V1-UKV TP4 (SJF-Fix)"}[sk]
                if html_mode:
                    cls = ' class="ukv-row"' if sk == "ukv_tp4" else ""
                    lines.append(
                        f"<tr{cls}><td><strong>P={p}</strong></td><td>{name}</td>"
                        f"<td>{v['profile_requests']} / {v['error_records']}</td>"
                        f"<td><strong>{sw['output_tok_s_est']:.1f}</strong></td>"
                        f"<td>{v['ttft_ms']['p50']/1000:.1f} / {v['ttft_ms']['p90']/1000:.1f}</td>"
                        f"<td>{v['itl_ms']['p50']:.1f} / {v['itl_ms']['p90']:.1f}</td>"
                        f"<td>{s25['joint_goodput_tok_s']:.1f} <span class='sub'>({s25['joint_attainment_pct']:.1f}%)</span></td>"
                        f"<td>{s28['joint_goodput_tok_s']:.1f} <span class='sub'>({s28['joint_attainment_pct']:.1f}%)</span></td>"
                        f"<td>{srx['joint_goodput_tok_s']:.1f} <span class='sub'>({srx['joint_attainment_pct']:.1f}%)</span></td>"
                        f"<td>{slc['joint_goodput_tok_s']:.1f} <span class='sub'>({slc['joint_attainment_pct']:.1f}%)</span></td>"
                        f"<td>{s50['joint_goodput_tok_s']:.1f} <span class='sub'>({s50['joint_attainment_pct']:.1f}%)</span></td>"
                        f"<td>{al:.2f}</td></tr>"
                    )
                else:
                    b = "**" if sk == "ukv_tp4" else ""
                    lines.append(
                        f"| `P={p}` | {b}{name}{b} | {v['profile_requests']} / {v['error_records']} "
                        f"| {b}{sw['output_tok_s_est']:.1f}{b} "
                        f"| {v['ttft_ms']['p50']/1000:.1f} / {b}{v['ttft_ms']['p90']/1000:.1f}{b} "
                        f"| {b}{v['itl_ms']['p50']:.1f} / {v['itl_ms']['p90']:.1f}{b} "
                        f"| {b}{s25['joint_goodput_tok_s']:.1f}{b} (`{s25['joint_attainment_pct']:.1f}%`) "
                        f"| {s28['joint_goodput_tok_s']:.1f} (`{s28['joint_attainment_pct']:.1f}%`) "
                        f"| {b}{srx['joint_goodput_tok_s']:.1f}{b} (`{srx['joint_attainment_pct']:.1f}%`) "
                        f"| {b}{slc['joint_goodput_tok_s']:.1f}{b} (`{slc['joint_attainment_pct']:.1f}%`) "
                        f"| {b}{s50['joint_goodput_tok_s']:.1f}{b} (`{s50['joint_attainment_pct']:.1f}%`) "
                        f"| {al:.2f} |"
                    )
        return "\n".join(lines)

    # Markdown report
    md = f"""# Mistral-Large-4-1T-A52B-NVFP4 + DSpark (k=3) · 三系统 32 卡 `2P2D` 并发扫描报告（`P = 16, 24, 28, 32`, AgentX `ISL~512K`）

- **日期**：2026-12-01
- **对比三系统（3 × 32 卡 H20-3e 并行实测）**：
  - **V1-UKV TP4 (SJF-Fix)**：Cluster 1（`28.12.24.7 / 27.109 / 131.138 / 129.234`），`CSA=16 + Safe NVLS + FSG next_n=4 + DSpark FULL CG + SJF 活锁修复`
  - **V2 HiSparse DP8**：Cluster 2（`28.12.130.156 / 26.167 / 25.181 / 129.138`），`HBM + 64 GiB/rank Host Pool`
  - **V2 Base DP8**：Cluster 3（`28.12.25.214 / 128.230 / 25.24 / 128.166`，`P=16` 洁净复测于 Cluster 2），纯 HBM
- **独立 HTML 报告**：`pd_dsv4_run/REPORT_mistral4_nvfp4_dspark3_3sys_p16_24_28_32_isl512k_20261201.html`
- **原始汇总 JSON**：`/dockerdata/ukv3m/agentx_repro/runs12n/agentx_2p2d_mistral4_nvfp4_dspark3_isl512k_20261130/mistral4/sweep_3sys_p16_24_28_32_dspark3_isl512k.json`

---

## 一、核心结论

1. **全窗口 `[0, 1800)s` 全并发段碾压领先（`P = 16, 24, 28, 32` 全胜）**：
   - **Raw Output Throughput**：`V1-UKV TP4` 在 `P=16/24/28/32` 分别达到 **`355.7 / 378.3 / 407.1 / 373.4 tok/s`**，较 `V2 HiSparse DP8` 分别高 **`+35.2% / +51.2% / +65.1% / +37.3%`**，较 `V2 Base DP8` 分别高 **`+40.6% / +61.0% / +149.9% / +121.3%`**。
   - **最佳 `Standard (ITL ≤ 25ms ∧ TTFT ≤ 15s)` 工作点在 `P=16`**：`V1-UKV TP4` 达成 **`186.6 tok/s (62.3% 达标)`**（较 `HiSparse 137.3 t/s` 高 **`+35.9%`**，较 `Base 126.1 t/s` 高 **`+48.0%`**）；在 `P=24` 达 **`116.0 tok/s (36.3%)`**（较 `HiSparse 71.7 t/s` 高 **`+61.8%`**）；在 `P=28` 仍领先（`48.6` vs `47.0` / `20.9 t/s`）。
   - **长上下文 SLA（`Relaxed 28.6ms∧30s` / `LongCtx 28.6ms∧60s` / `50ms∧120s`）全并发段 12/12 全胜**：峰值分别达 **`315.4 t/s (92.3%)`**（P16）、**`345.0 t/s (90.2%)`**（P24）、**`381.8 t/s (94.3%)`**（P28）。
   - **彻底消除尾延迟雪崩与错误**：`V1-UKV TP4` 全 4 档共完成 **`1,420` 条请求、`0` 错误、`0` 抢占**，全窗 `TTFT P90` 维持在 **`25.7s – 95.9s`**，较 `HiSparse DP8`（`297s – 766s`）低 **`7.0× – 13.3×`**，较 `Base DP8`（`356s – 1165s`）低 **`12.1× – 17.2×`**。
2. **稳态窗口 `[900, 1800)s` 剖析**：
   - `V1-UKV TP4` 在全部 4 档保持**全场最低解码延迟**（`ITL P50 = 14.3 / 15.8 / 17.1 / 16.6 ms`，较 `HiSparse` 快 `1.17× – 1.38×`）与**最高稳态完成请求数**（`144 / 169 / 185 / 203` vs `HiSparse 120 / 111 / 107 / 186`）。
   - 在 `P=28` 稳态窗口中，`V1-UKV TP4` 同时反超 Raw Gen（`376.8` vs `375.6 t/s`）、`Relaxed (285.7 vs 244.5)`、`LongCtx 28.6∧60 (346.4 vs 301.6)` 与 `50∧120 (371.4 vs 302.5)`；在 `P=24` 稳态窗口中，`Standard (25ms∧15s)` 达标率（`47.3%`）与 Goodput（`116.0` vs `114.9 t/s`）均高于 `HiSparse`。

---

## 二、全窗口 `[0, 1800)s` 并发扫描可视化与完整数据表

![Full Window 3-System Sweep P=16,24,28,32](figures_mistral4_ukv_dspark3_isl512k_20261130/fig5_3sys_sweep_p16_24_28_32_full1800.png)

| Concurrency | System | Reqs / Err | Raw Gen (`t/s`) | TTFT P50 / P90 (`s`) | ITL P50 / P90 (`ms`) | `25ms∧15s` (`t/s`, Att%) | `28.6ms∧15s` (`t/s`, Att%) | `28.6ms∧30s` (`t/s`, Att%) | `28.6ms∧60s` (`t/s`, Att%) | `50ms∧120s` (`t/s`, Att%) | `accept_len` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{rows_for_window("full_0_1800", False)}

---

## 三、稳态窗口 `[900, 1800)s` 并发扫描可视化与完整数据表

![Steady Window 3-System Sweep P=16,24,28,32](figures_mistral4_ukv_dspark3_isl512k_20261130/fig6_3sys_sweep_p16_24_28_32_steady900.png)

| Concurrency | System | Reqs / Err | Raw Gen (`t/s`) | TTFT P50 / P90 (`s`) | ITL P50 / P90 (`ms`) | `25ms∧15s` (`t/s`, Att%) | `28.6ms∧15s` (`t/s`, Att%) | `28.6ms∧30s` (`t/s`, Att%) | `28.6ms∧60s` (`t/s`, Att%) | `50ms∧120s` (`t/s`, Att%) | `accept_len` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{rows_for_window("steady_900_1800", False)}
"""
    out_md = REPO_DIR / "REPORT_mistral4_nvfp4_dspark3_3sys_p16_24_28_32_isl512k_20261201.md"
    out_md.write_text(md, encoding="utf-8")
    print("Saved:", out_md)

    # Standalone HTML report
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Mistral-Large-4 NVFP4 + DSpark (k=3) 三系统 P=16/24/28/32 并发扫描报告</title>
<style>
  :root {{ --bg:#f8fafc; --card:#fff; --ink:#0f172a; --muted:#475569; --border:#e2e8f0; --primary:#059669; --soft:#ecfdf5; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC",sans-serif; line-height:1.6; }}
  .wrap {{ max-width:1360px; margin:0 auto; padding:26px 22px 60px; }}
  header.hero {{ background:linear-gradient(135deg,#064e3b 0%,#0f172a 100%); color:#fff; border-radius:16px; padding:28px 34px; margin-bottom:22px; }}
  header.hero h1 {{ margin:0 0 8px; font-size:24px; }}
  header.hero .meta {{ color:#cbd5e1; font-size:13.5px; display:flex; flex-wrap:wrap; gap:16px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:14px; margin-bottom:22px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; }}
  .kpi .lbl {{ font-size:12px; color:var(--muted); font-weight:700; text-transform:uppercase; }}
  .kpi .val {{ font-size:26px; font-weight:800; color:var(--primary); margin:4px 0 2px; }}
  .kpi .desc {{ font-size:12.4px; color:var(--muted); }}
  section.card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:22px 26px; margin-bottom:20px; }}
  h2 {{ margin:0 0 12px; font-size:18.5px; padding-bottom:8px; border-bottom:2px solid var(--border); }}
  table {{ width:100%; border-collapse:collapse; font-size:12.4px; margin-top:12px; }}
  th,td {{ border:1px solid var(--border); padding:7px 8px; text-align:center; }}
  th {{ background:#f1f5f9; font-weight:700; }}
  td:nth-child(2), th:nth-child(2) {{ text-align:left; }}
  .ukv-row td {{ background:var(--soft) !important; color:#065f46; font-weight:600; }}
  .sub {{ color:var(--muted); font-size:11px; font-weight:400; }}
  .fig-box {{ margin:14px 0; text-align:center; }}
  .fig-box img {{ width:100%; max-width:1280px; border-radius:10px; border:1px solid var(--border); }}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <h1>Mistral-Large-4-1T-A52B-NVFP4 + DSpark (k=3) · 三系统 32 卡 2P2D 并发扫描报告（P=16, 24, 28, 32）</h1>
    <div class="meta">
      <span>日期：2026-12-01</span>
      <span>负载：AgentX ISL~512K (1800s + 600s)</span>
      <span>三集群 96×H20-3e 并行实测：V2 Base DP8 vs V2 HiSparse DP8 vs V1-UKV TP4 (SJF-Fix)</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">峰值全窗输出吞吐 (P=28)</div><div class="val">407.1 tok/s</div><div class="desc">V1-UKV TP4 较 HiSparse (246.5) <strong>+65.1%</strong> · 较 Base (162.9) <strong>+149.9%</strong></div></div>
    <div class="kpi"><div class="lbl">峰值 Standard 25ms∧15s (P=16)</div><div class="val">186.6 tok/s</div><div class="desc">达标率 <strong>62.3%</strong> · 较 HiSparse (137.3, 61.0%) <strong>+35.9%</strong> · 较 Base <strong>+48.0%</strong></div></div>
    <div class="kpi"><div class="lbl">峰值 LongCtx 28.6ms∧60s (P=24)</div><div class="val">345.0 tok/s</div><div class="desc">达标率 <strong>90.2%</strong> · 较 HiSparse (209.6, 84.6%) <strong>+64.6%</strong></div></div>
    <div class="kpi"><div class="lbl">全 4 档可靠性 &amp; 尾延迟</div><div class="val">1,420 / 0 err</div><div class="desc">UKV TTFT P90 仅 <strong>25.7–95.9s</strong>（较 HiSparse 297–766s 低 <strong>7–13×</strong>）</div></div>
  </div>

  <section class="card">
    <h2>1. 全窗口 [0, 1800)s 并发扫描对比（P = 16, 24, 28, 32）</h2>
    <div class="fig-box"><img src="data:image/png;base64,{b64(f_full)}" alt="Full Window 3-System Sweep" /></div>
    <table>
      <thead><tr>
        <th>P</th><th>System</th><th>Reqs/Err</th><th>Raw Gen (t/s)</th><th>TTFT P50/P90 (s)</th><th>ITL P50/P90 (ms)</th>
        <th>25ms∧15s</th><th>28.6ms∧15s</th><th>28.6ms∧30s</th><th>28.6ms∧60s</th><th>50ms∧120s</th><th>Accept</th>
      </tr></thead>
      <tbody>{rows_for_window("full_0_1800", True)}</tbody>
    </table>
  </section>

  <section class="card">
    <h2>2. 稳态窗口 [900, 1800)s 并发扫描对比（P = 16, 24, 28, 32）</h2>
    <div class="fig-box"><img src="data:image/png;base64,{b64(f_steady)}" alt="Steady Window 3-System Sweep" /></div>
    <table>
      <thead><tr>
        <th>P</th><th>System</th><th>Reqs/Err</th><th>Raw Gen (t/s)</th><th>TTFT P50/P90 (s)</th><th>ITL P50/P90 (ms)</th>
        <th>25ms∧15s</th><th>28.6ms∧15s</th><th>28.6ms∧30s</th><th>28.6ms∧60s</th><th>50ms∧120s</th><th>Accept</th>
      </tr></thead>
      <tbody>{rows_for_window("steady_900_1800", True)}</tbody>
    </table>
  </section>
</div>
</body>
</html>
"""
    out_html = REPO_DIR / "REPORT_mistral4_nvfp4_dspark3_3sys_p16_24_28_32_isl512k_20261201.html"
    out_html.write_text(html, encoding="utf-8")
    print("Saved:", out_html, f"({out_html.stat().st_size / 1024:.1f} KB)")


def main():
    data = json.loads(SWEEP_JSON.read_text())
    f_full = FIG_DIR / "fig5_3sys_sweep_p16_24_28_32_full1800.png"
    f_steady = FIG_DIR / "fig6_3sys_sweep_p16_24_28_32_steady900.png"
    plot_6panel_sweep(data["full_0_1800"], "Full Window [0, 1800)s", f_full)
    plot_6panel_sweep(data["steady_900_1800"], "Steady Window [900, 1800)s", f_steady)
    build_sweep_html_and_md(data, f_full, f_steady)


if __name__ == "__main__":
    main()
