#!/usr/bin/env python3
"""Paper validation figure for LEASH on 3P2D (Simulator + 40-card GLM-5.1 Real Hardware).

Reads:
  1. pd_dsv4_run/leash_sim/results/boot_3p2d_smcut_v2_dv2.json
     pd_dsv4_run/leash_sim/results/constraints_3p2d_smcut_v2_dv2.json
  2. Real hardware runs under /dockerdata/ukv3m/agentx_repro/runs12n/leash_3p2d_v4_20261205/

Outputs:
  - pd_dsv4_run/fig_paper_leash_3p2d_validation_20261205.png
  - pd_dsv4_run/fig_paper_leash_3p2d_validation_20261205.pdf
  - pd_dsv4_run/data_leash_3p2d_validation_20261205.json
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SIM_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/leash_sim/results")
HW_ROOT = Path("/dockerdata/ukv3m/agentx_repro/runs12n/leash_3p2d_v4_20261205")
OUT_DIR = Path("/dockerdata/vllm-unified-memory-pool/pd_dsv4_run")


def load_hw_run(run_dir: Path) -> dict | None:
    if not run_dir.exists():
        return None
    sf_path = run_dir / "summary_full.json"
    st_path = run_dir / "summary_steady300.json"
    if not sf_path.exists():
        return None
    sf = json.loads(sf_path.read_text())[0]
    st = json.loads(st_path.read_text())[0] if st_path.exists() else sf

    def _extract(s: dict) -> dict:
        sw = s.get("send_window") or {}
        ttft_ms = s.get("ttft_ms") or {}
        itl_ms = s.get("itl_ms") or {}
        sla = s.get("joint_sla") or {}
        dec = sw.get("decode") or {}
        return {
            "completed": s.get("profile_requests") or 0,
            "errors": s.get("error_records") or 0,
            "out_tok_s": sw.get("output_tok_s_est") or 0.0,
            "srv_gen_tok_s": (dec.get("gen_tok_s") or {}).get("mean")
            or sw.get("output_tok_s_est")
            or 0.0,
            "ttft_mean": (ttft_ms.get("mean") or 0.0) / 1000.0,
            "ttft_p50": (ttft_ms.get("p50") or 0.0) / 1000.0,
            "ttft_p90": (ttft_ms.get("p90") or 0.0) / 1000.0,
            "ttft_p95": (ttft_ms.get("p95") or 0.0) / 1000.0,
            "itl_mean": itl_ms.get("mean") or 0.0,
            "itl_p50": itl_ms.get("p50") or 0.0,
            "itl_p90": itl_ms.get("p90") or 0.0,
            "d_run": (dec.get("running_sum") or {}).get("mean") or 0.0,
            "d_kv_mean": (dec.get("kv_usage_mean") or {}).get("mean") or 0.0,
            "sla_20_10": (sla.get("strict_20ms_10s") or {}).get("joint_goodput_tok_s") or 0.0,
            "sla_25_15": (sla.get("standard_25ms_15s") or {}).get("joint_goodput_tok_s") or 0.0,
            "sla_28p6_15": (sla.get("inferencex_28p6ms_15s") or {}).get("joint_goodput_tok_s") or 0.0,
        }

    routes = collections.Counter()
    req_path = run_dir / "requests.jsonl"
    if req_path.exists():
        for line in req_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rt = r.get("route") or "unknown"
            if rt.startswith("pinned"):
                continue
            if rt.startswith("leash_rho_h"):
                routes["rho_to_free"] += 1
            elif rt.startswith("leash_cap_h") or rt.startswith("lwg_cap_h"):
                routes["cap_to_free"] += 1
            elif rt.startswith("lwg_h"):
                routes["wait_to_free"] += 1
            elif rt.startswith("leash_redir_h"):
                routes["redirect_to_free"] += 1
            elif rt in ("leash_lender", "lwg_lender"):
                routes["lender"] += 1
            else:
                routes[rt] += 1

    violations = 0
    redirects = 0
    l_peak_pct = 0.0
    r_peak_pct = 0.0
    tl_path = run_dir / "metrics_timeline.jsonl"
    if tl_path.exists():
        for line in tl_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            violations = max(violations, int(row.get("leash_violations", 0)))
            redirects = max(redirects, int(row.get("leash_redirects", 0)))
            for grp in (row.get("p_metrics") or {}).values():
                if not isinstance(grp, list):
                    continue
                for pm in grp:
                    c = float(pm.get("vllm:ukv_leash_total_blocks", 0))
                    if c > 0:
                        l_peak_pct = max(
                            l_peak_pct,
                            100.0 * float(pm.get("vllm:ukv_leash_l_committed_blocks", 0)) / c,
                        )
                        r_peak_pct = max(
                            r_peak_pct,
                            100.0 * float(pm.get("vllm:ukv_leash_r_local_blocks", 0)) / c,
                        )

    return {
        "full": _extract(sf),
        "steady": _extract(st),
        "routes": dict(routes),
        "violations": violations,
        "redirects": redirects,
        "l_peak_pct": round(l_peak_pct, 2),
        "r_peak_pct": round(r_peak_pct, 2),
    }


def main() -> None:
    boot = json.loads((SIM_DIR / "boot_3p2d_smcut_v2_dv2.json").read_text())
    sim_lends = [int(round(x * 100)) for x in boot["lends"]]
    lwg_pt = boot["point"]["lwg"]
    lwg_ci = boot["ci"]["lwg"]
    ftg_key = f"ftg(theta={boot['global_theta']:g})"
    ftg_pt = boot["point"][ftg_key]
    ftg_ci = boot["ci"][ftg_key]

    hw_lends = [60, 70, 75, 80]
    hw_data: dict[int, dict[str, dict]] = {}
    for x in hw_lends:
        d_lwg = load_hw_run(HW_ROOT / f"x{x}_p64_lwg")
        d_ftg = load_hw_run(HW_ROOT / f"x{x}_p64_leash_th75")
        if d_lwg and d_ftg:
            hw_data[x] = {"lwg": d_lwg, "leash": d_ftg}
    th20_x75 = load_hw_run(HW_ROOT / "x75_p64_leash_th20")

    summary_out = {"sim": boot, "hw": hw_data, "x75_th20_ablation": th20_x75}
    (OUT_DIR / "data_leash_3p2d_validation_20261205.json").write_text(
        json.dumps(summary_out, indent=2)
    )

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=220)
    c_lwg = "#1f77b4"
    c_leash = "#e8710a"
    c_lwg_dark = "#0b3c75"
    c_leash_dark = "#a63603"

    # ---- Panel (a): 3P2D Simulator Frontier ----
    ax = axes[0, 0]
    ax.axvspan(70, 91.5, color="#fff4e5", alpha=0.6, zorder=0)
    ax.axvline(70, color="#8c959f", linestyle="--", linewidth=1.0, zorder=1)
    ax.fill_between(sim_lends, [c[0] for c in lwg_ci], [c[1] for c in lwg_ci], color=c_lwg, alpha=0.16)
    ax.fill_between(sim_lends, [c[0] for c in ftg_ci], [c[1] for c in ftg_ci], color=c_leash, alpha=0.18)
    ax.plot(sim_lends, lwg_pt, "o-", color=c_lwg, lw=2.0, ms=4.8, label="Least-Wait + Ledger (lwg)")
    ax.plot(sim_lends, ftg_pt, "s-", color=c_leash, lw=2.2, ms=5.0, label="LEASH (ftg, θ=20)")
    for idx, x in enumerate(sim_lends):
        if x in (75, 80, 85):
            rel = (ftg_pt[idx] - lwg_pt[idx]) / lwg_pt[idx] * 100.0
            ax.annotate(
                f"+{rel:.1f}%",
                xy=(x, ftg_pt[idx]),
                xytext=(2, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8.2,
                fontweight="bold",
                color=c_leash_dark,
            )
    ax.text(59.5, 0.425, "Lend-budget\nbound", ha="center", fontsize=8.2, color="#57606a")
    ax.text(80.5, 0.425, "Local-budget bound\n(+4.3 pp lend @ 95% peak)", ha="center", fontsize=8.2, color=c_leash_dark)
    ax.set_xlabel("Guaranteed Lend Budget (% of Lender Pool)")
    ax.set_ylabel("Max Sustainable Rate (req/s)")
    ax.set_title("(a) 3P2D Simulator Frontier (16 Seeds, 95% CI)")
    ax.set_xlim(48, 92)
    ax.set_ylim(0.39, 0.76)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.85, edgecolor="none")

    # ---- Panel (b): 40-Card GLM-5.1 Hardware Throughput & TTFT p90 ----
    ax = axes[0, 1]
    xs_avail = sorted(hw_data.keys())
    pos = np.arange(len(xs_avail))
    w = 0.34
    lwg_gen = [hw_data[x]["lwg"]["steady"]["out_tok_s"] for x in xs_avail]
    leash_gen = [hw_data[x]["leash"]["steady"]["out_tok_s"] for x in xs_avail]
    lwg_p90 = [hw_data[x]["lwg"]["steady"]["ttft_p90"] for x in xs_avail]
    leash_p90 = [hw_data[x]["leash"]["steady"]["ttft_p90"] for x in xs_avail]

    b1 = ax.bar(pos - w / 2, lwg_gen, w, color=c_lwg, alpha=0.85, label="lwg Throughput (tok/s)")
    b2 = ax.bar(pos + w / 2, leash_gen, w, color=c_leash, alpha=0.88, label="LEASH (θ=75) Throughput")
    if th20_x75 and 75 in xs_avail:
        i75 = xs_avail.index(75)
        ax.scatter(
            [pos[i75] + w / 2],
            [th20_x75["steady"]["out_tok_s"]],
            marker="x",
            s=58,
            lw=2.0,
            color="#6e40c9",
            zorder=6,
            label="LEASH (θ=20, Free-P saturated)",
        )
    for r1, r2 in zip(b1, b2):
        v1, v2 = r1.get_height(), r2.get_height()
        diff = (v2 - v1) / max(v1, 1e-6) * 100.0
        ax.text(
            r2.get_x() + r2.get_width() / 2,
            v2 + 12,
            f"{diff:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=c_leash_dark if diff > 0 else "#57606a",
        )
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(pos, lwg_p90, "o--", color=c_lwg_dark, lw=1.8, ms=5.0, label="lwg TTFT p90 (s)")
    ax2.plot(pos, leash_p90, "s--", color=c_leash_dark, lw=1.9, ms=5.0, label="LEASH TTFT p90 (s)")
    for idx, x in enumerate(xs_avail):
        if x in (70, 80):
            d_p90 = (leash_p90[idx] - lwg_p90[idx]) / lwg_p90[idx] * 100.0
            ax2.annotate(
                f"{d_p90:.0f}% p90",
                xy=(pos[idx], leash_p90[idx]),
                xytext=(0, -14),
                textcoords="offset points",
                ha="center",
                fontsize=7.8,
                fontweight="bold",
                color=c_leash_dark,
            )
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{x}%" for x in xs_avail])
    ax.set_xlabel("Guaranteed Lend Budget x (GLM-5.1 3P2D P64)")
    ax.set_ylabel("Steady Output Throughput (tok/s)")
    ax2.set_ylabel("Steady TTFT p90 (s)")
    ax.set_ylim(0, 880)
    ax2.set_ylim(60, 245)
    ax.set_title("(b) 40-Card GLM-5.1 Hardware: Throughput & TTFT p90")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=7.4, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    # ---- Panel (c): 25ms^15s Interactive Goodput & Guard Redirects ----
    ax = axes[1, 0]
    lwg_sla = [hw_data[x]["lwg"]["steady"]["sla_25_15"] for x in xs_avail]
    leash_sla = [hw_data[x]["leash"]["steady"]["sla_25_15"] for x in xs_avail]
    lwg_red = [hw_data[x]["lwg"]["redirects"] for x in xs_avail]
    leash_red = [hw_data[x]["leash"]["redirects"] for x in xs_avail]

    b1 = ax.bar(pos - w / 2, lwg_sla, w, color=c_lwg, alpha=0.85, label="lwg 25ms∧15s Goodput")
    b2 = ax.bar(pos + w / 2, leash_sla, w, color=c_leash, alpha=0.88, label="LEASH (θ=75) 25ms∧15s Goodput")
    for r1, r2 in zip(b1, b2):
        v1, v2 = r1.get_height(), r2.get_height()
        if v1 > 0 and v2 > v1 * 1.1:
            ax.text(
                r2.get_x() + r2.get_width() / 2,
                v2 + 4,
                f"{v2 / v1:.2f}×",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=c_leash_dark,
            )
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(pos, lwg_red, "o:", color=c_lwg_dark, lw=1.7, ms=5.0, label="lwg Guard Redirects")
    ax2.plot(pos, leash_red, "s:", color=c_leash_dark, lw=1.8, ms=5.0, label="LEASH Guard Redirects")
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{x}%" for x in xs_avail])
    ax.set_xlabel("Guaranteed Lend Budget x (GLM-5.1 3P2D P64)")
    ax.set_ylabel("Steady 25ms∧15s Goodput (tok/s)")
    ax2.set_ylabel("Admission Guard Redirects")
    ax.set_ylim(0, 215)
    ax2.set_ylim(0, max(55, max(lwg_red + leash_red) * 1.25))
    ax.set_title("(c) Interactive SLA Goodput & Guard Redirects")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    # ---- Panel (d): Traffic Shaping Split & 0-Violation Contract ----
    ax = axes[1, 1]
    cats = []
    sh_lender, sh_rho, sh_cap = [], [], []
    total_viol = 0
    total_errs = 0
    for x in xs_avail:
        for pol_lbl, key in (("lwg", "lwg"), ("LEASH", "leash")):
            rt = hw_data[x][key]["routes"]
            tot = max(1, sum(rt.values()))
            cats.append(f"{x}%\n{pol_lbl}")
            sh_lender.append(100.0 * rt.get("lender", 0) / tot)
            sh_rho.append(100.0 * rt.get("rho_to_free", 0) / tot)
            sh_cap.append(
                100.0
                * (
                    rt.get("cap_to_free", 0)
                    + rt.get("wait_to_free", 0)
                    + rt.get("redirect_to_free", 0)
                )
                / tot
            )
            total_viol += hw_data[x][key]["violations"]
            total_errs += hw_data[x][key]["full"]["errors"]
    p = np.arange(len(cats))
    ax.bar(p, sh_lender, 0.58, color="#4e79a7", label="Direct Lender P (low-ρ)")
    ax.bar(p, sh_rho, 0.58, bottom=sh_lender, color="#e8710a", label="Intensity-Shaped Free P (ρ>θ)")
    ax.bar(
        p,
        sh_cap,
        0.58,
        bottom=np.array(sh_lender) + np.array(sh_rho),
        color="#a0a7b0",
        label="Ledger-Cap / Wait Spill to Free P",
    )
    ax.set_xticks(p)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Request Routing Share (%)")
    ax.set_title(f"(d) Traffic Shaping Split ({total_viol} Ledger Violations, {total_errs} Errors)")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

    plt.tight_layout(pad=1.3)
    png_path = OUT_DIR / "fig_paper_leash_3p2d_validation_20261205.png"
    pdf_path = OUT_DIR / "fig_paper_leash_3p2d_validation_20261205.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved {png_path} and {pdf_path} (hw points: {xs_avail}, viol={total_viol}, errs={total_errs})")


if __name__ == "__main__":
    main()
