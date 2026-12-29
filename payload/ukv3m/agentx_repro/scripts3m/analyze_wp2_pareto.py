#!/usr/bin/env python3
"""Analyze WP2 fixed-BS Pareto curves against SemiAnalysis & MLPerf SLA frontiers."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load_curve(summary_path: Path) -> list[dict]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    pts = []
    for key, st in data.get("levels", {}).items():
        if not isinstance(st, dict):
            continue
        bs = int(st.get("target_bs", key.replace("bs", "")))
        itl = float(st.get("itl_mean_ms", 0.0))
        tps = float(st.get("server_gen_tok_s", 0.0))
        d_run = float(st.get("d_running", bs))
        d_kv = float(st.get("d_kv_usage", 0.0))
        cap = bool(st.get("capacity_capped", False))
        preempt = int(st.get("preemptions_in_win", 0))
        if itl > 0 and tps > 0:
            pts.append(
                {
                    "bs": bs,
                    "d_run": d_run,
                    "itl": itl,
                    "tps": tps,
                    "d_kv": d_kv,
                    "cap": cap,
                    "preempt": preempt,
                }
            )
    pts.sort(key=lambda x: (x["itl"], x["bs"]))
    return pts


def max_goodput_at_sla(pts: list[dict], sla_ms: float) -> tuple[float, int, float]:
    """Return (max_tok_s, bs, itl) among measured points with itl <= sla_ms (strict; 0 if none)."""
    valid = [p for p in pts if p["itl"] <= sla_ms and p["preempt"] == 0]
    if not valid:
        return 0.0, 0, 0.0
    best = max(valid, key=lambda p: p["tps"])
    return best["tps"], best["bs"], best["itl"]


def print_group(title: str, arms: dict[str, Path], slas: list[float]) -> None:
    print(f"\n================ {title} ================")
    curves = {}
    for name, path in arms.items():
        if path.exists():
            curves[name] = load_curve(path)
        else:
            print(f"  [missing] {name}: {path}")
    for name, pts in curves.items():
        s = ", ".join(
            f"bs={p['bs']}{'*' if p['cap'] else ''}:{p['itl']:.2f}ms/{p['tps']:.0f}t/s"
            for p in pts
        )
        print(f"  {name:22s}: {s}")

    hdr = f"  {'System':22s} | " + " | ".join(f"SLA<={s:4.1f}ms" for s in slas)
    print("\n" + hdr)
    print("  " + "-" * (len(hdr) - 2))
    for name, pts in curves.items():
        cells = []
        for s in slas:
            tps, bs, itl = max_goodput_at_sla(pts, s)
            if tps > 0:
                cells.append(f"{tps:6.0f} ({bs:2d})")
            else:
                cells.append(f"{'0 (N/A)':>11s}")
        print(f"  {name:22s} | " + " | ".join(cells))


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/dockerdata/ukv3m/agentx_repro/runs4p4d/bsi_wp2_20261127")
    groups = [
        (
            "Curve Group 1: DeepSeek-V3.2 128K MTP=1",
            {
                "UKV TP4 (+BSI)": root / "dsv32_128k_mtp1_ukv_tp4_bsi1" / "summary.json",
                "Base3 TP4 (+BSI)": root / "dsv32_128k_mtp1_base3_tp4_bsi1" / "summary.json",
                "HiSparse TP8": root / "dsv32_128k_mtp1_hisparse_tp8" / "summary.json",
                "HiSparse DP8": root / "dsv32_128k_mtp1_hisparse_dp8" / "summary.json",
            },
            [15.0, 20.0, 25.0, 28.6, 30.0],
        ),
        (
            "Curve Group 2a: GLM-5.1 128K No-MTP",
            {
                "UKV TP4 (+BSI)": root / "glm51_128k_nomtp_ukv_tp4_bsi1" / "summary.json",
                "Base3 TP4 (+BSI)": root / "glm51_128k_nomtp_base3_tp4_bsi1" / "summary.json",
                "HiSparse TP8": root / "glm51_128k_nomtp_hisparse_tp8" / "summary.json",
                "HiSparse DP8": root / "glm51_128k_nomtp_hisparse_dp8" / "summary.json",
            },
            [28.6, 30.0, 35.0, 40.0],
        ),
        (
            "Curve Group 2b: GLM-5.1 192K No-MTP",
            {
                "UKV TP4 (+BSI)": root / "glm51_192k_nomtp_ukv_tp4_bsi1" / "summary.json",
                "Base3 TP4 (+BSI)": root / "glm51_192k_nomtp_base3_tp4_bsi1" / "summary.json",
                "HiSparse TP8": root / "glm51_192k_nomtp_hisparse_tp8" / "summary.json",
                "HiSparse DP8": root / "glm51_192k_nomtp_hisparse_dp8" / "summary.json",
            },
            [28.6, 30.0, 35.0, 40.0],
        ),
        (
            "Curve Group 3: GLM-5.1 128K MTP=1",
            {
                "UKV TP4 (+BSI)": root / "glm51_128k_mtp1_ukv_tp4_bsi1" / "summary.json",
                "Base3 TP4 (+BSI)": root / "glm51_128k_mtp1_base3_tp4_bsi1" / "summary.json",
                "HiSparse TP8": root / "glm51_128k_mtp1_hisparse_tp8" / "summary.json",
                "HiSparse DP8": root / "glm51_128k_mtp1_hisparse_dp8" / "summary.json",
            },
            [15.0, 20.0, 25.0, 28.6, 30.0],
        ),
    ]
    for title, arms, slas in groups:
        print_group(title, arms, slas)
