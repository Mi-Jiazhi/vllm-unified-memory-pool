# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Derived numbers for the sweep report (capacity, kernel totals, ratios).

usage: report_data.py   (prints the derived tables as JSON)
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

RUNS = Path("/dockerdata/perf_sweep/runs")
MICRO = Path("/dockerdata/perf_sweep/micro")
BATCHES = ["4", "8", "16", "24", "32", "48", "64"]


def result(run: str, bs: str) -> dict | None:
    p = RUNS / run / f"bs{bs}" / "result.json"
    return json.loads(p.read_text()) if p.exists() else None


def breakdown(run: str, bs: str) -> dict | None:
    from build_html import breakdown as cached_breakdown

    d = RUNS / run / f"bs{bs}"
    traces = sorted(d.glob("*tp0*.pt.trace.json.gz"))
    if not traces or not (d / "result.json").exists():
        return None
    return cached_breakdown(
        traces[0], "m3" if run.lstrip("_").startswith("m3") else "dsv32"
    )


def fits(r: dict | None) -> bool:
    return (
        bool(r)
        and r["running_at_profile"] >= r["submitted"]
        and not r["waiting_at_profile"]
    )


def pool_tokens(run: str) -> int | None:
    log = RUNS / run / "decode.log"
    if not log.exists():
        return None
    m = re.search(r"GPU KV cache size: ([\d,]+) tokens", log.read_text(errors="ignore"))
    return int(m.group(1).replace(",", "")) if m else None


def capacity(run: str) -> dict:
    pool = pool_tokens(run)
    full = []
    for bs in ("4", "8", "16"):
        r = result(run, bs)
        if fits(r) and r.get("ctx_at_profile") and r["kv_usage_at_profile"] > 0:
            tokens = r["submitted"] * r["ctx_at_profile"][1]
            full.append(tokens / r["kv_usage_at_profile"])
    eff = statistics.mean(full) if full else None
    slots = pool / eff if pool and eff else None
    max_fit = max(
        (int(r["submitted"]) for bs in BATCHES if fits(r := result(run, bs))),
        default=None,
    )
    return {
        "pool_tokens": pool,
        "slots_per_token": slots,
        "effective_tokens": eff,
        "requests_at_14k": eff / 14000 if eff else None,
        "largest_batch_fit": max_fit,
    }


def kernel_total(bd: dict, pattern: str) -> float:
    """Raw per-step kernel time (ms) of kernels matching ``pattern``."""
    rx = re.compile(pattern)
    return (
        sum(d for ks in bd["top_kernels"].values() for n, d, _ in ks if rx.search(n))
        / 1000
    )


def rep_step(bd: dict) -> dict:
    return bd["steps"][bd["timeline_step"]]


def e2e_table(runs: list[str]) -> dict:
    out = {}
    for bs in BATCHES:
        row = {}
        for run in runs:
            r = result(run, bs)
            if r:
                row[run] = {
                    "itl": r["itl_ms"],
                    "tput": r["gen_tok_per_s"],
                    "running": r["running_at_profile"],
                    "waiting": r["waiting_at_profile"],
                    "fits": fits(r),
                    "kv": r["kv_usage_at_profile"],
                }
        out[bs] = row
    return out


def ukv_overheads(run: str) -> dict:
    out = {}
    for bs in BATCHES:
        bd, r = breakdown(run, bs), result(run, bs)
        if not bd or not fits(r):
            continue
        s = rep_step(bd)
        out[bs] = {
            "itl": r["itl_ms"],
            "trace_step": s["span"] / 1000,
            "host_wait": s["idle_host"] / 1000,
            "busy_frac": s["busy"] / s["span"],
            "side_busy": s["side_busy"] / 1000,
            "ukv_cat": s["cats"].get("Unified-KV 内核", 0) / 1000,
            "wait_completion": kernel_total(bd, r"ukv_wait_completion"),
            "map_staging": kernel_total(bd, r"ukv_map_staging"),
            "mla_metadata": kernel_total(bd, r"get_mla_metadata"),
            "attn": kernel_total(bd, r"flash_fwd_splitkv_mla|mla_combine|gqa_sparse"),
            "lead_min": s["lead_ms"]["min"],
        }
    return out


def micro() -> dict:
    out = {}
    rows = json.loads((MICRO / "dense_dsv32.json").read_text())
    dense = {}
    for m in sorted({r["m"] for r in rows}):
        rs = [r for r in rows if r["m"] == m]
        dense[m] = {
            k: sum(r[k] * r["calls"] for r in rs) / 1000
            for k in ("DeepGEMM", "vLLM Triton", "vLLM CUTLASS")
        }
    out["dense_dsv32"] = dense
    ms = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128]
    for name in (
        "moe_dsv32_default",
        "moe_dsv32_tuned",
        "moe_m3_default",
        "moe_m3_tuned",
    ):
        txt = (MICRO / f"{name}.log").read_text()
        vals = [float(x) for x in re.findall(r"Kernel time: ([\d.]+) us", txt)]
        out[name] = dict(zip(ms, vals))
    return out


def collect() -> dict:
    data = {"micro": micro(), "models": {}}
    for model, runs in (
        ("dsv32", ["dsv32_base0", "dsv32_ukv0", "dsv32_base2", "dsv32_ukv2"]),
        ("m3", ["m3_base0", "m3_ukv0", "m3_base1", "m3_ukv1"]),
    ):
        d = {"e2e": e2e_table(runs), "capacity": {r: capacity(r) for r in runs}}
        d["ukv"] = {r: ukv_overheads(r) for r in runs if "ukv" in r}
        d["kernels"] = {}
        for run in runs:
            for bs in BATCHES:
                bd = breakdown(run, bs)
                if bd and fits(result(run, bs)):
                    d["kernels"].setdefault(run, {})[bs] = {
                        "moe_raw": kernel_total(bd, r"fused_moe_kernel"),
                        "dense_raw": kernel_total(
                            bd, r"cutlass::device_kernel|deep_gemm::fp8_gemm"
                        ),
                        "cats": {c: v / 1000 for c, v in rep_step(bd)["cats"].items()},
                    }
        data["models"][model] = d
    return data


if __name__ == "__main__":
    print(json.dumps(collect(), indent=1, ensure_ascii=False, default=str))
