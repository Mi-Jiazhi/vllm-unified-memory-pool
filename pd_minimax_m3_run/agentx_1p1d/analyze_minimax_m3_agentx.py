#!/usr/bin/env python3
"""Unified analyzer for MiniMax-M3 1P1D AgentX runs (vLLM & SGLang).

Matches the exact steady-state window methodology of
REPORT_glm51_ukv_nvls_v3_cta4_128card_agentx_20261124.md:
  - prof-rel [0.5*D, D)  (for D=1800s -> [900, 1800)s)
  - ready-rel [0.5*D, D)
  - AIPerf full-run summary
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[idx]


def mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else float("nan")


def metric_val(rec: dict, key: str) -> float | None:
    m = (rec.get("metrics") or {}).get(key)
    if isinstance(m, dict):
        v = m.get("value")
        return float(v) if v is not None else None
    if isinstance(m, (int, float)):
        return float(m)
    return None


def analyze_run(run_dir: Path) -> dict:
    status = json.loads((run_dir / "status.json").read_text())
    dur = float(status.get("duration", 1800))
    win_lo, win_hi = 0.5 * dur, dur

    aiperf_dir = run_dir / "perf_out" / "aiperf"
    summary_path = aiperf_dir / "profile_export_aiperf.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    records = []
    jsonl_path = aiperf_dir / "profile_export.jsonl"
    if jsonl_path.exists():
        with jsonl_path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    prof_recs = [r for r in records if (r.get("metadata") or {}).get("benchmark_phase") == "profiling"]
    warm_recs = [r for r in records if (r.get("metadata") or {}).get("benchmark_phase") == "warmup"]

    all_starts = [
        (r["metadata"]["request_start_ns"])
        for r in records
        if (r.get("metadata") or {}).get("request_start_ns")
    ]
    prof_starts = [
        (r["metadata"]["request_start_ns"])
        for r in prof_recs
        if (r.get("metadata") or {}).get("request_start_ns")
    ]
    t0_all_ns = min(all_starts) if all_starts else 0
    t0_prof_ns = min(prof_starts) if prof_starts else t0_all_ns
    warmup_s = (t0_prof_ns - t0_all_ns) / 1e9 if (prof_starts and all_starts) else 0.0

    # prof-rel [win_lo, win_hi)
    win_start_ns = t0_prof_ns + int(win_lo * 1e9)
    win_end_ns = t0_prof_ns + int(win_hi * 1e9)

    comp_toks = 0.0
    comp_reqs = 0
    overlap_toks = 0.0
    ttfts_s: list[float] = []
    itls_ms: list[float] = []
    isls: list[float] = []

    for r in records:
        md = r.get("metadata") or {}
        if md.get("was_cancelled") or md.get("context_overflow_skip"):
            continue
        s_ns = md.get("request_start_ns")
        e_ns = md.get("request_end_ns")
        if not s_ns or not e_ns:
            continue
        osl = metric_val(r, "usage_completion_tokens") or metric_val(r, "output_sequence_length") or 0.0
        isl = metric_val(r, "usage_prompt_tokens") or metric_val(r, "input_sequence_length") or 0.0
        ttft_ms = metric_val(r, "time_to_first_token")
        # AIPerf stores time_to_first_token in ms (or ns? check unit!)
        ttft_obj = (r.get("metrics") or {}).get("time_to_first_token")
        ttft_unit = ttft_obj.get("unit", "ms") if isinstance(ttft_obj, dict) else "ms"
        if ttft_ms is not None:
            if ttft_unit == "ns":
                ttft_s = ttft_ms / 1e9
            elif ttft_unit == "s":
                ttft_s = ttft_ms
            else:
                ttft_s = ttft_ms / 1e3
        else:
            ttft_s = None

        decode_start_ns = s_ns + int((ttft_s or 0.0) * 1e9)
        if win_start_ns <= e_ns < win_end_ns:
            comp_toks += osl
            comp_reqs += 1
            if ttft_s is not None:
                ttfts_s.append(ttft_s)
            if isl > 0:
                isls.append(isl)
            if osl > 1 and e_ns > decode_start_ns:
                itls_ms.append(((e_ns - decode_start_ns) / 1e6) / (osl - 1))

        # Overlap token attribution during decode span [decode_start_ns, e_ns]
        ov_lo = max(decode_start_ns, win_start_ns)
        ov_hi = min(e_ns, win_end_ns)
        if ov_hi > ov_lo and e_ns > decode_start_ns and osl > 0:
            overlap_toks += osl * ((ov_hi - ov_lo) / (e_ns - decode_start_ns))

    win_len = max(win_hi - win_lo, 1.0)

    # Server metrics timeline in prof-rel [win_lo, win_hi)
    timeline = []
    tl_path = run_dir / "metrics_timeline.jsonl"
    if tl_path.exists():
        with tl_path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    timeline.append(json.loads(line))

    client_start = float(status.get("client_start_wall", 0.0))
    prof_t0_wall = (
        t0_prof_ns / 1e9
        if t0_prof_ns > 1_500_000_000_000_000_000
        else (client_start + warmup_s)
    )
    srv_tps, srv_drun, srv_dwait, srv_dkv, srv_pkv, srv_preempt = [], [], [], [], [], []
    for snap in timeline:
        rel_prof = snap.get("wall", 0.0) - prof_t0_wall
        if win_lo <= rel_prof < win_hi:
            srv_tps.append(float(snap.get("agg_gen_tok_s", 0.0)))
            srv_drun.append(float(snap.get("agg_d_running", 0.0)))
            srv_dwait.append(float(snap.get("agg_d_waiting", 0.0)))
            srv_dkv.append(float(snap.get("d_kv", 0.0)) * 100.0)
            srv_pkv.append(float(snap.get("p_kv", 0.0)) * 100.0)
            srv_preempt.append(int(snap.get("agg_preemptions", 0)))

    aiperf_tps = (summary.get("output_token_throughput") or {}).get("avg", float("nan"))
    aiperf_reqs = (summary.get("request_count") or {}).get("avg", len(records))
    aiperf_errs = (summary.get("error_request_count") or {}).get("avg", 0)

    return {
        "tag": status.get("tag", run_dir.name),
        "engine": status.get("engine"),
        "mode": status.get("mode"),
        "topo": status.get("topo"),
        "parallel": status.get("parallel"),
        "p_kv_tokens": (status.get("p_kv_cap") or {}).get("kv_tokens"),
        "d_kv_tokens": (status.get("d_kv_cap") or {}).get("kv_tokens"),
        "warmup_s": warmup_s,
        "srv_tps_mean": mean(srv_tps),
        "srv_tps_peak": max(srv_tps) if srv_tps else float("nan"),
        "cli_comp_tps": comp_toks / win_len,
        "cli_comp_reqs": comp_reqs,
        "cli_overlap_tps": overlap_toks / win_len,
        "aiperf_tps": aiperf_tps,
        "aiperf_reqs": int(aiperf_reqs) if aiperf_reqs == aiperf_reqs else 0,
        "aiperf_errs": int(aiperf_errs) if aiperf_errs == aiperf_errs else 0,
        "d_run_mean": mean(srv_drun),
        "d_wait_mean": mean(srv_dwait),
        "itl_mean": mean(itls_ms),
        "itl_p50": pct(itls_ms, 50),
        "itl_p90": pct(itls_ms, 90),
        "ttft_mean": mean(ttfts_s),
        "ttft_p50": pct(ttfts_s, 50),
        "ttft_p90": pct(ttfts_s, 90),
        "d_kv_mean": mean(srv_dkv),
        "p_kv_mean": mean(srv_pkv),
        "preempt_delta": (max(srv_preempt) - min(srv_preempt)) if srv_preempt else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", type=Path)
    args = ap.parse_args()

    rows = [analyze_run(d) for d in args.run_dirs]
    print(
        "| Tag (Engine/Mode/Topo/P) | P/D KV Cap (tok) | Warmup (s) | "
        "Server D Steady (peak) tok/s | Client Comp (reqs) | Client Overlap | "
        "AIPerf Overall (reqs/err) | D_run (D_wait) | ITL mean/p50/p90 (ms) | "
        "TTFT mean/p50/p90 (s) | D_kv / P_kv (%) | Preempt |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| `{r['tag']}` ({r['engine']}/{r['mode']}/{r['topo']}/P{r['parallel']}) "
            f"| {r['p_kv_tokens'] or '-'} / {r['d_kv_tokens'] or '-'} "
            f"| {r['warmup_s']:.1f} "
            f"| {r['srv_tps_mean']:.1f} ({r['srv_tps_peak']:.1f}) "
            f"| {r['cli_comp_tps']:.1f} ({r['cli_comp_reqs']}) "
            f"| {r['cli_overlap_tps']:.1f} "
            f"| {r['aiperf_tps']:.1f} ({r['aiperf_reqs']}/{r['aiperf_errs']}) "
            f"| {r['d_run_mean']:.1f} ({r['d_wait_mean']:.1f}) "
            f"| {r['itl_mean']:.2f} / {r['itl_p50']:.2f} / {r['itl_p90']:.2f} "
            f"| {r['ttft_mean']:.2f} / {r['ttft_p50']:.2f} / {r['ttft_p90']:.2f} "
            f"| {r['d_kv_mean']:.1f}% / {r['p_kv_mean']:.1f}% "
            f"| {r['preempt_delta']} |"
        )


if __name__ == "__main__":
    main()
