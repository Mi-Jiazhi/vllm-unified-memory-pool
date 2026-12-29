#!/usr/bin/env python3
"""Quick unified KPI & WP-O1 diagnostic summary for UKV 1P1D / 2P2D runs."""
from __future__ import annotations

import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(len(s) * p))
    return s[idx]


def summarize(run_dir: Path, skip_s: float = 0.0) -> None:
    print(f"================ {run_dir.name} (skip_s={skip_s}) ================")
    # 1. AIPerf profile_export.jsonl
    prof_files = glob.glob(str(run_dir / "perf_out" / "**" / "profile_export.jsonl"), recursive=True)
    if prof_files:
        recs = [json.loads(l) for l in open(prof_files[0]) if l.strip()]
        prof = [r for r in recs if r.get("metadata", {}).get("benchmark_phase") == "profiling"]
        if prof:
            t0 = min(r["metadata"]["request_start_ns"] / 1e9 for r in prof if "request_start_ns" in r.get("metadata", {}))
            win = [r for r in prof if (r["metadata"].get("request_start_ns", 0) / 1e9 - t0) >= skip_s]
            ttfts = [r["metrics"]["time_to_first_token"]["value"] / 1000.0 for r in win if "time_to_first_token" in r.get("metrics", {})]
            itls = [r["metrics"]["inter_token_latency"]["value"] for r in win if "inter_token_latency" in r.get("metrics", {}) and r["metrics"]["inter_token_latency"]["value"] is not None]
            outs = [r["metrics"]["output_sequence_length"]["value"] for r in win if "output_sequence_length" in r.get("metrics", {})]
            errs = sum(1 for r in win if r.get("error"))
            print(f"Requests: {len(win)} (total prof={len(prof)}, errs={errs})")
            if ttfts:
                print(f"TTFT (s):  mean={sum(ttfts)/len(ttfts):.2f}  p50={pct(ttfts,0.5):.2f}  p90={pct(ttfts,0.9):.2f}  p95={pct(ttfts,0.95):.2f}")
            if itls:
                print(f"ITL (ms):  mean={sum(itls)/len(itls):.2f}  p50={pct(itls,0.5):.2f}  p90={pct(itls,0.9):.2f}  p95={pct(itls,0.95):.2f}")
            # Joint SLAs
            t_start = min(r["metadata"]["request_start_ns"] / 1e9 for r in win)
            t_end = max(r["metadata"]["request_start_ns"] / 1e9 for r in win)
            span_s = max(t_end - t_start, 1.0)
            for name, itl_lim, ttft_lim in (("20ms&10s", 20.0, 10.0), ("25ms&15s", 25.0, 15.0), ("28.6ms&15s", 28.6, 15.0)):
                pass_n = 0
                pass_tok = 0
                for r in win:
                    m = r.get("metrics", {})
                    tv = m.get("time_to_first_token", {}).get("value")
                    iv = m.get("inter_token_latency", {}).get("value")
                    ov = m.get("output_sequence_length", {}).get("value", 0) or 0
                    if tv is not None and (tv / 1000.0) <= ttft_lim and (iv is None or iv <= itl_lim):
                        pass_n += 1
                        pass_tok += ov
                print(f"  SLA {name:10s}: {pass_n:4d}/{len(win)} ({100.0*pass_n/max(1,len(win)):5.1f}%)  goodput~={pass_tok/span_s:6.1f} tok/s")

    # 2. Handoff breakdown
    hf = run_dir / "handoff.jsonl"
    if hf.exists():
        hrows = [json.loads(l) for l in open(hf) if l.strip()]
        if hrows:
            t0 = hrows[0]["t_recv"]
            hw = [r for r in hrows if (r["t_recv"] - t0) >= skip_s]
            pl = [r["p_leg_s"] for r in hw]
            dg = [r["d_handoff_gap_s"] for r in hw]
            print(f"Handoff ({len(hw)} reqs): P_leg(mean/p50/p90)={sum(pl)/len(pl):.2f}/{pct(pl,0.5):.2f}/{pct(pl,0.9):.2f}s  D_gap(mean/p50/p90)={sum(dg)/len(dg):.2f}/{pct(dg,0.5):.2f}/{pct(dg,0.9):.2f}s")

    # 3. Routing
    rf = run_dir / "requests.jsonl"
    if rf.exists():
        rrows = [json.loads(l) for l in open(rf) if l.strip()]
        rc = Counter(r.get("route") for r in rrows)
        bp = Counter(r.get("prefill_index") for r in rrows)
        print(f"Routing ({len(rrows)}): {dict(rc)}  by_p={dict(sorted(bp.items()))}")

    # 4. Metrics timeline (D_run, D_wait, L1 hit, gen_tok_s)
    mf = run_dir / "metrics_timeline.jsonl"
    if mf.exists():
        mrows = [json.loads(l) for l in open(mf) if l.strip()]
        mw = [r for r in mrows if r.get("t", 0) >= skip_s]
        if mw:
            d_runs = [r["agg_d_running"] for r in mw]
            d_waits = [r["agg_d_waiting"] for r in mw]
            gens = [r["agg_gen_tok_s"] for r in mw if r.get("agg_gen_tok_s", 0) > 0]
            preempts = mw[-1]["agg_preemptions"] - mw[0]["agg_preemptions"]
            # L1 / L3 hits delta across window
            def _sum_p(snap, k):
                return sum(pm.get(k, 0.0) for pms in snap.get("p_metrics", {}).values() for pm in pms)
            pq = _sum_p(mw[-1], "vllm:prefix_cache_queries_total") - _sum_p(mw[0], "vllm:prefix_cache_queries_total")
            ph = _sum_p(mw[-1], "vllm:prefix_cache_hits_total") - _sum_p(mw[0], "vllm:prefix_cache_hits_total")
            eh = _sum_p(mw[-1], "vllm:external_prefix_cache_hits_total") - _sum_p(mw[0], "vllm:external_prefix_cache_hits_total")
            l1_pct = 100.0 * ph / pq if pq > 0 else 0.0
            l3_pct = 100.0 * eh / pq if pq > 0 else 0.0
            print(f"Timeline ({len(mw)} pts): gen={sum(gens)/max(1,len(gens)):.1f} tok/s  D_run(mean/max)={sum(d_runs)/len(d_runs):.1f}/{max(d_runs):.0f}  D_wait(mean/max)={sum(d_waits)/len(d_waits):.2f}/{max(d_waits):.0f}  preempt={preempts}  L1={l1_pct:.1f}%  L3={l3_pct:.1f}%")

    # 5. Server WP-O1 logs
    for dlog in sorted(run_dir.glob("pair_*/decode_pp0.log")):
        txt = dlog.read_text(errors="ignore")
        fsg = re.findall(r"ukv-fsg-stats:.*", txt)
        wp = re.findall(r"ukv-warm-pull-stats:.*", txt)
        ipc = re.findall(r"ukv-ipc-warm-stats:.*", txt)
        mn = re.findall(r"ukv-nixl-main-stats:.*", txt)
        nixl = re.findall(r"KV Transfer metrics: Num successful transfers=.*", txt)
        print(f"--- {dlog.parent.name}/decode_pp0.log ---")
        if fsg:
            print("  FSG (last 3):")
            for l in fsg[-3:]:
                print("   ", l[:180])
        if wp:
            print("  WarmPull (last 3):")
            for l in wp[-3:]:
                print("   ", l[:180])
        if ipc:
            print("  IPCWarm (last 3):")
            for l in ipc[-3:]:
                print("   ", l[:180])
        if mn:
            print("  NixlMain (last 2):")
            for l in mn[-2:]:
                print("   ", l[:180])
        if nixl:
            print("  NIXL metrics (last 2):")
            for l in nixl[-2:]:
                print("   ", l[:180])

    for plog in sorted(run_dir.glob("pair_*/prefill_dp0_pp0.log")):
        txt = plog.read_text(errors="ignore")
        q = re.findall(r"tokens=(\d+) skip_below=(\d+) pinned_blocks=(\d+)", txt)
        d = re.findall(r"Mooncake export done:.*seconds=([\d.]+)", txt)
        if q or d:
            secs = [float(x) for x in d]
            print(f"--- {plog.parent.name}/prefill_dp0_pp0.log ---")
            print(f"  Exports: queued={len(q)} done={len(secs)} mean={sum(secs)/max(1,len(secs)):.3f}s p90={pct(secs,0.9):.3f}s max={max(secs) if secs else 0:.3f}s  avg_pinned={sum(int(p) for _,_,p in q)/max(1,len(q)):.0f}")


if __name__ == "__main__":
    skip = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    summarize(Path(sys.argv[1]), skip_s=skip)
