#!/usr/bin/env python3
"""Fast audit & summary inspector for Mistral-4 3P2D LEASH runs."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def inspect_run(run_dir: Path, steady_skip_s: float = 180.0) -> dict:
    out: dict = {'run': run_dir.name}
    st_p = run_dir / 'status.json'
    if st_p.exists():
        st = json.loads(st_p.read_text())
        out['status'] = st.get('status')
        out['lend_frac'] = st.get('lend_frac')
        out['policy'] = st.get('leash_policy')
        out['theta'] = st.get('leash_theta')
        out['parallel'] = st.get('parallel')
        out['client_rc'] = st.get('client_rc')

    # Parse AIPerf export json if present
    aiperf_dir = run_dir / 'perf_out' / 'aiperf'
    exp = aiperf_dir / 'profile_export_aiperf.json'
    if exp.exists():
        d = json.loads(exp.read_text())
        out['reqs'] = d.get('request_count', {}).get('avg') or d.get('request_count')
        out['errs'] = d.get('error_request_count', {}).get('avg', 0) if isinstance(d.get('error_request_count'), dict) else d.get('error_request_count', 0)
        ttft = d.get('time_to_first_token') or {}
        itl = d.get('inter_token_latency') or {}
        tps = d.get('output_token_throughput') or {}
        out['aiperf_tps'] = round(float(tps.get('avg', 0.0)), 1) if isinstance(tps, dict) else tps
        out['ttft_p50_s'] = round(float(ttft.get('p50', 0.0)) / 1000.0, 2) if isinstance(ttft, dict) else 0.0
        out['ttft_p90_s'] = round(float(ttft.get('p90', 0.0)) / 1000.0, 2) if isinstance(ttft, dict) else 0.0
        out['itl_p50_ms'] = round(float(itl.get('p50', 0.0)), 2) if isinstance(itl, dict) else 0.0
        out['itl_p90_ms'] = round(float(itl.get('p90', 0.0)), 2) if isinstance(itl, dict) else 0.0

    # Parse profile_export.jsonl for exact completed/error counts & steady-state metrics
    pjsonl = aiperf_dir / 'profile_export.jsonl'
    if pjsonl.exists():
        ok_recs, err_recs = 0, 0
        ttfts, itls, out_toks = [], [], []
        for line in pjsonl.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('error') is not None:
                err_recs += 1
                continue
            ok_recs += 1
            m = r.get('metrics') or {}
            tv = m.get('time_to_first_token')
            if isinstance(tv, dict):
                tv = tv.get('value')
            if tv is not None:
                ttfts.append(float(tv) / 1000.0)
            iv = m.get('inter_token_latency')
            if isinstance(iv, dict):
                iv = iv.get('value')
            if iv is not None:
                itls.append(float(iv))
            ov = m.get('output_sequence_length')
            if isinstance(ov, dict):
                ov = ov.get('value')
            if ov is not None:
                out_toks.append(float(ov))
        out['ok_recs'] = ok_recs
        out['err_recs'] = err_recs
        if ttfts and 'ttft_p90_s' not in out:
            ttfts.sort()
            out['ttft_p50_s'] = round(ttfts[len(ttfts) // 2], 2)
            out['ttft_p90_s'] = round(ttfts[int(0.9 * (len(ttfts) - 1))], 2)

    # Detect AIPerf Warmup -> Profiling boundary from client.log
    prof_start_t: float | None = None
    clog = run_dir / 'client.log'
    if clog.exists() and st_p.exists():
        import re as _re
        cstart = float(st.get('client_start_wall') or 0.0)
        lines = clog.read_text(errors='ignore').splitlines()
        w_ts = p_ts = None
        for ln in lines:
            m = _re.match(r'^(\d\d):(\d\d):(\d\d)\.(\d+)', ln)
            if not m:
                continue
            sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
            if w_ts is None and 'Phase warmup (warmup) started' in ln:
                w_ts = sec
            if p_ts is None and 'Phase profiling (profiling) started' in ln:
                p_ts = sec
        if w_ts is not None and p_ts is not None:
            dt = p_ts - w_ts
            if dt < 0:
                dt += 86400.0
            prof_start_t = round(dt, 1)
            out['phase'] = 'profiling'
            out['warmup_s'] = prof_start_t
        elif w_ts is not None:
            out['phase'] = 'warmup'

    # Parse metrics_timeline.jsonl
    tl = run_dir / 'metrics_timeline.jsonl'
    if tl.exists():
        snaps = [json.loads(l) for l in tl.read_text().splitlines() if l.strip()]
        if snaps:
            t_max = snaps[-1].get('t', 0.0)
            out['elapsed_s'] = round(t_max, 1)
            # Steady window: strictly inside Profiling phase once Profiling has started
            win_start = (prof_start_t + steady_skip_s) if prof_start_t is not None else steady_skip_s
            end_cut = t_max - 60.0 if t_max > win_start + 180.0 else t_max
            ss = [s for s in snaps if win_start <= s.get('t', 0.0) <= end_cut]
            if not ss and prof_start_t is not None:
                ss = [s for s in snaps if s.get('t', 0.0) >= prof_start_t]
            if not ss:
                ss = snaps[len(snaps) // 3 :]
            # Compute exact steady-state gen_tok/s from cumulative generation_tokens_total
            def _cum_gen(s: dict) -> float:
                return sum(dm.get('vllm:generation_tokens_total', 0.0) for dm in (s.get('d') or {}).values())
            def _cum_acc(s: dict) -> tuple[float, float]:
                acc = sum(dm.get('vllm:spec_decode_num_accepted_tokens_total', 0.0) for dm in (s.get('d') or {}).values())
                drf = sum(dm.get('vllm:spec_decode_num_drafts_total', 0.0) for dm in (s.get('d') or {}).values())
                return acc, drf

            if len(ss) >= 2 and ss[-1]['wall'] > ss[0]['wall']:
                out['steady_gen_tps'] = round((_cum_gen(ss[-1]) - _cum_gen(ss[0])) / (ss[-1]['wall'] - ss[0]['wall']), 1)
                a0, d0 = _cum_acc(ss[0])
                a1, d1 = _cum_acc(ss[-1])
                if d1 > d0:
                    out['dspark_accept_len'] = round(1.0 + (a1 - a0) / (d1 - d0), 2)
            out['d_run_mean'] = round(statistics.mean(s.get('agg_d_running', 0.0) for s in ss), 2)
            out['d_wait_mean'] = round(statistics.mean(s.get('agg_d_waiting', 0.0) for s in ss), 2)
            out['violations'] = snaps[-1].get('leash_violations', 0)
            out['redirects'] = snaps[-1].get('leash_redirects', 0)
            out['preemptions'] = snaps[-1].get('d_preemptions', 0)

            h_kvs = []
            h_stalls = 0
            for s in snaps:
                for hm in s.get('h_metrics') or []:
                    kv = hm.get('vllm:kv_cache_usage_perc', 0.0)
                    run_n = hm.get('vllm:num_requests_running', 0.0)
                    h_kvs.append(kv)
                    if run_n == 0 and kv > 0.85:
                        h_stalls += 1
            out['h1_kv_max_pct'] = round(100.0 * max(h_kvs), 1) if h_kvs else 0.0
            out['h1_kv_mean_pct'] = round(100.0 * statistics.mean(h_kvs), 1) if h_kvs else 0.0
            out['h1_stall_samples'] = h_stalls

            px = snaps[-1].get('proxy') or {}
            hr = int(px.get('helper_routed', 0))
            dr = int(px.get('direct_routed', 0))
            out['helper_routed'] = hr
            out['direct_routed'] = dr
            out['avg_h1_prefill_s'] = round(float(px.get('helper_prefill_s_sum', 0.0)) / hr, 2) if hr else 0.0
            out['avg_p_import_s'] = round(float(px.get('pair_after_helper_s_sum', 0.0)) / hr, 2) if hr else 0.0
            out['avg_direct_p_s'] = round(float(px.get('direct_prefill_s_sum', 0.0)) / dr, 2) if dr else 0.0
            out['gate_waits'] = int(px.get('helper_gate_waits', 0))
            out['gate_timeouts'] = int(px.get('helper_gate_timeouts', 0))
            out['proxy_redirects'] = int(px.get('leash_redirects', 0))
            out['rho_to_free'] = int(px.get('leash_rho_to_free', 0))
            out['ledger_to_free'] = int(px.get('leash_ledger_to_free', 0))
            out['to_lender'] = int(px.get('leash_to_lender', 0))
            out['prefill_failures'] = int(px.get('prefill_failures', 0))
            out['helper_failures'] = int(px.get('helper_failures', 0))

            # Ledger peak/mean L & R across steady state
            l_vals, r_vals = [], []
            for s in ss:
                for pair_l in (s.get('leash') or {}).values():
                    for lr in pair_l:
                        c = float(lr.get('C', 0))
                        if c > 0:
                            l_vals.append(float(lr.get('l_committed', 0)) / c)
                            r_vals.append(float(lr.get('r_local', 0)) / c)
            if l_vals:
                out['L_mean_pct'] = round(100.0 * statistics.mean(l_vals), 1)
                out['R_mean_pct'] = round(100.0 * statistics.mean(r_vals), 1)
    return out


if __name__ == '__main__':
    skip = 180.0
    paths = []
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == '--skip':
            skip = float(sys.argv[i + 1])
            i += 2
        else:
            paths.append(Path(sys.argv[i]))
            i += 1
    for p in paths:
        res = inspect_run(p, steady_skip_s=skip)
        print(json.dumps(res, indent=2))
