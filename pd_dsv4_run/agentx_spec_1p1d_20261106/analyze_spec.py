#!/usr/bin/env python3
"""Summarize AgentX 1P1D speculative-decoding cases into summary.json and a
Markdown table.

Client side: AIPerf's profile_export_aiperf.json (window = AIPerf start_time to
end_time, i.e. the send window plus grace). Server side: deltas of the 1 Hz
sampler (metrics.jsonl) over the same window: D batch / KV / generation,
speculative acceptance (length, per position), server inter-token latency, and
P prompt throughput / prefix hits (GPU and MooncakeStore).

The profiling phase starts with every lane's first turn reaching P at once
(--burst-phase-starts), so P is the bottleneck until that queue drains.
"ss_*" fields repeat the D-side numbers over the steady window: from the
first sampler record with P waiting <= 1 after P's queue first exceeded 4, to
the end of the send window. Token-weighted ITL (sum of decode time / sum of
(output tokens - 1)) comes from AIPerf's per-request records.

Usage: analyze_spec.py DATA_DIR [CASE ...]   (default: every case under DATA_DIR)
"""

import json
import re
import sys
from datetime import datetime
from pathlib import Path

LABEL_RE = re.compile(r'^([^{]+)(?:\{(.*)\})?$')


def series(record: dict, inst: str) -> dict:
    """{(metric, frozenset(labels - engine/model_name)): value} of one instance."""
    out = {}
    for key, value in (record.get('inst', {}).get(inst) or {}).items():
        m = LABEL_RE.match(key)
        if not m:
            continue
        labels = {}
        for part in filter(None, (m.group(2) or '').split(',')):
            k, _, v = part.partition('=')
            if k not in ('engine', 'model_name'):
                labels[k] = v.strip('"')
        out[(m.group(1), frozenset(labels.items()))] = value
    return out


def total(s: dict, name: str, **labels) -> float:
    want = set(labels.items())
    return sum(v for (n, ls), v in s.items() if n == name and want <= set(ls))


def window(records, start, end):
    inside = [r for r in records if start <= r['wall'] <= end]
    return inside


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def d_side(records: list, k: int) -> dict:
    """D-side counter deltas and means over a run of sampler records."""
    first, last = records[0], records[-1]
    span = last['wall'] - first['wall']
    d0, d1 = series(first, 'd0'), series(last, 'd0')
    d_series = [series(r, 'd0') for r in records]

    def delta(name, **labels):
        return total(d1, name, **labels) - total(d0, name, **labels)

    out = {
        'span_s': span,
        'd_running': mean(total(s, 'vllm:num_requests_running') for s in d_series),
        'd_kv': mean(total(s, 'vllm:kv_cache_usage_perc') for s in d_series),
        'd_kv_max': max(total(s, 'vllm:kv_cache_usage_perc') for s in d_series),
        'd_gen_tps': delta('vllm:generation_tokens_total') / span if span else None,
    }
    itl_n = delta('vllm:inter_token_latency_seconds_count')
    out['d_itl_ms'] = delta('vllm:inter_token_latency_seconds_sum') / itl_n * 1000 if itl_n else None
    drafts = delta('vllm:spec_decode_num_drafts_total')
    if drafts:
        out['drafts'] = drafts
        out['accept_len'] = 1 + delta('vllm:spec_decode_num_accepted_tokens_total') / drafts
        out['draft_accept_rate'] = (delta('vllm:spec_decode_num_accepted_tokens_total')
                                    / delta('vllm:spec_decode_num_draft_tokens_total'))
        out['pos_accept'] = [delta('vllm:spec_decode_num_accepted_tokens_per_pos_total', position=str(i)) / drafts
                             for i in range(k)]
    return out


def token_itl_ms(rows: list) -> float | None:
    dec = sum(r['metrics'].get('decode_duration', {}).get('value', 0) for r in rows)
    toks = sum(max(r['metrics'].get('output_sequence_length', {}).get('value', 0) - 1, 0) for r in rows)
    return dec / toks if toks else None


def analyze(case: Path) -> dict:
    status = json.loads((case / 'status.json').read_text())
    agg = json.loads((case / 'perf_out/aiperf/profile_export_aiperf.json').read_text())
    start = datetime.fromisoformat(agg['start_time']).timestamp()
    end = datetime.fromisoformat(agg['end_time']).timestamp()
    send_end = start + status['duration']
    records = [json.loads(line) for line in (case / 'metrics.jsonl').open()]
    inside = window(records, start, end)
    first, last = inside[0], inside[-1]
    span = last['wall'] - first['wall']
    per_req = [json.loads(line) for line in (case / 'perf_out/aiperf/profile_export.jsonl').open()]
    per_req = [r for r in per_req if r['metadata'].get('benchmark_phase') == 'profiling'
               and not r['metadata'].get('was_cancelled')]

    def m(key, stat='avg'):
        return (agg.get(key) or {}).get(stat)

    out = {
        'label': case.name, 'status': status['status'], 'parallel': status['parallel'],
        'spec': status['env_overrides'].get('SPEC_METHOD', 'none'),
        'k': int(status['env_overrides'].get('SPEC_K', 0) or 0),
        'window_s': end - start,
        'requests': m('request_count'), 'errors': len(agg.get('error_summary') or []),
        'out_tps': m('output_token_throughput'),
        'ttft_s': m('time_to_first_token') and m('time_to_first_token') / 1000,
        'ttft_p50_s': m('time_to_first_token', 'p50') and m('time_to_first_token', 'p50') / 1000,
        'ttft_p90_s': m('time_to_first_token', 'p90') and m('time_to_first_token', 'p90') / 1000,
        'itl_ms': m('inter_token_latency'), 'itl_p50_ms': m('inter_token_latency', 'p50'),
        'itl_p90_ms': m('inter_token_latency', 'p90'),
        'tps_user': m('output_token_throughput_per_user'),
        'latency_s': m('request_latency') and m('request_latency') / 1000,
        'osl': m('output_sequence_length'), 'isl': m('input_sequence_length'),
        'eff_conc': m('effective_concurrency'), 'eff_decode_conc': m('effective_decode_concurrency'),
    }

    out.update(d_side(inside, out['k']))
    d0, d1 = series(first, 'd0'), series(last, 'd0')
    p0, p1 = series(first, 'p0'), series(last, 'p0')
    p_series = [series(r, 'p0') for r in inside]
    out['d_waiting'] = mean(total(series(r, 'd0'), 'vllm:num_requests_waiting') for r in inside)
    out['d_preempt'] = total(d1, 'vllm:num_preemptions_total') - total(d0, 'vllm:num_preemptions_total')
    out['p_running'] = mean(total(s, 'vllm:num_requests_running') for s in p_series)
    out['p_waiting'] = mean(total(s, 'vllm:num_requests_waiting') for s in p_series)
    out['p_prompt_tps'] = (total(p1, 'vllm:prompt_tokens_total') - total(p0, 'vllm:prompt_tokens_total')) / span
    for kind in ('', 'external_'):
        q = total(p1, f'vllm:{kind}prefix_cache_queries_total') - total(p0, f'vllm:{kind}prefix_cache_queries_total')
        h = total(p1, f'vllm:{kind}prefix_cache_hits_total') - total(p0, f'vllm:{kind}prefix_cache_hits_total')
        out[f'p_{kind}hit'] = h / q if q else None
    gpu = [r['gpus'] for r in inside]
    for role, host in (('p', status['p_host']), ('d', status['d_host'])):
        utils = [mean(g['util_pct'] for g in rec.get(host, [])) for rec in gpu]
        out[f'{role}_gpu_util'] = mean(u for u in utils if u is not None)

    out['itl_tok_ms'] = token_itl_ms(per_req)
    p_wait = [(r['wall'], total(series(r, 'p0'), 'vllm:num_requests_waiting')) for r in inside]
    peak = next((i for i, (_, w) in enumerate(p_wait) if w > 4), None)
    drained = None if peak is None else next((t for t, w in p_wait[peak:] if w <= 1), None)
    out['p_waiting_max'] = max(w for _, w in p_wait)
    if drained is not None and drained < send_end:
        steady = window(records, drained, send_end)
        out['ss_start_s'] = drained - start
        out.update({f'ss_{key}': value for key, value in d_side(steady, out['k']).items()})
        ss_req = [r for r in per_req if r['metadata']['request_start_ns'] / 1e9 >= drained]
        out['ss_requests'] = len(ss_req)
        out['ss_itl_tok_ms'] = token_itl_ms(ss_req)
    return out


def fmt(v, spec='.1f'):
    return '—' if v is None else format(v, spec)


def main() -> None:
    data = Path(sys.argv[1])
    cases = [data / c for c in sys.argv[2:]] or sorted(p.parent.parent.parent for p in
                                                        data.glob('*/perf_out/aiperf/profile_export_aiperf.json'))
    rows = [analyze(c) for c in cases]
    (data / 'summary.json').write_text(json.dumps(rows, indent=2))
    print('Whole AIPerf window (send window + grace):\n')
    print('| case | out tok/s | req | TTFT s (p50/p90) | ITL ms (p50/p90) | ITL tok-weighted ms | tok/s/user '
          '| D running | D KV % (max) | accept len | per-position acceptance | D ITL ms | P prompt tok/s '
          '| P hit / store hit |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |')
    for r in rows:
        pos = ', '.join(f'{x:.2f}' for x in r.get('pos_accept', [])) or '—'
        print(f"| {r['label']} | {fmt(r['out_tps'])} | {fmt(r['requests'], '.0f')} "
              f"| {fmt(r['ttft_s'])} ({fmt(r['ttft_p50_s'])}/{fmt(r['ttft_p90_s'])}) "
              f"| {fmt(r['itl_ms'])} ({fmt(r['itl_p50_ms'])}/{fmt(r['itl_p90_ms'])}) | {fmt(r['itl_tok_ms'])} "
              f"| {fmt(r['tps_user'])} | {fmt(r['d_running'])} | {fmt(r['d_kv'] * 100)} ({fmt(r['d_kv_max'] * 100)}) "
              f"| {fmt(r.get('accept_len'), '.2f')} | {pos} | {fmt(r['d_itl_ms'])} | {fmt(r['p_prompt_tps'], '.0f')} "
              f"| {fmt(r['p_hit'] and r['p_hit'] * 100, '.0f')}% / "
              f"{fmt(r['p_external_hit'] and r['p_external_hit'] * 100, '.0f')}% |")
    print('\nSteady window (P queue drained -> end of send window):\n')
    print('| case | starts at s | length s | requests | D gen tok/s | D running | D KV % | accept len '
          '| D ITL ms | ITL tok-weighted ms |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for r in rows:
        if 'ss_span_s' not in r:
            print(f"| {r['label']} | P queue never drained | | | | | | | | |")
            continue
        print(f"| {r['label']} | {fmt(r['ss_start_s'], '.0f')} | {fmt(r['ss_span_s'], '.0f')} "
              f"| {r['ss_requests']} | {fmt(r['ss_d_gen_tps'])} | {fmt(r['ss_d_running'])} "
              f"| {fmt(r['ss_d_kv'] * 100)} | {fmt(r.get('ss_accept_len'), '.2f')} | {fmt(r['ss_d_itl_ms'])} "
              f"| {fmt(r['ss_itl_tok_ms'])} |")


if __name__ == '__main__':
    main()
