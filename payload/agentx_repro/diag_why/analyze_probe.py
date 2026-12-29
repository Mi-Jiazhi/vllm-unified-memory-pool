#!/usr/bin/env python3
"""Per-probe load timeline of probe_dram_hit.py (PLAN_same_step_load_report_20261103 §5.2).

Usage: analyze_probe.py CASE_DIR DIAG_A DIAG_B [--json OUT]

For every probe: the step k that admitted its store load, the step whose output
reported the load done (learned), the first step that computed it, the number of
schedule() calls from k to that first compute (quiet empty steps included), the
read window over all workers (A and B), read done -> first compute, the idle
time of each host's GPU right before the first compute, the empty steps between
the cold prompt's last chunk and the probe's first compute (scenario B), the
engine calls that drained the batch queue without scheduling, and the TTFT.
"""

import argparse
import glob
import json
import os
import statistics


def _jsonl(pattern: str) -> list:
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path, errors='ignore') as source:
            for line in source:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows


def _exec_by_host(diag: str) -> list:
    """One worker's exec records (TP ranks step together): the first file."""
    paths = sorted(glob.glob(os.path.join(diag, 'exec_*.jsonl')))
    if not paths:
        return []
    rows = _jsonl(paths[0])
    rows.sort(key=lambda r: r['t'])
    return rows


def _busy_end(record: dict) -> float:
    return record['t'] + max(record.get('cpu_s') or 0.0, (record.get('gpu_ms') or 0.0) / 1e3)


def _exec_at(rows: list, t0: float, tok: int) -> int | None:
    for index, record in enumerate(rows):
        if record['t'] >= t0 - 0.05 and record['tok'] == tok:
            return index
    return None


def _idle_before(rows: list, t0: float, tok: int, since: float | None) -> float | None:
    """GPU idle before the step scheduled at t0, back to ``since`` or the previous step."""
    index = _exec_at(rows, t0, tok)
    if index is None:
        return None
    floors = [x for x in (since, _busy_end(rows[index - 1]) if index > 0 else None) if x is not None]
    return round(rows[index]['t'] - max(floors), 3) if floors else None


def analyze(case: str, diag_a: str, diag_b: str) -> list:
    probes = _jsonl(os.path.join(case, 'probes.jsonl'))
    rq = _jsonl(os.path.join(diag_a, 'why_rq_*.jsonl'))
    steps = sorted(_jsonl(os.path.join(diag_a, 'why_step_*.jsonl')), key=lambda r: r['sid'])
    outs = _jsonl(os.path.join(diag_a, 'why_out_*.jsonl'))
    engs = [r for r in _jsonl(os.path.join(diag_a, 'why_eng_*.jsonl')) if r.get('k') == 'step']
    loads = (_jsonl(os.path.join(diag_a, 'why_load_*.jsonl'))
             + _jsonl(os.path.join(diag_b, 'why_load_*.jsonl')))
    exec_a = _exec_by_host(diag_a)
    exec_b = _exec_by_host(diag_b)

    # Real schedule() call index: quiet (unrecorded, empty) calls precede a record.
    real, count = {}, 0
    for step in steps:
        count += step.get('quiet', 0) + 1
        real[step['sid']] = count

    def find_rq(n_prompt: int, t: float) -> dict | None:
        best = [r for r in rq if r['prompt'] == n_prompt and t - 2 <= r['t'] <= t + 60]
        return min(best, key=lambda r: r['t']) if best else None

    def alloc_steps(index: int) -> tuple:
        admit = first = last = None
        for step in steps:
            for attempt in step.get('alloc', ()):
                if attempt['i'] != index or attempt['res'] != 'ok':
                    continue
                if attempt['async']:
                    admit = admit or step
                elif attempt['new'] > 0:
                    first = first or step
                    last = step
        return admit, first, last

    results = []
    colds = {(r['scenario'], r['round']): r for r in probes if r['kind'] == 'cold'}
    for probe in (r for r in probes if r['kind'] == 'probe'):
        row = {'probe': f"{probe['scenario']}{probe['round']}", 'ttft': probe.get('ttft'),
               'answer_ok': probe.get('answer_ok'),
               'store_hits': probe.get('P_delta', {}).get('external_prefix_cache_hits_total'),
               'local_hits': probe.get('P_delta', {}).get('prefix_cache_hits_total')}
        request = find_rq(probe['n_prompt'], probe['t_send'])
        if request is None:
            row['error'] = 'request not found in why_rq'
            results.append(row)
            continue
        index, rid = request['i'], request['rid']
        admit, first, _ = alloc_steps(index)
        learned = next((o for o in sorted(outs, key=lambda o: o['t']) if index in o.get('learned', ())), None)
        mine = [r for r in loads if r['rid'] == rid]
        row.update({'rid': rid, 'arrive': request['t'], 'n_load_records': len(mine)})
        if admit is not None:
            row['k_sid'] = admit['sid']
            row['admit_t'] = admit['t0']
        if first is not None:
            row['first_sid'] = first['sid']
            row['first_t'] = first['t0']
        if admit is not None and first is not None:
            row['k_to_first'] = real[first['sid']] - real[admit['sid']]
        if learned is not None:
            row['learned_t'] = learned['t']
            if learned.get('sid') is not None and admit is not None:
                row['learned_step'] = real[learned['sid']] - real[admit['sid']]
        if mine:
            ends = [r['end'] for r in mine if 'end' in r]
            row['read_start'] = min(r.get('start', r.get('enq', 0)) for r in mine)
            row['read_done'] = max(ends) if ends else None
            row['late_reports'] = sum(1 for r in mine if r.get('late'))
            row['reported_max'] = max(r.get('reported', 0) for r in mine)
        if row.get('read_done'):
            row['load_s'] = round(row['read_done'] - row['read_start'], 3)
            if admit is not None:
                row['admit_to_read_done'] = round(row['read_done'] - admit['t0'], 3)
        if admit is not None and row.get('learned_t'):
            row['admit_to_learned'] = round(row['learned_t'] - admit['t0'], 3)
        if first is not None and row.get('read_done'):
            row['read_done_to_first'] = round(first['t0'] - row['read_done'], 3)
        if first is not None and row.get('learned_t'):
            row['learned_to_first'] = round(first['t0'] - row['learned_t'], 3)
        if first is not None:
            since = row.get('read_done') if probe['scenario'] == 'A' else None
            row['idle_A'] = _idle_before(exec_a, first['t0'], first['tok'], since)
            row['idle_B'] = _idle_before(exec_b, first['t0'], first['tok'], since)
        cold = colds.get((probe['scenario'], probe['round']))
        if cold is not None and first is not None:
            cold_rq = find_rq(cold['n_prompt'], cold['t_send'])
            if cold_rq is not None:
                _, _, cold_last = alloc_steps(cold_rq['i'])
                if cold_last is not None:
                    between = [s for s in steps if cold_last['sid'] < s['sid'] <= first['sid']]
                    row['cold_last_sid'] = cold_last['sid']
                    row['empty_steps'] = (sum(1 for s in between if s['tok'] == 0 and s is not first)
                                          + sum(s.get('quiet', 0) for s in between))
                    row['cold_last_to_first'] = round(first['t0'] - cold_last['t0'], 3)
                    if row.get('k_sid') is not None:
                        row['k_after_cold_last'] = real[row['k_sid']] - real[cold_last['sid']]
                    for name, rows in (('A', exec_a), ('B', exec_b)):
                        i_cold = _exec_at(rows, cold_last['t0'], cold_last['tok'])
                        i_first = _exec_at(rows, first['t0'], first['tok'])
                        if i_cold is not None and i_first is not None:
                            row[f'gap_{name}'] = round(rows[i_first]['t'] - _busy_end(rows[i_cold]), 3)
        if admit is not None and first is not None:
            row['drains'] = sum(1 for e in engs if admit['t0'] <= e['t0'] <= first['t0']
                                and e.get('q0') == 1 and e.get('q1') == 0)
        results.append(row)
    return results


_COLUMNS = ('probe', 'k_to_first', 'learned_step', 'late_reports', 'load_s', 'admit_to_read_done',
            'admit_to_learned', 'read_done_to_first', 'learned_to_first', 'idle_A', 'idle_B', 'empty_steps',
            'k_after_cold_last', 'gap_A', 'gap_B', 'drains', 'ttft', 'answer_ok', 'store_hits', 'local_hits')


def _fmt(value) -> str:
    if value is None:
        return '-'
    if isinstance(value, float):
        return f'{value:.3f}' if abs(value) < 100 else f'{value:.0f}'
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('case')
    parser.add_argument('diag_a')
    parser.add_argument('diag_b')
    parser.add_argument('--json')
    args = parser.parse_args()
    rows = analyze(args.case, args.diag_a, args.diag_b)
    print('\t'.join(_COLUMNS))
    for row in rows:
        print('\t'.join(_fmt(row.get(c)) for c in _COLUMNS) + ('\t' + row['error'] if 'error' in row else ''))
    for scenario in sorted({r['probe'][0] for r in rows}):
        mine = [r for r in rows if r['probe'][0] == scenario and 'error' not in r]
        summary = {}
        for column in ('k_to_first', 'learned_step', 'load_s', 'admit_to_read_done', 'admit_to_learned',
                       'read_done_to_first', 'learned_to_first', 'idle_A', 'idle_B', 'empty_steps', 'gap_A',
                       'gap_B', 'ttft'):
            values = [r[column] for r in mine if r.get(column) is not None]
            if values:
                summary[column] = round(statistics.median(values), 3)
        print(f'median {scenario}: ' + json.dumps(summary))
    if args.json:
        with open(args.json, 'w') as sink:
            json.dump(rows, sink, indent=1)


if __name__ == '__main__':
    main()
