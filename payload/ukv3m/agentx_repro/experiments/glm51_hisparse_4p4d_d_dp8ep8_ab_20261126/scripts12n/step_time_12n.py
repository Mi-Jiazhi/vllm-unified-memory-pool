#!/usr/bin/env python3
"""Per-D verify-round time against the D's running count over the AIPerf window.

Multi-instance form of agentx_spec_1p1d_20261106/step_time.py. Per D and 10 s
window: round time = mean running x seconds / spec-decode rounds (every
running request is in one round per step; without speculative decoding the
generated tokens stand in for rounds), acceptance length = 1 + accepted /
rounds. Windows are binned by the D's mean running; a bin pools all Ds.

Usage: step_time_12n.py [--output JSON] [--skip-seconds N] CASE_DIR...
"""

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

BINS = [(1, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 1000)]
WINDOW = 10


def _sum(series: Dict[str, float], prefix: str) -> float:
    return sum(v for k, v in series.items() if k.startswith(prefix))


def case_bins(case: Path, skip_s: float = 0.0) -> Dict[str, object]:
    status = json.loads((case / 'status.json').read_text())
    agg = json.loads((case / 'perf_out/aiperf/profile_export_aiperf.json').read_text())
    start = datetime.fromisoformat(agg['start_time']).timestamp()
    end = start + status['duration']
    start += skip_s
    recs = [json.loads(line) for line in (case / 'metrics.jsonl').open()]
    recs = [r for r in recs if start <= r['wall'] <= end]
    decode = [inst['name'] for inst in status['instances'] if inst['role'] == 'decode']
    pooled: Dict[Tuple[int, int], List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    per_d = {}
    for name in decode:
        acc: Dict[Tuple[int, int], List[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
        rows = [r for r in recs if r['inst'].get(name)]
        for i in range(0, len(rows) - WINDOW, WINDOW):
            a, b = rows[i], rows[i + WINDOW]
            sa, sb = a['inst'][name], b['inst'][name]
            rounds = _sum(sb, 'vllm:spec_decode_num_drafts_total{') - _sum(sa, 'vllm:spec_decode_num_drafts_total{')
            accepted = (_sum(sb, 'vllm:spec_decode_num_accepted_tokens_total{')
                        - _sum(sa, 'vllm:spec_decode_num_accepted_tokens_total{'))
            if rounds <= 0:
                rounds = _sum(sb, 'vllm:generation_tokens_total{') - _sum(sa, 'vllm:generation_tokens_total{')
                accepted = 0.0
            inside = rows[i:i + WINDOW]
            run = sum(_sum(r['inst'][name], 'vllm:num_requests_running{') for r in inside) / len(inside)
            if rounds <= 0 or run < 1:
                continue
            for key in BINS:
                if key[0] <= run < key[1]:
                    for target in (acc[key], pooled[key]):
                        target[0] += run * (b['wall'] - a['wall'])
                        target[1] += rounds
                        target[2] += accepted
                        target[3] += 1
        per_d[name] = _cells(acc)
    return {'case': case.name, 'per_d': per_d, 'pooled': _cells(pooled)}


def _cells(acc) -> Dict[str, Dict[str, float]]:
    out = {}
    for lo, hi in BINS:
        busy, rounds, accepted, windows = acc[(lo, hi)]
        if rounds:
            round_ms = busy / rounds * 1000
            accept_len = 1 + accepted / rounds
            out[f'{lo}-{hi}'] = {'round_ms': round_ms, 'accept_len': accept_len,
                                 'token_ms': round_ms / accept_len, 'windows': windows}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('cases', nargs='+')
    parser.add_argument('--output', default=None)
    parser.add_argument('--skip-seconds', type=float, default=0.0,
                        help='drop the first N seconds of the AIPerf window')
    args = parser.parse_args()
    results = [case_bins(Path(c), args.skip_seconds) for c in args.cases]
    head = ' | '.join(f'running {lo}-{hi}' for lo, hi in BINS)
    print(f'| case | D | {head} |')
    print('| --- | --- |' + ' ---: |' * len(BINS))
    for res in results:
        for name, cells in [*res['per_d'].items(), ('all', res['pooled'])]:
            row = []
            for lo, hi in BINS:
                c = cells.get(f'{lo}-{hi}')
                row.append(f"{c['round_ms']:.0f} ms / {c['accept_len']:.2f} / {c['token_ms']:.1f}" if c else '—')
            print(f"| {res['case']} | {name} | " + ' | '.join(row) + ' |')
    print('cells: round time / acceptance length / ms per token')
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
