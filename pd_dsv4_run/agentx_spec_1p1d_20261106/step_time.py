#!/usr/bin/env python3
"""D step time against batch size from the 1 Hz sampler over the AIPerf window.

Per 10 s window: step time = mean running x seconds / spec-decode rounds (each
running request is in one round per step); without speculative decoding the
generated tokens stand in for rounds. Windows are binned by mean running.

Usage: step_time.py DATA_DIR CASE...
"""

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from analyze_spec import series, total

BINS = [(1, 2), (2, 4), (4, 6), (6, 9), (9, 13), (13, 20), (20, 40)]


def main() -> None:
    data = Path(sys.argv[1])
    print('| case | ' + ' | '.join(f'running {a}-{b}' for a, b in BINS) + ' |')
    print('| --- |' + ' ---: |' * len(BINS))
    for name in sys.argv[2:]:
        case = data / name
        agg = json.loads((case / 'perf_out/aiperf/profile_export_aiperf.json').read_text())
        start = datetime.fromisoformat(agg['start_time']).timestamp()
        end = datetime.fromisoformat(agg['end_time']).timestamp()
        recs = [json.loads(line) for line in (case / 'metrics.jsonl').open()]
        recs = [r for r in recs if start <= r['wall'] <= end]
        acc = defaultdict(lambda: [0.0, 0.0])
        for a, b in zip(recs[::10], recs[10::10]):
            sa, sb = series(a, 'd0'), series(b, 'd0')
            rounds = (total(sb, 'vllm:spec_decode_num_drafts_total')
                      - total(sa, 'vllm:spec_decode_num_drafts_total'))
            if not rounds:
                rounds = total(sb, 'vllm:generation_tokens_total') - total(sa, 'vllm:generation_tokens_total')
            run = sum(total(series(r, 'd0'), 'vllm:num_requests_running') for r in recs
                      if a['wall'] <= r['wall'] < b['wall']) / 10
            if rounds <= 0 or run < 1:
                continue
            for lo, hi in BINS:
                if lo <= run < hi:
                    acc[(lo, hi)][0] += run * (b['wall'] - a['wall'])
                    acc[(lo, hi)][1] += rounds
        cells = []
        for key in BINS:
            busy, rounds = acc[key]
            cells.append(f'{busy / rounds * 1000:.0f} ms' if rounds else '—')
        print(f'| {name} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
