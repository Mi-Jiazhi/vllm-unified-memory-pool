#!/usr/bin/env python3
"""Diagnostics only: host-to-device copies per decode step of D traces.

Usage: h2d_per_step.py TRACE.json.gz [TRACE ...]

Per trace: H2D copies, MB and stream time per step (decode execute_context
steps), the streams they ran on, and the largest size classes. Block-table
commits show up as multiples of rows x max_num_blocks_per_req x 4 bytes;
on the compute stream they serialize behind whatever precedes them (with PP,
the wait for the peer stage).
"""

import collections
import gzip
import json
import re
import sys

STEP = re.compile(r'execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)')


def main() -> None:
    for path in sys.argv[1:]:
        events = json.load(gzip.open(path))['traceEvents']
        steps = len([e for e in events if e.get('cat') == 'user_annotation'
                     and STEP.fullmatch(e.get('name', '')) and STEP.fullmatch(e['name']).group(2) == '0'])
        spans = sorted((e['ts'], e['ts'] + e['dur']) for e in events
                       if e.get('cat') == 'gpu_user_annotation' and STEP.fullmatch(e.get('name', ''))
                       and STEP.fullmatch(e['name']).group(2) == '0')
        lo, hi = spans[0][0], max(end for _, end in spans)
        copies = [e for e in events if e.get('cat') == 'gpu_memcpy' and 'HtoD' in e['name']
                  and lo <= e['ts'] <= hi]
        kernel_streams = collections.Counter(e.get('args', {}).get('stream') for e in events
                                             if e.get('cat') == 'kernel' and lo <= e['ts'] <= hi)
        compute = kernel_streams.most_common(1)[0][0] if kernel_streams else None
        count, duration, streams = collections.Counter(), collections.Counter(), collections.Counter()
        for e in copies:
            size = e.get('args', {}).get('bytes')
            count[size] += 1
            duration[size] += e['dur']
            streams[e.get('args', {}).get('stream')] += e['dur']
        total_bytes = sum(e.get('args', {}).get('bytes', 0) for e in copies)
        on_compute = streams.get(compute, 0)
        print(f'{path}\n  steps {steps}  H2D/step {len(copies) / steps:.1f}  '
              f'MB/step {total_bytes / steps / 1e6:.1f}  ms/step {sum(duration.values()) / steps / 1e3:.3f}  '
              f'on compute stream {compute}: {on_compute / steps / 1e3:.3f} ms/step')
        for size, total in sorted(duration.items(), key=lambda kv: -kv[1])[:8]:
            print(f'    {size} bytes x{count[size] / steps:.1f}/step  {total / count[size]:.1f} us each')


if __name__ == '__main__':
    main()
