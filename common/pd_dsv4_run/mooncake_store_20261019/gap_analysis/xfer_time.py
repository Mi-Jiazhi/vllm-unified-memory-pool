"""D-side NIXL transfer time (vllm:nixl_xfer_time_seconds) p50 / p90 in the send window.

Quantiles are interpolated inside the histogram buckets of the window's
counter deltas. Usage: xfer_time.py RUN [RUN ...] (names from common.CASES).
"""
import sys
from common import *

PREFIX = 'vllm:nixl_xfer_time_seconds_bucket'


def buckets(sample):
    out = {}
    for key, value in (sample.get('decode') or {}).items():
        if key.startswith(PREFIX):
            le = re.search(r'le="([^"]+)"', key).group(1)
            edge = float('inf') if le == '+Inf' else float(le)
            out[edge] = out.get(edge, 0.0) + value
    return out


def quantile(delta, q):
    edges = sorted(delta)
    total = delta[edges[-1]]
    if total <= 0:
        return None
    target = q * total
    lo_edge, lo_count = 0.0, 0.0
    for edge in edges:
        count = delta[edge]
        if count >= target:
            if edge == float('inf'):
                return lo_edge
            span = count - lo_count
            return lo_edge + (edge - lo_edge) * ((target - lo_count) / span if span else 0)
        lo_edge, lo_count = edge, count
    return edges[-1]


for name in sys.argv[1:]:
    case = resolve(CASES[name])
    start, end, _ = window(case)
    rows = [json.loads(l) for l in open(case / 'metrics.jsonl') if l.strip()]
    inside = [r for r in rows if r.get('decode') and start <= r['wall'] < end]
    first, last = buckets(inside[0]), buckets(inside[-1])
    delta = {edge: last[edge] - first.get(edge, 0.0) for edge in last}
    print(
        f"{name:9s} transfers={delta[max(delta)]:.0f} "
        f"p50={1000 * quantile(delta, 0.5):.1f}ms p90={1000 * quantile(delta, 0.9):.1f}ms"
    )
