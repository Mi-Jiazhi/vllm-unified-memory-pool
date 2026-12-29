"""Local / store / total prefix reuse and P KV usage per 10-minute slice.

Usage: python time_slices.py CASE [CASE ...]   (names from common.CASES)
"""
import sys

from common import CASES, resolve, samples, window

for name in sys.argv[1:]:
    case = resolve(CASES[name])
    start, end, _ = window(case)
    inside = [x for x in samples(case) if start <= x['wall'] < end]
    kv = [x['kv'] for x in inside]
    print(f"{name}: P KV mean/peak {100 * sum(kv) / len(kv):.1f}% / {100 * max(kv):.1f}%")
    for a, b in ((0, 600), (600, 1200), (1200, 1800)):
        part = [x for x in inside if start + a <= x['wall'] < start + b]
        if len(part) < 2:
            continue
        dq = part[-1]['q'] - part[0]['q']
        dh = part[-1]['h'] - part[0]['h']
        de = part[-1]['eh'] - part[0]['eh']
        kv_part = [x['kv'] for x in part]
        print(
            f"   [{a:4d},{b:4d})s local={dh / dq:5.1%} store={de / dq:5.1%} "
            f"total={(dh + de) / dq:5.1%} P_KV={100 * sum(kv_part) / len(kv_part):4.1f}%"
        )
