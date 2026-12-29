"""What the host was doing during GPU idle gaps on one decode device (nsys sqlite).

usage: gap_host_activity.py decode.sqlite [device=4] [start_s=300] [end_s=360]

1. Launch lag of the first kernel after each 0.2-2 ms gap: kernel start minus
   the return of the CUDA call that launched it. ~0 means the GPU was waiting
   for the host to launch; milliseconds means the kernel was already queued and
   waited on a dependency (an event from another stream).
2. For gaps >= 2 ms: how many CUDA calls the busiest host thread of that
   process (the model thread) made inside the gap, and the longest stretch it
   made none. A long silence means the thread was blocked in something that
   does not touch CUDA (GC, a native wait, IPC).
"""

import bisect
import collections
import sqlite3
import sys

db = sqlite3.connect(sys.argv[1])
dev = int(sys.argv[2]) if len(sys.argv) > 2 else 4
A = float(sys.argv[3]) * 1e9 if len(sys.argv) > 3 else 300e9
B = float(sys.argv[4]) * 1e9 if len(sys.argv) > 4 else 360e9

rows = db.execute(
    "select start,end,correlationId from CUPTI_ACTIVITY_KIND_KERNEL "
    "where deviceId=? and start<? and end>? order by start", (dev, B, A)).fetchall()
gaps = []
cur = A
for s, e, _ in rows:
    if s > cur and s - cur >= 200e3:
        gaps.append((cur, s))
    cur = max(cur, e)
starts = [r[0] for r in rows]

pid = db.execute("select globalPid from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? limit 1",
                 (dev,)).fetchone()[0] >> 24
lo, hi = pid << 24, (pid + 1) << 24
rt = db.execute("select correlationId,start,end,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME "
                "where globalTid>=? and globalTid<?", (lo, hi)).fetchall()
by_cid = {c: (s, e) for c, s, e, _ in rt}

small = [(s, e) for s, e in gaps if e - s < 2e6]
lag = []
for s, e in small:
    i = bisect.bisect_right(starts, e - 1)
    if i < len(rows) and rows[i][0] - e < 100e3 and rows[i][2] in by_cid:
        lag.append(((rows[i][0] - by_cid[rows[i][2]][1]) / 1e3, (e - s) / 1e3))
for name, sel in (("0.2-0.5ms", lambda g: g <= 500), ("0.5-2ms", lambda g: g > 500)):
    v = sorted(x for x, g in lag if sel(g))
    if v:
        print(f"gaps {name}: n={len(v)} launch lag us p25={v[len(v)//4]:.0f} "
              f"p50={v[len(v)//2]:.0f} p75={v[3*len(v)//4]:.0f}")

big = [(s, e) for s, e in gaps if e - s >= 2e6]
tid_calls = collections.Counter(t for _, s, _, t in rt if A <= s <= B)
main = tid_calls.most_common(1)[0][0]
ms = sorted(s for _, s, _, t in rt if t == main and A - 1e8 <= s <= B)
calls, silence = [], []
for s, e in big:
    i, j = bisect.bisect_left(ms, s), bisect.bisect_left(ms, e)
    pts = [s] + ms[i:j] + [e]
    calls.append(j - i)
    silence.append(max(pts[k + 1] - pts[k] for k in range(len(pts) - 1)) / (e - s))
if big:
    calls.sort()
    silence.sort()
    print(f"gaps >=2ms: n={len(big)} model-thread CUDA calls inside p50={calls[len(calls)//2]} "
          f"; longest silence / gap p50={silence[len(silence)//2]*100:.0f}%")
