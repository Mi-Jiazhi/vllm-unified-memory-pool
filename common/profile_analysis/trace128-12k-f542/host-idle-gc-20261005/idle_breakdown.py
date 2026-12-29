"""Per-step GPU busy/idle breakdown of decode GPUs from an nsys sqlite export.

Only steps inside the longest contiguous interval where the decode engine's
running batch >= threshold are counted, so runs with different batch ramps
compare at the same load. Step boundaries are the once-per-step
_compute_slot_mapping_all_groups_kernel on each device.

Partition of each step (priority order, no double counting):
  compute = union of all kernels/memcpy/memset except the two wait kinds
  reduce  = cross_device_reduce time not overlapped by compute
  wait    = ukv_wait_completion time not overlapped by compute/reduce
  idle    = nothing running on the device

usage: idle_breakdown.py decode.sqlite inflight_samples.tsv batch_threshold
"""
import bisect
import collections
import sqlite3
import statistics
import sys

db_path, tsv_path, thr = sys.argv[1], sys.argv[2], int(sys.argv[3])
DEVS = (4, 5, 6, 7)
db = sqlite3.connect(db_path)
mono0 = db.execute("select * from TARGET_INFO_SESSION_START_TIME").fetchone()[3]

samples = []
for line in open(tsv_path):
    p = line.split("\t")
    if p[0].isdigit():
        samples.append((int(p[0]) - mono0, int(p[1])))
best, cur = (0, 0), None
for t, r in samples:
    if r >= thr:
        cur = (cur[0], t) if cur else (t, t)
        if cur[1] - cur[0] > best[1] - best[0]:
            best = cur
    else:
        cur = None
A, B = best
runs = [r for t, r in samples if A <= t <= B]
print(f"window running>={thr}: {A/1e9:.1f}..{B/1e9:.1f}s ({(B-A)/1e9:.1f}s), "
      f"running min={min(runs)} median={statistics.median(runs)} max={max(runs)}")


def ids(pat):
    return {r[0] for r in db.execute("select id from StringIds where value like ?", (pat,))}


MARK = ids("%_compute_slot_mapping_all_groups_kernel%")
WAIT = ids("%ukv_wait_completion%")
RED = ids("%cross_device_reduce%")
MOE = ids("fused_moe_kernel")


def merge(iv):
    iv.sort()
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    starts = [x[0] for x in out]
    pre = [0]
    for s, e in out:
        pre.append(pre[-1] + e - s)
    return out, starts, pre


def cov(m, t):
    out, starts, pre = m
    j = bisect.bisect_right(starts, t) - 1
    if j < 0:
        return 0
    return pre[j] + min(t, out[j][1]) - out[j][0]


def covered(m, a, b):
    return cov(m, b) - cov(m, a)


def busy_at(m, t):
    out, starts, _ = m
    j = bisect.bisect_right(starts, t) - 1
    return j >= 0 and out[j][1] > t


M = {}
info = {}
for d in DEVS:
    real, red, wait, marks, moe = [], [], [], [], []
    for s, e, n in db.execute(
            "select start,end,demangledName from CUPTI_ACTIVITY_KIND_KERNEL "
            "where deviceId=? and start<? and end>?", (d, B + 1e9, A - 1e9)):
        if n in WAIT:
            wait.append((s, e))
        elif n in RED:
            red.append((s, e))
        else:
            real.append((s, e))
            if n in MARK:
                marks.append(s)
            elif n in MOE:
                moe.append((s, e))
    for tbl in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        real += db.execute(f"select start,end from {tbl} where deviceId=? and start<? and end>?",
                           (d, B + 1e9, A - 1e9)).fetchall()
    M[d] = {
        "real": merge(list(real)),
        "real_red": merge(real + red),
        "all": merge(real + red + wait),
    }
    marks.sort()
    moe.sort()
    info[d] = (marks, moe)

steps_dev4 = None
print(f"{'dev':>4} {'steps':>6} {'step_mean':>9} {'step_p50':>8} | {'compute':>7} {'reduce':>6} "
      f"{'wait':>5} {'idle':>5} | idle@boundary idle@forward  (ms/step)")
bins = [(0.1, 0.5), (0.5, 2), (2, 10), (10, 50), (50, 150), (150, 2000)]
gap_stats = collections.defaultdict(lambda: [0, 0.0, 0])  # bin -> n, ms, n_all4idle
total_steps = 0
for d in DEVS:
    marks, moe = info[d]
    mk = [m for m in marks if A <= m <= B]
    steps = list(zip(mk, mk[1:]))
    n = len(steps)
    total_steps += n
    lens = [(b - a) / 1e6 for a, b in steps]
    c = r = w = idle = 0
    for a, b in steps:
        span = b - a
        cr = covered(M[d]["real"], a, b)
        crr = covered(M[d]["real_red"], a, b)
        ca = covered(M[d]["all"], a, b)
        c += cr
        r += crr - cr
        w += ca - crr
        idle += span - ca
    # boundary region per step: last MoE end before marker .. first MoE start after
    ms_ = [x[0] for x in moe]
    regions = []
    for m in mk:
        i = bisect.bisect_left(ms_, m)
        if 0 < i < len(moe):
            regions.append((moe[i - 1][1], moe[i][0]))
    rs = [x[0] for x in regions]
    lo, hi = mk[0], mk[-1]
    out, _, _ = M[d]["all"]
    gaps = []
    prev_end = lo
    j = bisect.bisect_right([x[0] for x in out], lo) - 1
    for s, e in out[max(j, 0):]:
        if s >= hi:
            break
        if s > prev_end:
            gaps.append((prev_end, s))
        prev_end = max(prev_end, e)
    ib = ifw = 0
    for s, e in gaps:
        mid = (s + e) / 2
        k = bisect.bisect_right(rs, mid) - 1
        if k >= 0 and regions[k][0] <= mid <= regions[k][1]:
            ib += e - s
        else:
            ifw += e - s
        ms = (e - s) / 1e6
        for bl, bh in bins:
            if bl <= ms < bh:
                g = gap_stats[(bl, bh)]
                g[0] += 1
                g[1] += ms
                if not any(busy_at(M[o]["all"], mid) for o in DEVS if o != d):
                    g[2] += 1
    print(f"{d:>4} {n:>6} {statistics.mean(lens):9.2f} {statistics.median(lens):8.2f} | "
          f"{c/n/1e6:7.2f} {r/n/1e6:6.2f} {w/n/1e6:5.2f} {idle/n/1e6:5.2f} | "
          f"{ib/n/1e6:12.2f} {ifw/n/1e6:12.2f}")
print("idle gaps by size, averaged over the 4 devices:")
per = total_steps / 1000
for bl, bh in bins:
    g = gap_stats[(bl, bh)]
    print(f"  {bl:>5}-{bh:<5}ms: per 1000 steps n={g[0]/per:7.1f}  ms/step={g[1]/total_steps:5.2f}  "
          f"all-4-idle at midpoint={g[2]/max(g[0],1)*100:4.0f}%")
