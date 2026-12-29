"""Parse ukv-stall-diag v2 reports from a decode.log.

Usage: parse_diag.py decode.log [min_host_step_p50_ms]
Prints, per report window with host_step p50 >= threshold (full-batch
windows), the per-field mean/p50/p90 and the slow-step excess, then the
aggregated slowest-step vectors and block/late stretches across windows.
"""
import collections
import re
import sys

path = sys.argv[1]
thr = float(sys.argv[2]) if len(sys.argv) > 2 else 40.0
pfx = re.compile(r"^\((?:Worker_TP\d+_EP\d+) pid=\d+\)\s?")
reports = []
cur = None
for line in open(path, errors="replace"):
    line = pfx.sub("", line.rstrip("\n"))
    if line.startswith("ukv-stall-diag dev="):
        m = re.search(r"dev=(\d+) .*steps=(\d+) window=(\d+) wall=([\d.]+)\.\.([\d.]+)", line)
        cur = {"dev": int(m[1]), "steps": int(m[2]), "w0": float(m[4]),
               "w1": float(m[5]), "fields": {}, "slowest": [], "stuck": [],
               "gc": [], "excess": ""}
        reports.append(cur)
        continue
    if cur is None or not line.startswith("  "):
        continue
    s = line.strip()
    m = re.match(r"(\w+)\s+mean=\s*([\d.]+) p50=\s*([\d.]+) p90=\s*([\d.]+) "
                 r"p99=\s*([\d.]+) max=\s*([\d.]+) n>=2ms=(\d+)", s)
    if m:
        cur["fields"][m[1]] = tuple(float(x) for x in m.groups()[1:])
    elif s.startswith("slow steps"):
        cur["excess"] = s
    elif s.startswith("slowest"):
        cur["slowest"].append(dict(kv.split("=") for kv in s.split()[1:]))
    elif s.startswith("gc "):
        cur["gc"].append(s)
    elif s.startswith(("block", "late")):
        m = re.match(r"(block|late)\s+([\d.]+)ms n=\s*(\d+) max=\s*([\d.]+)ms (.*)", s)
        if m:
            cur["stuck"].append((m[1], float(m[2]), int(m[3]), float(m[4]), m[5]))

full = [r for r in reports if r["fields"].get("host_step", (0, 0))[1] >= thr]
print(f"reports={len(reports)} full-batch windows (host_step p50>={thr}ms)={len(full)}")
fields = ["gap_pre_exec", "dequeue", "execute", "drain", "sync_prep",
          "update_states", "retire_commit", "prepare_inputs", "build_attn_md",
          "prep_writeback", "forward", "exec_other", "gap_pre_sample",
          "sample", "gc", "host_step"]
for dev in sorted({r["dev"] for r in full}):
    rs = [r for r in full if r["dev"] == dev]
    print(f"\n=== dev{dev}: {len(rs)} windows, steps {rs[0]['steps']}..{rs[-1]['steps']}")
    print(f"  {'field':15s} {'mean':>8s} {'p50':>8s} {'p90':>8s} {'p99':>8s} {'n>=2ms/1000':>12s}")
    for f in fields:
        v = [r["fields"][f] for r in rs if f in r["fields"]]
        if not v:
            continue
        avg = lambda i: sum(x[i] for x in v) / len(v)
        print(f"  {f:15s} {avg(0):8.3f} {avg(1):8.3f} {avg(2):8.3f} {avg(3):8.3f} {avg(5):12.1f}")
    for r in rs[:3]:
        print("  " + r["excess"][:230])
    sl = [s for r in rs for s in r["slowest"]]
    sl.sort(key=lambda s: -float(s["step"]))
    print("  slowest steps (all windows):")
    for s in sl[:10]:
        print("   " + " ".join(f"{k}={v}" for k, v in s.items()))
    agg = collections.defaultdict(lambda: [0.0, 0, 0.0])
    for r in rs:
        for kind, ms, n, mx, loc in r["stuck"]:
            a = agg[(kind, loc)]
            a[0] += ms
            a[1] += n
            a[2] = max(a[2], mx)
    nsteps = len(rs) * 1000
    print("  stretches (per 1000 steps):")
    for (kind, loc), (ms, n, mx) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:10]:
        print(f"   {kind:5s} {ms/nsteps*1000:8.1f}ms n={n/nsteps*1000:6.1f} max={mx:7.2f} {loc[:150]}")
    gcs = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for r in rs:
        for g in r["gc"]:
            m = re.match(r"gc gen=(\d) main_thread=(\w+) n=(\d+) sum=([\d.]+)ms p50=[\d.]+ max=([\d.]+)", g)
            k = (m[1], m[2])
            gcs[k][0] += int(m[3])
            gcs[k][1] += float(m[4])
            gcs[k][2] = max(gcs[k][2], float(m[5]))
    for (gen, main), (n, sm, mx) in sorted(gcs.items()):
        print(f"   gc gen={gen} main={main:5s} n/1000={n/nsteps*1000:7.1f} sum/1000={sm/nsteps*1000:7.2f}ms max={mx:.2f}ms")
