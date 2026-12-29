"""Time the per-page CPU stages of one rank's 44K restore, outside the engine.

usage: bench_restore_cpu.py   (reuses bench_restore_prepare's synthetic plan)
"""

import os
import runpy
import sys
import time

import msgspec

sys.argv = [sys.argv[0], *sys.argv[1:]]
here = os.path.dirname(os.path.abspath(__file__))
env = runpy.run_path(os.path.join(here, "bench_restore_prepare.py"))
aw, plan, archive, targets, homes = (
    env["aw"],
    env["plan"],
    env["archive"],
    env["targets"],
    env["homes"],
)
ArchivePlan = env["ArchivePlan"]


def timed(label, fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - start)
    print(f"{label:<44} {1e3 * best:8.2f} ms")
    return result


wire = timed("plan.to_wire (D offer, P event)", plan.to_wire)
blob = timed("msgpack encode wire", lambda: msgspec.msgpack.encode(wire))
print(f"{'  wire bytes':<44} {len(blob):8d}")
timed("msgpack decode", lambda: msgspec.msgpack.decode(blob))
other = timed("ArchivePlan.from_wire", lambda: ArchivePlan.from_wire(wire))
timed("plan == plan (start() frozen check)", lambda: other == plan)
timed("_targets", lambda: aw.NixlArchiveWorker._targets(plan, targets))
timed("_verify_restore_rows", lambda: archive._verify_restore_rows(plan, homes))
