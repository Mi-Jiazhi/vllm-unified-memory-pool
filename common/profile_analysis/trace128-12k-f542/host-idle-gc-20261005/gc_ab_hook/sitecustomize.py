"""GC A/B hook for decode-side processes (UNIFIED_KV_ROLE=consumer only).

Both arms: record every generation-2 collection (wall time, pause) via a
gc callback that only appends to a list (no locks, no I/O), and a daemon
thread prints one "ukv-gc-stats" line every 30 s with those events,
gc.get_stats() and RSS.

UKV_GC_NO_FULL=1 additionally raises the third GC threshold so automatic
full collections never trigger; explicit gc.collect() calls (vLLM's
freeze_gc_heap during startup) still run.
"""

import os

if os.environ.get("UNIFIED_KV_ROLE") == "consumer" and os.environ.get("UKV_GC_AB") == "1":
    import gc
    import sys
    import threading
    import time

    _NO_FULL = os.environ.get("UKV_GC_NO_FULL") == "1"
    if _NO_FULL:
        t0, t1, _ = gc.get_threshold()
        gc.set_threshold(t0, t1, 1_000_000_000)

    _events = []
    _start = {}

    def _cb(phase, info):
        if info.get("generation") != 2:
            return
        tid = threading.get_ident()
        if phase == "start":
            _start[tid] = time.perf_counter_ns()
            return
        t = _start.pop(tid, None)
        if t is not None:
            _events.append((time.time(), (time.perf_counter_ns() - t) / 1e6,
                            tid == threading.main_thread().ident))

    gc.callbacks.append(_cb)

    def _comm():
        try:
            with open("/proc/self/comm") as f:
                return f.read().strip()
        except OSError:
            return "?"

    def _rss_mb():
        try:
            with open("/proc/self/statm") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
        except OSError:
            return -1.0

    def _reporter():
        global _events
        print(f"ukv-gc-ab active pid={os.getpid()} comm={_comm()} "
              f"no_full={_NO_FULL} threshold={gc.get_threshold()}",
              file=sys.stderr, flush=True)
        while True:
            time.sleep(30)
            ev, _events = _events, []
            st = gc.get_stats()
            print(f"ukv-gc-stats pid={os.getpid()} comm={_comm()} wall={time.time():.1f} "
                  f"rss_mb={_rss_mb():.0f} collections={[s['collections'] for s in st]} "
                  f"gen2_events={[(round(w, 2), round(ms, 1), m) for w, ms, m in ev]}",
                  file=sys.stderr, flush=True)

    threading.Thread(target=_reporter, name="ukv-gc-ab", daemon=True).start()
