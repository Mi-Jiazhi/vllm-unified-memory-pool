"""Decode-worker stall diagnostics, v2 (UKV_STALL_DIAG=1, consumer role only).

Per decode step on the worker main thread, records host-side phase times
(RPC gaps, shared-memory dequeue, step-start admission drain, input-prep
event sync, the four pre-forward functions, the deferred-writeback retire,
the forward call, sampling) plus Python GC pauses. A 1 ms sampler thread
records stretches where the main thread stayed in the same frame at the same
bytecode for >= 2 ms (blocked in a native call) and late wake-ups (someone
held the GIL / CPU). Every 1000 steps a summary and the slowest steps' full
field vectors go to stderr with the prefix "ukv-stall-diag".

v1 self-deadlocked: the sampler held a threading.Lock while allocating, a GC
fired on that thread and the GC callback took the same lock. v2 uses no locks;
all cross-thread updates are single GIL-atomic operations (list.append,
reference swap), so a GC callback can run anywhere.
"""

import os
import sys

if (os.environ.get("UKV_STALL_DIAG") == "1"
        and os.environ.get("UNIFIED_KV_ROLE") == "consumer"):
    import collections
    import functools
    import gc
    import importlib.abc
    import importlib.util
    import threading
    import time
    from contextlib import contextmanager

    _pc = time.perf_counter_ns
    _MAIN = threading.main_thread().ident
    _REPORT_EVERY = 1000
    _STUCK_NS = 2_000_000
    _LATE_NS = 3_000_000
    _DUMP_SLOWEST = 12

    _INNER = ("drain", "sync_prep", "update_states", "retire_commit",
              "prepare_inputs", "build_attn_md", "prep_writeback", "forward")
    _FIELDS = ("gap_pre_exec", "dequeue", "execute") + _INNER + (
        "exec_other", "gap_pre_sample", "sample", "gc", "host_step")

    class _Diag:
        def __init__(self):
            self.dev = None
            self.cur = collections.defaultdict(int)
            self.steps = []
            self.last_sample_end = None
            self.last_exec_end = None
            self.gc_t0 = {}
            self.gc_events = []
            self.stuck = []
            self.nsteps = 0

        def add(self, key, ns):
            self.cur[key] += ns

        def finish_step(self, now):
            rec = dict(self.cur)
            if self.last_sample_end is not None:
                rec["host_step"] = now - self.last_sample_end
            rec["exec_other"] = rec.get("execute", 0) - sum(
                rec.get(f, 0) for f in _INNER)
            rec["wall"] = time.time()
            self.steps.append(rec)
            self.cur = collections.defaultdict(int)
            self.last_sample_end = now
            self.nsteps += 1
            if self.nsteps % _REPORT_EVERY == 0:
                self.report()

        def report(self):
            steps, self.steps = self.steps, []
            gce, self.gc_events = self.gc_events, []
            stuck, self.stuck = self.stuck, []
            n = len(steps)
            out = [f"ukv-stall-diag dev={self.dev} pid={os.getpid()} "
                   f"steps={self.nsteps} window={n} "
                   f"wall={steps[0]['wall']:.3f}..{steps[-1]['wall']:.3f}"]
            meds = {}
            for f in _FIELDS:
                v = sorted(s.get(f, 0) / 1e6 for s in steps)
                meds[f] = v[n // 2]
                over2 = sum(1 for x in v if x >= 2.0)
                out.append(
                    f"  {f:15s} mean={sum(v)/n:8.3f} p50={v[n//2]:7.3f} "
                    f"p90={v[9*n//10]:7.3f} p99={v[99*n//100]:8.3f} "
                    f"max={v[-1]:9.3f} n>=2ms={over2}")
            med = meds["host_step"]
            slow = [s for s in steps if s.get("host_step", 0) / 1e6 >= med + 2]
            excess = collections.Counter()
            for s in slow:
                for f in _FIELDS:
                    if f == "host_step":
                        continue
                    x = s.get(f, 0) / 1e6 - meds[f]
                    if x > 0:
                        excess[f] += x
            out.append(f"  slow steps (host_step >= median+2ms): {len(slow)}/{n}"
                       f" median_host_step={med:.3f}ms; summed excess ms: "
                       + ", ".join(f"{f}={x:.1f}" for f, x in excess.most_common(8)))
            short = {"gap_pre_exec": "gap", "dequeue": "deq", "execute": "exec",
                     "drain": "drain", "sync_prep": "sync", "update_states": "upd",
                     "retire_commit": "ret", "prepare_inputs": "prep",
                     "build_attn_md": "attn", "prep_writeback": "pwb",
                     "forward": "fwd", "exec_other": "oth",
                     "gap_pre_sample": "gps", "sample": "smp", "gc": "gc",
                     "host_step": "step"}
            for s in sorted(steps, key=lambda s: -s.get("host_step", 0))[:_DUMP_SLOWEST]:
                out.append("  slowest wall=%.3f " % s["wall"] + " ".join(
                    f"{short[f]}={s.get(f, 0)/1e6:.2f}" for f in _FIELDS))
            by_gen = collections.defaultdict(list)
            for gen, ns, main in gce:
                by_gen[(gen, main)].append(ns / 1e6)
            for (gen, main), v in sorted(by_gen.items()):
                v.sort()
                out.append(f"  gc gen={gen} main_thread={main} n={len(v)} "
                           f"sum={sum(v):.1f}ms p50={v[len(v)//2]:.3f} max={v[-1]:.3f}")
            agg = collections.defaultdict(lambda: [0, 0, 0])
            for kind, loc, ns in stuck:
                a = agg[(kind, loc)]
                a[0] += ns
                a[1] += 1
                a[2] = max(a[2], ns)
            for (kind, loc), (ns, c, mx) in sorted(
                    agg.items(), key=lambda kv: -kv[1][0])[:10]:
                out.append(f"  {kind:6s} {ns/1e6:8.1f}ms n={c:5d} max={mx/1e6:7.2f}ms {loc}")
            print("\n".join(out), file=sys.stderr, flush=True)

    D = _Diag()

    def _on_main():
        return threading.get_ident() == _MAIN

    def _timed(fn, key):
        @functools.wraps(fn)
        def w(*a, **k):
            if not _on_main():
                return fn(*a, **k)
            t0 = _pc()
            try:
                return fn(*a, **k)
            finally:
                D.add(key, _pc() - t0)
        return w

    def _gc_cb(phase, info):
        tid = threading.get_ident()
        if phase == "start":
            D.gc_t0[tid] = (_pc(), info.get("generation"))
            return
        st = D.gc_t0.pop(tid, None)
        if st is None:
            return
        ns = _pc() - st[0]
        on_main = tid == _MAIN
        D.gc_events.append((st[1], ns, on_main))
        if on_main:
            D.add("gc", ns)

    def _frame_loc(f, depth=4):
        parts = []
        while f is not None and len(parts) < depth:
            c = f.f_code
            parts.append(f"{os.path.basename(c.co_filename)}:{f.f_lineno}:{c.co_name}")
            f = f.f_back
        return " < ".join(parts)

    def _sampler():
        # Holding a strong reference to the last frame rules out address
        # reuse: "same object, same bytecode offset" really is one call.
        last_f = None
        last_lasti = -1
        since = 0
        loc = None
        prev = _pc()
        while True:
            time.sleep(0.001)
            now = _pc()
            late, prev = now - prev, now
            f = sys._current_frames().get(_MAIN)
            if f is None:
                last_f = None
                continue
            if late >= _LATE_NS:
                D.stuck.append(("late", _frame_loc(f, 3), late))
            if f is last_f and f.f_lasti == last_lasti:
                continue
            if last_f is not None and now - since >= _STUCK_NS:
                D.stuck.append(("block", loc, now - since))
            last_f, last_lasti, since, loc = f, f.f_lasti, now, _frame_loc(f)

    _started = []

    def _patch_runner(m):
        R = m.GPUModelRunner
        orig_exec = R.execute_model
        orig_sample = R.sample_tokens

        @functools.wraps(orig_exec)
        def execute_model(self, *a, **k):
            if not _on_main():
                return orig_exec(self, *a, **k)
            t0 = _pc()
            if not _started:
                _started.append(1)
                D.dev = getattr(self.device, "index", self.device)
                gc.callbacks.append(_gc_cb)
                threading.Thread(target=_sampler, name="ukv-stall-diag",
                                 daemon=True).start()
                print(f"ukv-stall-diag v2 active dev={D.dev} pid={os.getpid()} "
                      f"UKV_INJECT_PREP_SPIN_MS="
                      f"{os.environ.get('UKV_INJECT_PREP_SPIN_MS')!r}",
                      file=sys.stderr, flush=True)
            if D.last_sample_end is not None:
                D.add("gap_pre_exec", t0 - D.last_sample_end)
            try:
                return orig_exec(self, *a, **k)
            finally:
                D.last_exec_end = _pc()
                D.add("execute", D.last_exec_end - t0)

        @functools.wraps(orig_sample)
        def sample_tokens(self, *a, **k):
            if not _on_main():
                return orig_sample(self, *a, **k)
            t0 = _pc()
            if D.last_exec_end is not None:
                D.add("gap_pre_sample", t0 - D.last_exec_end)
            try:
                return orig_sample(self, *a, **k)
            finally:
                now = _pc()
                D.add("sample", now - t0)
                D.finish_step(now)

        @contextmanager
        def synchronize_input_prep(self):
            if self.prepare_inputs_event is None:
                yield
                return
            t0 = _pc()
            self.prepare_inputs_event.synchronize()
            if _on_main():
                D.add("sync_prep", _pc() - t0)
            try:
                yield
            finally:
                self.prepare_inputs_event.record()

        R.execute_model = execute_model
        R.sample_tokens = sample_tokens
        R.synchronize_input_prep = synchronize_input_prep
        R._drain_unified_kv_admission = _timed(R._drain_unified_kv_admission, "drain")
        R._update_states = _timed(R._update_states, "update_states")
        R._prepare_inputs = _timed(R._prepare_inputs, "prepare_inputs")
        R._build_attention_metadata = _timed(R._build_attention_metadata,
                                             "build_attn_md")
        R._retire_writebacks_before_commit = _timed(
            R._retire_writebacks_before_commit, "retire_commit")
        R._model_forward = _timed(R._model_forward, "forward")

    def _patch_placement(m):
        m.prepare_unified_kv_writeback_step = _timed(
            m.prepare_unified_kv_writeback_step, "prep_writeback")

    def _patch_shm(m):
        m.MessageQueue.dequeue = _timed(m.MessageQueue.dequeue, "dequeue")

    _PATCHES = {
        "vllm.v1.worker.gpu_model_runner": _patch_runner,
        "vllm.v1.unified_kv.worker_placement": _patch_placement,
        "vllm.distributed.device_communicators.shm_broadcast": _patch_shm,
    }

    class _Hook(importlib.abc.MetaPathFinder):
        _busy = set()

        def find_spec(self, name, path, target=None):
            patch = _PATCHES.get(name)
            if patch is None or name in self._busy:
                return None
            self._busy.add(name)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                self._busy.discard(name)
            if spec is None or spec.loader is None:
                return spec
            exec_module = spec.loader.exec_module

            def exec_and_patch(module):
                exec_module(module)
                patch(module)
                print(f"ukv-stall-diag patched {name} pid={os.getpid()}",
                      file=sys.stderr, flush=True)

            spec.loader.exec_module = exec_and_patch
            return spec

    sys.meta_path.insert(0, _Hook())
