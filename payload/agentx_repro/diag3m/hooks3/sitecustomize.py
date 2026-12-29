"""Diagnostics only: per-step timing on P (where does a P step's time go).

Active when UKV_DIAG_PREFILL=1; every process appends JSON lines to
$UKV_DIAG_OUT/<kind>_<host>_<pid>.jsonl, buffered. Wrappers never raise.

EngineCore, kind "step" (one line per Scheduler.schedule call that scheduled work):
  t        wall time schedule() started      sched_s  time inside schedule()
  tok/nreq/new  scheduled tokens / requests / newly admitted requests
  wait/run      waiting and running queue lengths after scheduling
  rtt_s    schedule() -> update_from_output() of the same output (pipeline round trip)
  upd_s    time inside update_from_output()
Workers, kind "exec" (one line per execute_model call with tokens):
  t / cpu_s     wall start / CPU time inside execute_model
  gpu_ms        span between CUDA events recorded at entry and exit (no sync)
  idle_s        time since the previous execute_model/sample_tokens returned
  samp_s        CPU time of the following sample_tokens
  pp_wait_s     CPU time in AsyncIntermediateTensors.wait_for_comm
  tok           scheduled tokens; conn  {connector.method: [seconds, calls]}
"""

import os

if os.environ.get('UKV_DIAG_PREFILL') == '1':
    import collections
    import importlib.abc
    import importlib.util
    import json
    import socket
    import sys
    import threading
    import time

    _OUT = os.environ.get('UKV_DIAG_OUT', '/tmp/ukv_diag')
    _HOST = socket.gethostname().split('.')[0] + '_' + os.environ.get('VLLM_HOST_IP', '')
    _buffers = collections.defaultdict(list)
    _lock = threading.Lock()

    def _emit(kind, record):
        try:
            with _lock:
                buffer = _buffers[kind]
                buffer.append(json.dumps(record))
                if len(buffer) >= 50:
                    os.makedirs(_OUT, exist_ok=True)
                    with open(os.path.join(_OUT, f'{kind}_{_HOST}_{os.getpid()}.jsonl'), 'a') as sink:
                        sink.write('\n'.join(buffer) + '\n')
                    buffer.clear()
        except Exception:
            pass

    # ---------------- EngineCore ----------------
    _inflight = {}

    def _patch_scheduler(module):
        cls = module.Scheduler
        orig_schedule = cls.schedule
        orig_update = cls.update_from_output

        def schedule(self, *args, **kwargs):
            t = time.time()
            start = time.perf_counter()
            output = orig_schedule(self, *args, **kwargs)
            try:
                tokens = sum(output.num_scheduled_tokens.values())
                if tokens:
                    _inflight[id(output)] = (time.perf_counter(), {
                        't': round(t, 4), 'sched_s': round(time.perf_counter() - start, 5), 'tok': tokens,
                        'nreq': len(output.num_scheduled_tokens), 'new': len(output.scheduled_new_reqs),
                        'wait': len(self.waiting) + len(getattr(self, 'skipped_waiting', ()) or ()),
                        'run': len(self.running)})
            except Exception:
                pass
            return output

        def update_from_output(self, scheduler_output, *args, **kwargs):
            start = time.perf_counter()
            try:
                return orig_update(self, scheduler_output, *args, **kwargs)
            finally:
                try:
                    entry = _inflight.pop(id(scheduler_output), None)
                    if entry is not None:
                        sent, record = entry
                        record['rtt_s'] = round(start - sent, 4)
                        record['upd_s'] = round(time.perf_counter() - start, 5)
                        _emit('step', record)
                except Exception:
                    pass

        cls.schedule = schedule
        cls.update_from_output = update_from_output

    # ---------------- workers ----------------
    _tls = threading.local()
    _state = {'last_return': None, 'pending': collections.deque(), 'current': None}

    def _acc(key, seconds):
        current = _state['current']
        if current is not None:
            slot = current['conn'].setdefault(key, [0.0, 0])
            slot[0] += seconds
            slot[1] += 1

    def _timed_method(cls, name, label):
        orig = cls.__dict__.get(name)
        if orig is None:
            return

        def wrapper(self, *args, **kwargs):
            start = time.perf_counter()
            try:
                return orig(self, *args, **kwargs)
            finally:
                try:
                    _acc(label, time.perf_counter() - start)
                except Exception:
                    pass

        setattr(cls, name, wrapper)

    def _flush_pending(force=False):
        pending = _state['pending']
        while pending:
            record, ev_start, ev_end = pending[0]
            try:
                if not force and not ev_end.query():
                    break
                record['gpu_ms'] = round(ev_start.elapsed_time(ev_end), 2)
            except Exception:
                record['gpu_ms'] = None
            pending.popleft()
            _emit('exec', record)

    def _patch_gpu_worker(module):
        import torch
        cls = module.Worker
        orig_exec = cls.execute_model
        orig_sample = cls.sample_tokens
        wait_cls = module.AsyncIntermediateTensors
        orig_wait = wait_cls.wait_for_comm

        def execute_model(self, scheduler_output, *args, **kwargs):
            t = time.time()
            start = time.perf_counter()
            record = None
            try:
                _flush_pending()
                tokens = getattr(scheduler_output, 'total_num_scheduled_tokens', 0)
                if tokens:
                    last = _state['last_return']
                    record = {'t': round(t, 4), 'tok': tokens, 'conn': {}, 'pp_wait_s': 0.0,
                              'idle_s': round(start - last, 4) if last else None}
                    ev_start = torch.cuda.Event(enable_timing=True)
                    ev_start.record()
                    _state['current'] = record
            except Exception:
                record = None
            try:
                return orig_exec(self, scheduler_output, *args, **kwargs)
            finally:
                try:
                    end = time.perf_counter()
                    _state['last_return'] = end
                    if record is not None:
                        ev_end = torch.cuda.Event(enable_timing=True)
                        ev_end.record()
                        record['cpu_s'] = round(end - start, 4)
                        _state['pending'].append((record, ev_start, ev_end))
                        _state['last_record'] = record
                    _state['current'] = None
                except Exception:
                    pass

        def sample_tokens(self, *args, **kwargs):
            start = time.perf_counter()
            try:
                return orig_sample(self, *args, **kwargs)
            finally:
                try:
                    end = time.perf_counter()
                    _state['last_return'] = end
                    record = _state.get('last_record')
                    if record is not None and 'samp_s' not in record:
                        record['samp_s'] = round(end - start, 4)
                except Exception:
                    pass

        def wait_for_comm(self):
            start = time.perf_counter()
            try:
                return orig_wait(self)
            finally:
                try:
                    current = _state['current']
                    if current is not None:
                        current['pp_wait_s'] = round(current['pp_wait_s'] + time.perf_counter() - start, 5)
                except Exception:
                    pass

        cls.execute_model = execute_model
        cls.sample_tokens = sample_tokens
        wait_cls.wait_for_comm = wait_for_comm

    def _patch_nixl(module):
        for cls_name in ('NixlBaseConnector', 'NixlPullConnector'):
            cls = getattr(module, cls_name, None)
            if cls is None:
                continue
            for name in ('start_load_kv', 'wait_for_layer_load', 'save_kv_layer', 'wait_for_save', 'get_finished'):
                _timed_method(cls, name, f'nixl.{name}')

    def _patch_store(module):
        cls = module.MooncakeStoreConnector
        for name in ('start_load_kv', 'wait_for_layer_load', 'save_kv_layer', 'wait_for_save', 'get_finished'):
            _timed_method(cls, name, f'store.{name}')

    _TARGETS = {
        'vllm.v1.core.sched.scheduler': _patch_scheduler,
        'vllm.v1.worker.gpu_worker': _patch_gpu_worker,
        'vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector': _patch_nixl,
        'vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.connector': _patch_store,
    }

    class _PatchFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in _TARGETS:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            exec_module = spec.loader.exec_module

            def patched_exec(module, _exec=exec_module, _name=name):
                _exec(module)
                try:
                    _TARGETS[_name](module)
                except Exception as exc:
                    sys.stderr.write(f'[ukv-diag] patch {_name} failed: {exc!r}\n')

            spec.loader.exec_module = patched_exec
            return spec

    sys.meta_path.insert(0, _PatchFinder())

    import atexit

    def _final_flush():
        try:
            _flush_pending(force=True)
        except Exception:
            pass
        try:
            with _lock:
                os.makedirs(_OUT, exist_ok=True)
                for kind, buffer in _buffers.items():
                    if buffer:
                        with open(os.path.join(_OUT, f'{kind}_{_HOST}_{os.getpid()}.jsonl'), 'a') as sink:
                            sink.write('\n'.join(buffer) + '\n')
                        buffer.clear()
        except Exception:
            pass

    atexit.register(_final_flush)
