"""Diagnostics only: where does a long D step go (engine core and workers).

Active when UKV_DSTEP=1 in the decode engine's processes (recognised by
VLLM_NIXL_SIDE_CHANNEL_PORT=5659, set by start_3m.sh for D in every mode).
DIAG_SITE_CHAIN: colon-separated sitecustomize.py paths executed first.
Every process appends JSON lines to $UKV_DIAG_OUT/<kind>_<host>_<pid>.jsonl.

EngineCore, kind "loop" (one line per busy-loop iteration that did work):
  t       wall start of the iteration (input queue drain)
  in_s    time draining the input queue; step_s  time in the engine step
  seg     {label: [inclusive seconds, calls]} for sched, update, wait
          (FutureWrapper.result), rpc.<method> (collective_rpc), aborts,
          flush (eager peer-fetch install flush), post, grammar,
          client.<type>, conn.<connector method>
  tok / nreq  tokens / requests scheduled in this iteration (0 if none)
  stacks  only if the iteration lasted >= UKV_DSTEP_LONG_S (0.12):
          [[samples, collapsed main-thread stack], ...] sampled every
          UKV_DSTEP_SAMPLE_S (0.005) once past UKV_DSTEP_AFTER_S (0.06)
  late    sampler wake-ups delayed > 20 ms (main thread holding the GIL)
Workers, kind "rpc" (one line per RPC served by WorkerProc.worker_busy_loop):
  t / m   wall start of the call / method name
  idle_s  time blocked in the broadcast-queue dequeue before the call
  call_s  time inside the method; out_s  time handing the output back
  gpu_ms  CUDA-event span of execute_model (filled in later, no sync)
  pp_s    time in AsyncIntermediateTensors.wait_for_comm
  seg / stacks / late  as above (worker-side connector methods)
Wrappers never raise.
"""

import os
import runpy

for _path in filter(None, os.environ.get('DIAG_SITE_CHAIN', '').split(':')):
    runpy.run_path(_path)

# UKV_NO_FILELOCK_AUDIT=1 (D only): import filelock without its Python audit
# hook, which otherwise runs on every audited event (builtins.id included).
if os.environ.get('UKV_NO_FILELOCK_AUDIT') == '1' and os.environ.get('VLLM_NIXL_SIDE_CHANNEL_PORT') == '5659':
    import sys as _sys
    _add_hook = _sys.addaudithook
    _sys.addaudithook = lambda hook: None
    try:
        import filelock._api  # noqa: F401
    except Exception:
        pass
    finally:
        _sys.addaudithook = _add_hook

if os.environ.get('UKV_DSTEP') == '1' and os.environ.get('VLLM_NIXL_SIDE_CHANNEL_PORT') == '5659':
    import collections
    import importlib.abc
    import importlib.util
    import json
    import socket
    import sys
    import threading
    import time

    _OUT = os.environ.get('UKV_DIAG_OUT', '/tmp/ukv_diag')
    _HOST = socket.gethostname().split('.')[0]
    _LONG_S = float(os.environ.get('UKV_DSTEP_LONG_S', '0.12'))
    _AFTER_S = float(os.environ.get('UKV_DSTEP_AFTER_S', '0.06'))
    _SAMPLE_S = float(os.environ.get('UKV_DSTEP_SAMPLE_S', '0.005'))
    _DEPTH = 40
    _buffers = collections.defaultdict(list)
    _lock = threading.Lock()

    def _write(kind, lines):
        os.makedirs(_OUT, exist_ok=True)
        with open(os.path.join(_OUT, f'{kind}_{_HOST}_{os.getpid()}.jsonl'), 'a') as sink:
            sink.write('\n'.join(lines) + '\n')

    def _emit(kind, record):
        try:
            with _lock:
                buffer = _buffers[kind]
                buffer.append(json.dumps(record, separators=(',', ':')))
                if len(buffer) >= 200:
                    _write(kind, buffer)
                    buffer.clear()
        except Exception:
            pass

    # One open region per process (main thread only): the stack sampler
    # attaches samples to it.
    _region = {'cur': None}
    _main_tid = threading.main_thread().ident

    def _open(record):
        record['_t0'] = time.perf_counter()
        record['seg'] = {}
        record['_stacks'] = collections.Counter()
        record['late'] = 0
        _region['cur'] = record

    def _close():
        record = _region['cur']
        _region['cur'] = None
        if record is None:
            return None, 0.0
        duration = time.perf_counter() - record.pop('_t0')
        stacks = record.pop('_stacks')
        if duration >= _LONG_S and stacks:
            record['stacks'] = [[n, s] for s, n in stacks.most_common(8)]
        record['seg'] = {k: [round(v[0], 5), v[1]] for k, v in record['seg'].items()}
        return record, duration

    def _acc(label, seconds):
        record = _region['cur']
        if record is not None:
            slot = record['seg'].setdefault(label, [0.0, 0])
            slot[0] += seconds
            slot[1] += 1

    def _short(filename):
        index = filename.rfind('/vllm/')
        return filename[index + 1:] if index >= 0 else filename.rsplit('/', 2)[-1]

    def _sampler():
        last = time.perf_counter()
        while True:
            time.sleep(_SAMPLE_S)
            try:
                now = time.perf_counter()
                record = _region['cur']
                if record is None:
                    last = now
                    continue
                if now - last > 0.02:
                    record['late'] = record.get('late', 0) + 1
                last = now
                if now - record.get('_t0', now) < _AFTER_S:
                    continue
                frame = sys._current_frames().get(_main_tid)
                parts = []
                while frame is not None and len(parts) < _DEPTH:
                    code = frame.f_code
                    parts.append(f'{_short(code.co_filename)}:{code.co_name}:{frame.f_lineno}')
                    frame = frame.f_back
                stacks = record.get('_stacks')
                if stacks is not None:
                    stacks[';'.join(reversed(parts))] += 1
            except Exception:
                pass

    threading.Thread(target=_sampler, name='ukv-dstep-sampler', daemon=True).start()

    def _timed(cls, name, label=None, label_fn=None):
        orig = cls.__dict__.get(name)
        if orig is None or not callable(orig) or getattr(orig, '_dstep', False):
            return

        def wrapper(self, *args, **kwargs):
            start = time.perf_counter()
            try:
                return orig(self, *args, **kwargs)
            finally:
                try:
                    _acc(label_fn(args, kwargs) if label_fn else label, time.perf_counter() - start)
                except Exception:
                    pass

        wrapper._dstep = True
        wrapper.__name__ = getattr(orig, '__name__', name)
        wrapper.__qualname__ = getattr(orig, '__qualname__', name)
        wrapper.__doc__ = getattr(orig, '__doc__', None)
        setattr(cls, name, wrapper)

    # ---------------- EngineCore ----------------
    def _patch_core(module):
        core = module.EngineCore
        proc = module.EngineCoreProc
        orig_input = proc._process_input_queue
        orig_step = proc._process_engine_step

        def _process_input_queue(self):
            if _region['cur'] is None:
                _open({'t': round(time.time(), 4), 'kind': 'loop'})
            start = time.perf_counter()
            try:
                return orig_input(self)
            finally:
                record = _region['cur']
                if record is not None:
                    record['in_s'] = round(time.perf_counter() - start, 5)

        def _process_engine_step(self):
            if _region['cur'] is None:
                _open({'t': round(time.time(), 4), 'kind': 'loop'})
            start = time.perf_counter()
            executed = None
            try:
                executed = orig_step(self)
                return executed
            finally:
                try:
                    record = _region['cur']
                    if record is not None:
                        record['step_s'] = round(time.perf_counter() - start, 5)
                        record['ex'] = bool(executed)
                    record, duration = _close()
                    if record is not None and (record.get('tok') or record['seg'].get('wait')
                                               or duration >= _LONG_S):
                        record.pop('kind', None)
                        record['dur_s'] = round(duration, 5)
                        _emit('loop', record)
                except Exception:
                    pass

        proc._process_input_queue = _process_input_queue
        proc._process_engine_step = _process_engine_step
        for name, label in (('_process_aborts_queue', 'aborts'),
                            ('_flush_pending_peer_fetch_installs', 'flush'),
                            ('post_step', 'post')):
            _timed(core, name, label)
        _timed(proc, '_handle_client_request',
               label_fn=lambda a, k: f'client.{getattr(a[0], "name", a[0])}' if a else 'client')

    def _patch_scheduler(module):
        cls = module.Scheduler
        orig_schedule = cls.schedule

        def schedule(self, *args, **kwargs):
            start = time.perf_counter()
            output = orig_schedule(self, *args, **kwargs)
            try:
                _acc('sched', time.perf_counter() - start)
                record = _region['cur']
                tokens = output.total_num_scheduled_tokens
                if record is not None and tokens:
                    record['tok'] = record.get('tok', 0) + tokens
                    record['nreq'] = len(output.num_scheduled_tokens)
                    record['run'] = len(self.running)
                    record['wait_q'] = len(self.waiting)
            except Exception:
                pass
            return output

        cls.schedule = schedule
        _timed(cls, 'update_from_output', 'update')
        _timed(cls, 'get_grammar_bitmask', 'grammar')
        for name in ('_update_from_kv_xfer_finished', '_free_request', 'finish_requests',
                     '_try_promote_blocked_waiting_request'):
            _timed(cls, name, f'sched.{name}')

    def _patch_executor(module):
        def label(args, kwargs):
            method = args[0] if args else kwargs.get('method')
            return f'rpc.{method}' if isinstance(method, str) else 'rpc.<fn>'

        _timed(module.MultiprocExecutor, 'collective_rpc', label_fn=label)
        _timed(module.FutureWrapper, 'result', 'wait')
        module.WorkerProc.worker_busy_loop = _worker_busy_loop

    # ---------------- workers ----------------
    _pending = collections.deque()

    def _flush_gpu(force=False):
        while _pending:
            record, ev_start, ev_end = _pending[0]
            try:
                if not force and not ev_end.query():
                    break
                record['gpu_ms'] = round(ev_start.elapsed_time(ev_end), 2)
            except Exception:
                record['gpu_ms'] = None
            _pending.popleft()
            _emit('rpc', record)

    # UKV_WAIT_KERNEL_TIMING=1: drain the in-graph peer-fetch wait ring every
    # _WAIT_EVERY execute_model calls into wait_<host>_<pid>.bin (raw
    # UkvWaitTimingRecord, see vllm/v1/unified_kv/wait_timing.py) and log
    # (host time_ns, newest end_ns) pairs to waitsync_*.jsonl for alignment.
    _WAIT_EVERY = int(os.environ.get('UKV_DSTEP_WAIT_EVERY', '2000'))
    _wait = {'timing': None, 'cursor': 0, 'calls': 0, 'failed': False}

    def _drain_wait_ring():
        if _wait['failed']:
            return
        try:
            if _wait['timing'] is None:
                import torch
                from vllm.v1.unified_kv import wait_timing
                _wait['timing'] = wait_timing.start(torch.cuda.current_device())
                if _wait['timing'] is None:
                    _wait['failed'] = True
                    return
                _wait['cursor'] = _wait['timing'].cursor()
                return
            timing = _wait['timing']
            end = timing.cursor()
            records, lost = timing.read(_wait['cursor'], end)
            _wait['cursor'] = end
            now_ns = time.time_ns()
            with open(os.path.join(_OUT, f'wait_{_HOST}_{os.getpid()}.bin'), 'ab') as sink:
                sink.write(records.tobytes())
            _emit('waitsync', {'t': round(now_ns / 1e9, 4), 'host_ns': now_ns,
                               'end_ns': int(records['end_ns'].max()) if records.size else None,
                               'records': int(records.size), 'lost': int(lost), 'cursor': int(end)})
        except Exception as error:
            _wait['failed'] = True
            _emit('waitsync', {'t': round(time.time(), 4), 'error': repr(error)})

    def _worker_busy_loop(self):
        import cloudpickle
        import torch
        from functools import partial
        assert self.rpc_broadcast_mq is not None
        wait_enabled = os.environ.get('UKV_WAIT_KERNEL_TIMING') == '1'
        while True:
            idle_start = time.perf_counter()
            method, args, kwargs, output_rank = self.rpc_broadcast_mq.dequeue(indefinite=True)
            record = ev_start = name = None
            try:
                _flush_gpu()
                name = method if isinstance(method, str) else '<fn>'
                record = {'t': round(time.time(), 4), 'm': name,
                          'idle_s': round(time.perf_counter() - idle_start, 5), 'pp_s': 0.0}
                if name == 'execute_model':
                    record['tok'] = getattr(args[0], 'total_num_scheduled_tokens', None) if args else None
                    ev_start = torch.cuda.Event(enable_timing=True)
                    ev_start.record()
                _open(record)
            except Exception:
                record = None
            call_start = time.perf_counter()
            try:
                if isinstance(method, str):
                    func = getattr(self.worker, method)
                elif isinstance(method, bytes):
                    func = partial(cloudpickle.loads(method), self.worker)
                output = func(*args, **kwargs)
                call_end = time.perf_counter()
                if output_rank is None or self.rank == output_rank:
                    self.handle_output(output)
            except Exception as e:
                call_end = time.perf_counter()
                if hasattr(e, 'add_note'):
                    import traceback
                    e.add_note(traceback.format_exc())
                _module_logger().exception('WorkerProc hit an exception.')
                if output_rank is None or self.rank == output_rank:
                    self.handle_output(e)
            try:
                closed, _ = _close()
                if record is not None and closed is not None:
                    closed.pop('kind', None)
                    closed['call_s'] = round(call_end - call_start, 5)
                    closed['out_s'] = round(time.perf_counter() - call_end, 5)
                    if ev_start is not None:
                        ev_end = torch.cuda.Event(enable_timing=True)
                        ev_end.record()
                        _pending.append((closed, ev_start, ev_end))
                    else:
                        _emit('rpc', closed)
            except Exception:
                pass
            if wait_enabled and name == 'execute_model':
                _wait['calls'] += 1
                if _wait['calls'] % _WAIT_EVERY == 0:
                    _drain_wait_ring()

    def _module_logger():
        from vllm.logger import init_logger
        return init_logger('vllm.v1.executor.multiproc_executor')

    def _patch_gpu_worker(module):
        wait_cls = module.AsyncIntermediateTensors
        orig_wait = wait_cls.wait_for_comm

        def wait_for_comm(self):
            start = time.perf_counter()
            try:
                return orig_wait(self)
            finally:
                try:
                    record = _region['cur']
                    if record is not None:
                        record['pp_s'] = round(record.get('pp_s', 0.0) + time.perf_counter() - start, 5)
                except Exception:
                    pass

        wait_cls.wait_for_comm = wait_for_comm

    def _patch_connector(module):
        for cls_name in ('NixlBaseConnector', 'NixlPullConnector', 'NixlPushConnector'):
            cls = getattr(module, cls_name, None)
            if cls is None:
                continue
            for name, value in list(cls.__dict__.items()):
                if name.startswith('__') or not callable(value) or isinstance(value, (staticmethod, classmethod)):
                    continue
                _timed(cls, name, f'conn.{name}')

    def _patch_writeback(module):
        # Split the staging-partition retire barrier into its two waits:
        # retire.inputs = the host copy thread still reading the task's inputs,
        # retire.gpu = the GPU copy stream still running (the original call).
        cls = module.NativeCopyWorker
        orig_retire = cls.retire

        def retire(self, task, timeout_s=30.0):
            start = time.perf_counter()
            try:
                if not task.terminal_consumed:
                    self._native.wait_native(task.ticket, phase='inputs_retired', timeout_s=timeout_s)
            except Exception:
                pass
            mid = time.perf_counter()
            try:
                return orig_retire(self, task, timeout_s=timeout_s)
            finally:
                try:
                    _acc('retire.inputs', mid - start)
                    _acc('retire.gpu', time.perf_counter() - mid)
                except Exception:
                    pass

        cls.retire = retire

    def _patch_pull_worker(module):
        cls = module.NixlPullConnectorWorker
        _timed(cls, '_read_static_warm_blocks', 'warm.first_post')
        _timed(cls, '_post_warm_piece', 'warm.piece_post')

    _TARGETS = {
        'vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker': _patch_pull_worker,
        'vllm.v1.unified_kv.writeback_worker': _patch_writeback,
        'vllm.v1.engine.core': _patch_core,
        'vllm.v1.core.sched.scheduler': _patch_scheduler,
        'vllm.v1.executor.multiproc_executor': _patch_executor,
        'vllm.v1.worker.gpu_worker': _patch_gpu_worker,
        'vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector': _patch_connector,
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
                    sys.stderr.write(f'[ukv-dstep] patch {_name} failed: {exc!r}\n')

            spec.loader.exec_module = patched_exec
            return spec

    sys.meta_path.insert(0, _PatchFinder())

    import atexit

    def _final_flush():
        try:
            _flush_gpu(force=True)
        except Exception:
            pass
        try:
            with _lock:
                for kind, buffer in _buffers.items():
                    if buffer:
                        _write(kind, buffer)
                        buffer.clear()
        except Exception:
            pass

    atexit.register(_final_flush)

    def _periodic_flush():
        while True:
            time.sleep(10)
            try:
                with _lock:
                    for kind, buffer in _buffers.items():
                        if buffer:
                            _write(kind, buffer)
                            buffer.clear()
            except Exception:
                pass

    threading.Thread(target=_periodic_flush, name='ukv-dstep-flush', daemon=True).start()
