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
EngineCore, kind "census" (every UKV_CENSUS_S seconds, default 5): physical KV
blocks by holder. Each block (keyed by its pool and id) counts once, for the
first holder in this order: running, loading (WAITING_FOR_REMOTE_KVS, recv not
done), loaded_unpromoted (recv done), loaded_waiting (WAITING / PREEMPTED with
computed tokens), finished_handoff (finished, still holds a non-bundled group),
finished_c4a (finished, only bundled C4A blocks left = consumer decoding),
synthetic (table entries of ids unknown to the scheduler: restore / export),
other. pinned = used blocks no table holds (export / checkpoint pins);
free_cached = free blocks still keyed (prefix cache).
Active only in the producer (UNIFIED_KV_ROLE=producer) or when UNIFIED_KV_ROLE
is unset (native P).
"""

import os

if os.environ.get('UKV_DIAG_PREFILL') == '1' and os.environ.get('UNIFIED_KV_ROLE', 'producer') == 'producer':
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
    _CENSUS_S = float(os.environ.get('UKV_CENSUS_S', '5'))
    _census_state = {'last': 0.0}
    _ORDER = ('running', 'loading', 'loaded_unpromoted', 'loaded_waiting', 'finished_handoff',
              'finished_c4a', 'synthetic', 'other')

    def _census(sched):
        start = time.perf_counter()
        coordinator = sched.kv_cache_manager.coordinator
        managers = coordinator.single_type_managers
        main_pool = coordinator.block_pool
        pools = [main_pool] + list(getattr(main_pool, 'namespace_pools', {}).values())
        mgr_pool = [id(m.bundle_allocator.block_pool) if m.bundle_allocator is not None else id(m.block_pool)
                    for m in managers]
        bundled = [m.bundle_allocator is not None for m in managers]
        running = {r.request_id for r in sched.running}
        recv_done = sched.finished_recving_kv_req_ids

        def category(rid):
            request = sched.requests.get(rid)
            if request is None:
                return 'synthetic'
            if rid in running:
                return 'running'
            name = request.status.name
            if name == 'WAITING_FOR_REMOTE_KVS':
                return 'loaded_unpromoted' if rid in recv_done else 'loading'
            if name in ('WAITING', 'PREEMPTED'):
                return 'loaded_waiting' if request.num_computed_tokens > 0 else 'other'
            if request.is_finished():
                for i, manager in enumerate(managers):
                    if not bundled[i] and any(not b.is_null for b in manager.req_to_blocks.get(rid, ())):
                        return 'finished_handoff'
                return 'finished_c4a'
            return 'other'

        rids = set()
        for manager in managers:
            rids.update(manager.req_to_blocks.keys())
        by_cat = {name: [] for name in _ORDER}
        for rid in rids:
            by_cat[category(rid)].append(rid)
        seen = set()
        cats = {}
        for name in _ORDER:
            blocks = reqs = tokens = 0
            for rid in by_cat[name]:
                held = 0
                for i, manager in enumerate(managers):
                    pool_id = mgr_pool[i]
                    for block in manager.req_to_blocks.get(rid, ()):
                        if block.is_null:
                            continue
                        key = (pool_id, block.block_id)
                        if key not in seen:
                            seen.add(key)
                            held += 1
                if held:
                    reqs += 1
                    blocks += held
                    request = sched.requests.get(rid)
                    tokens += request.num_prompt_tokens if request is not None else 0
            cats[name] = [blocks, reqs, tokens]
        pool_stats = []
        for pool in pools:
            free_cached = 0
            queue = pool.free_block_queue
            node = queue.fake_free_list_head.next_free_block
            tail = queue.fake_free_list_tail
            while node is not None and node is not tail:
                if node.block_hash is not None:
                    free_cached += 1
                node = node.next_free_block
            pool_stats.append([getattr(pool, 'namespace_id', None), pool.num_gpu_blocks,
                               pool.get_num_free_blocks(), free_cached])
        total = sum(p[1] for p in pool_stats)
        free = sum(p[2] for p in pool_stats)
        attributed = sum(c[0] for c in cats.values())
        _emit('census', {
            't': round(time.time(), 3), 'usage': round(main_pool.get_usage(), 4), 'total': total, 'free': free,
            'free_cached': sum(p[3] for p in pool_stats), 'pinned': total - free - attributed - len(pools),
            'cats': cats, 'pools': pool_stats,
            'q': {'waiting': len(sched.waiting), 'skipped': len(getattr(sched, 'skipped_waiting', ()) or ()),
                  'running': len(sched.running), 'inflight': len(getattr(sched, '_inflight_prefills', ()) or ())},
            'cost_ms': round(1e3 * (time.perf_counter() - start), 1)})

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
            try:
                now = time.time()
                if _CENSUS_S > 0 and now - _census_state['last'] >= _CENSUS_S:
                    _census_state['last'] = now
                    _census(self)
            except Exception as exc:
                _emit('census_error', {'t': round(time.time(), 3), 'error': repr(exc)})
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
