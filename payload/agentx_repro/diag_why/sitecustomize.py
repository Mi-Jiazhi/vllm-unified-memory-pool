"""Diagnostics only: why P's waiting requests are not scheduled, step by step.

Active when WHY_TRACE=1 in producer processes (UNIFIED_KV_ROLE=producer).
DIAG_SITE_CHAIN: colon-separated sitecustomize.py paths executed first.
Every process appends JSON lines to $UKV_DIAG_OUT/why_<kind>_<host>_<pid>.jsonl.
Wrappers never raise into vLLM.

EngineCore records (step / out / pdw also carry cpu = thread CPU seconds and
vcs / ics = voluntary / involuntary context switches of the main thread):
  rq    request id -> index, arrival time, prompt tokens
  step  one schedule() call: times, token split, budget left for the waiting
        loop, waiting requests reached, allocate_slots attempts, the state of
        every request still queued afterwards, and why the waiting loop ended
  out   update_from_output(): step id, loads learned, time
  pdw   run_post_dispatch_work() that ran queued work: times, items run
  req   per request on handoff: lifecycle times and physical block footprints
Workers record "load" per Mooncake load (as diag3m/hooks2).
"""

import os
import runpy

for _path in filter(None, os.environ.get('DIAG_SITE_CHAIN', '').split(':')):
    runpy.run_path(_path)

if (os.environ.get('WHY_TRACE') == '1'
        and os.environ.get('UNIFIED_KV_ROLE', 'producer') == 'producer'):
    import importlib.abc
    import importlib.util
    import json
    import resource
    import socket
    import sys
    import threading
    import time

    _OUT = os.environ.get('UKV_DIAG_OUT', '/tmp/ukv_diag')
    _HOST = socket.gethostname().split('.')[0]
    _sinks = {}
    _lock = threading.Lock()

    def _emit(kind, record):
        try:
            with _lock:
                sink = _sinks.get(kind)
                if sink is None:
                    os.makedirs(_OUT, exist_ok=True)
                    sink = _sinks[kind] = open(
                        os.path.join(_OUT, f'why_{kind}_{_HOST}_{os.getpid()}.jsonl'), 'a',
                        buffering=1)
                sink.write(json.dumps(record, separators=(',', ':')) + '\n')
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f'[why] emit {kind}: {exc!r}\n')

    def _now():
        return round(time.time(), 4)

    _RUSAGE_THREAD = getattr(resource, 'RUSAGE_THREAD', None)

    def _probe():
        if _RUSAGE_THREAD is None:
            return time.thread_time(), 0, 0
        usage = resource.getrusage(_RUSAGE_THREAD)
        return time.thread_time(), usage.ru_nvcsw, usage.ru_nivcsw

    def _since(probe):
        cpu, vcs, ics = _probe()
        return {'cpu': round(cpu - probe[0], 5), 'vcs': vcs - probe[1],
                'ics': ics - probe[2]}

    def _warn(where, exc):
        sys.stderr.write(f'[why] {where}: {exc!r}\n')

    # ---------------- scheduler side ----------------
    _ids = {}
    _reqs = {}
    _ctx = {'on': False}
    _state = {'last_emit': 0.0, 'quiet': 0, 'sid': 0, 'sids': {}}

    def _idx(rid):
        i = _ids.get(rid)
        if i is None:
            i = _ids[rid] = len(_ids)
        return i

    def _rec(rid):
        r = _reqs.get(rid)
        if r is None:
            r = _reqs[rid] = {'i': _idx(rid), 'rid': rid}
        return r

    def _free(kvm):
        return kvm.block_pool.get_num_free_blocks()

    def _footprint(kvm, rid):
        ids = set()
        per = []
        for manager in kvm.coordinator.single_type_managers:
            count = 0
            for block in manager.req_to_blocks.get(rid) or ():
                if not block.is_null and block.block_id > 0:
                    ids.add(block.block_id)
                    count += 1
            per.append(count)
        return len(ids), per

    def _resv_sum(reserved):
        if isinstance(reserved, dict):
            return int(sum(reserved.values()))
        return int(reserved or 0)

    def _patch_kv_cache_manager(module):
        cls = module.KVCacheManager
        orig = cls.allocate_slots

        def allocate_slots(self, request, num_new_tokens, *args, **kwargs):
            if not _ctx['on']:
                return orig(self, request, num_new_tokens, *args, **kwargs)
            try:
                free0 = _free(self)
                status = request.status.name
            except Exception as exc:  # noqa: BLE001
                _warn('alloc pre', exc)
                return orig(self, request, num_new_tokens, *args, **kwargs)
            result = 'err'
            try:
                out = orig(self, request, num_new_tokens, *args, **kwargs)
                result = 'ok' if out is not None else 'fail'
                return out
            finally:
                try:
                    rid = request.request_id
                    attempt = {
                        'i': _idx(rid), 'st': status, 'res': result, 'new': int(num_new_tokens),
                        'ext': int(kwargs.get('num_external_computed_tokens', 0)),
                        'loc': int(kwargs.get('num_new_computed_tokens', 0)),
                        'async': bool(kwargs.get('delay_cache_blocks', False)),
                        'resv': _resv_sum(kwargs.get('reserved_blocks', 0)),
                        'full': bool(kwargs.get('full_sequence_must_fit', False)),
                        'free0': free0, 'free1': _free(self),
                        'ctok': int(request.num_computed_tokens),
                    }
                    _ctx['alloc'].append(attempt)
                    if result == 'ok' and rid in _reqs and status in ('WAITING', 'PREEMPTED'):
                        r = _reqs[rid]
                        phys, per = _footprint(self, rid)
                        event = [_now(), attempt['new'], attempt['ext'], free0, attempt['free1'], phys]
                        if attempt['async']:
                            r.setdefault('admit', event)
                        elif attempt['new'] > 0:
                            if 'first_compute' not in r:
                                r['first_compute'] = event
                                r['groups_first_compute'] = per
                except Exception as exc:  # noqa: BLE001
                    _warn('alloc post', exc)

        cls.allocate_slots = allocate_slots

    def _patch_scheduler(module):
        cls = module.Scheduler
        status_cls = module.RequestStatus
        orig_schedule = cls.schedule
        orig_select = cls._select_waiting_queue_for_scheduling
        orig_update = cls.update_from_output
        orig_finished = cls._update_from_kv_xfer_finished
        orig_promote = cls._update_waiting_for_remote_kv
        orig_add = cls.add_request
        orig_conn_fin = cls._connector_finished

        def add_request(self, request):
            try:
                r = _rec(request.request_id)
                r['arrive'] = _now()
                r['prompt'] = int(request.num_prompt_tokens)
                _emit('rq', {'i': r['i'], 'rid': request.request_id, 't': r['arrive'],
                             'prompt': r['prompt']})
            except Exception as exc:  # noqa: BLE001
                _warn('add', exc)
            return orig_add(self, request)

        def _select_waiting_queue_for_scheduling(self):
            queue = orig_select(self)
            try:
                if _ctx['on'] and queue:
                    request = queue.peek_request()
                    _ctx['visited'].append(_idx(request.request_id))
                    r = _reqs.get(request.request_id)
                    if r is not None and 'first_visit' not in r:
                        r['first_visit'] = _now()
            except Exception as exc:  # noqa: BLE001
                _warn('select', exc)
            return queue

        def schedule(self, *args, **kwargs):
            t0, probe = time.time(), _probe()
            try:
                _ctx.update(on=True, visited=[], alloc=[])
                free0 = _free(self.kv_cache_manager)
                n_wait0 = len(self.waiting)
                n_skip0 = len(self.skipped_waiting)
            except Exception as exc:  # noqa: BLE001
                _warn('schedule pre', exc)
                _ctx['on'] = False
                return orig_schedule(self, *args, **kwargs)
            try:
                output = orig_schedule(self, *args, **kwargs)
            finally:
                _ctx['on'] = False
            try:
                t1 = time.time()
                usage = _since(probe)
                tokens = output.num_scheduled_tokens
                new_ids = {r.req_id for r in output.scheduled_new_reqs}
                cached = output.scheduled_cached_reqs
                resumed = set(getattr(cached, 'resumed_req_ids', None) or ())
                tok_total = int(sum(tokens.values()))
                tok_new = int(sum(v for k, v in tokens.items() if k in new_ids or k in resumed))
                tok_run = tok_total - tok_new
                budget_cap = int(self.max_num_scheduled_tokens)
                budget_run_left = budget_cap - tok_run
                for rid in new_ids:
                    r = _reqs.get(rid)
                    if r is not None:
                        r.setdefault('first_sched', [round(t0, 4), int(tokens.get(rid, 0))])
                for rid, count in tokens.items():
                    r = _reqs.get(rid)
                    if r is not None:
                        r.setdefault('chunks', []).append([round(t0, 4), int(count)])
                attempts = _ctx['alloc']
                visited = _ctx['visited']
                waiting_attempts = [a for a in attempts if a['st'] in ('WAITING', 'PREEMPTED')]
                last = waiting_attempts[-1] if waiting_attempts else None
                preempted = bool(output.preempted_req_ids)
                if preempted:
                    end = 'preempted'
                elif budget_run_left <= 0:
                    end = 'budget_by_running'
                elif len(self.running) >= self.max_num_running_reqs:
                    end = 'max_running'
                elif budget_cap - tok_total <= 0:
                    end = 'budget_by_waiting'
                elif last is not None and last['res'] == 'fail' and last['ctok'] == 0:
                    end = 'alloc_fail_admit_break'
                elif not (self.waiting or self.skipped_waiting):
                    end = 'queue_empty'
                else:
                    end = 'traversed'
                fail = {a['i']: a for a in waiting_attempts if a['res'] != 'ok'}
                vis = set(visited)
                learned = self.finished_recving_kv_req_ids
                states = []
                counts = {}
                for queue in (self.waiting, self.skipped_waiting):
                    for request in queue:
                        rid = request.request_id
                        i = _idx(rid)
                        if request.status == status_cls.WAITING_FOR_REMOTE_KVS:
                            if rid in learned:
                                c = 'load_done_unpromoted'
                            else:
                                c = 'loading'
                        elif request.num_computed_tokens > 0:
                            if i in fail:
                                c = 'loaded_alloc_fail'
                            elif i in vis:
                                c = 'loaded_visited_unscheduled'
                            else:
                                c = 'loaded_not_reached'
                        else:
                            if i in fail:
                                c = 'new_alloc_fail'
                            elif i in vis:
                                c = 'new_visited_unscheduled'
                            else:
                                c = 'new_not_reached'
                        counts[c] = counts.get(c, 0) + 1
                        states.append([i, c])
                quiet = tok_total == 0 and not attempts and (t0 - _state['last_emit']) < 0.25
                if quiet:
                    _state['quiet'] += 1
                else:
                    _state['sid'] += 1
                    sid = _state['sid']
                    _state['sids'][id(output)] = sid
                    _emit('step', {
                        'sid': sid, 't0': round(t0, 4), 't1': round(t1, 4), 'tok': tok_total,
                        'tok_run': tok_run, 'tok_new': tok_new, 'budget_run_left': budget_run_left,
                        'n_new': len(new_ids), 'n_run': len(self.running),
                        'max_run': self.max_num_running_reqs, 'n_wait0': n_wait0,
                        'n_skip0': n_skip0, 'free0': free0, 'free1': _free(self.kv_cache_manager),
                        'end': end, 'visited': visited, 'alloc': attempts, 'counts': counts,
                        'states': states, 'quiet': _state['quiet'], **usage,
                    })
                    _state['last_emit'] = t0
                    _state['quiet'] = 0
            except Exception as exc:  # noqa: BLE001
                _warn('schedule post', exc)
            return output

        def update_from_output(self, scheduler_output, model_runner_output):
            t, probe = time.time(), _probe()
            try:
                sid = _state['sids'].pop(id(scheduler_output), None)
                kv = getattr(model_runner_output, 'kv_connector_output', None)
                learned = [_idx(r) for r in (getattr(kv, 'finished_recving', None) or ())]
            except Exception as exc:  # noqa: BLE001
                _warn('out', exc)
                sid, learned = None, []
            try:
                return orig_update(self, scheduler_output, model_runner_output)
            finally:
                try:
                    if sid is not None or learned:
                        _emit('out', {'sid': sid, 't': round(t, 4), 't_end': _now(),
                                      'learned': learned,
                                      'tok': int(sum(scheduler_output.num_scheduled_tokens.values())),
                                      **_since(probe)})
                except Exception as exc:  # noqa: BLE001
                    _warn('out post', exc)

        def _update_from_kv_xfer_finished(self, kv_connector_output):
            try:
                for rid in kv_connector_output.finished_recving or ():
                    r = _reqs.get(rid)
                    if r is not None:
                        r.setdefault('learned', _now())
            except Exception as exc:  # noqa: BLE001
                _warn('learned', exc)
            return orig_finished(self, kv_connector_output)

        def _update_waiting_for_remote_kv(self, request):
            try:
                r = _reqs.get(request.request_id)
                if r is not None:
                    r.setdefault('promoted', _now())
            except Exception as exc:  # noqa: BLE001
                _warn('promote', exc)
            return orig_promote(self, request)

        def _connector_finished(self, request):
            rid = request.request_id
            try:
                before = _footprint(self.kv_cache_manager, rid)
            except Exception as exc:  # noqa: BLE001
                _warn('fin pre', exc)
                before = None
            result = orig_conn_fin(self, request)
            try:
                r = _reqs.pop(rid, None)
                if r is not None:
                    after = _footprint(self.kv_cache_manager, rid)
                    r['fin'] = _now()
                    r['status'] = request.status.name
                    r['ctok'] = int(request.num_computed_tokens)
                    r['phys_fin_before'] = before[0] if before else None
                    r['groups_fin_before'] = before[1] if before else None
                    r['phys_fin_after'] = after[0]
                    r['preemptions'] = int(request.num_preemptions)
                    _emit('req', r)
            except Exception as exc:  # noqa: BLE001
                _warn('fin post', exc)
            return result

        orig_pdw = cls.__dict__.get('run_post_dispatch_work')

        def run_post_dispatch_work(self, dispatched=True):
            queue = getattr(self, '_post_dispatch_queue', None)
            before = len(queue) if queue is not None else 0
            if not before:
                return orig_pdw(self, dispatched)
            t0, probe = time.time(), _probe()
            try:
                return orig_pdw(self, dispatched)
            finally:
                try:
                    ran = before - len(self._post_dispatch_queue)
                    if ran:
                        _emit('pdw', {'t0': round(t0, 4), 't1': _now(), 'n': ran,
                                      'dispatched': bool(dispatched), **_since(probe)})
                except Exception as exc:  # noqa: BLE001
                    _warn('pdw', exc)

        if orig_pdw is not None:
            cls.run_post_dispatch_work = run_post_dispatch_work
        cls.add_request = add_request
        cls._select_waiting_queue_for_scheduling = _select_waiting_queue_for_scheduling
        cls.schedule = schedule
        cls.update_from_output = update_from_output
        cls._update_from_kv_xfer_finished = _update_from_kv_xfer_finished
        cls._update_waiting_for_remote_kv = _update_waiting_for_remote_kv
        cls._connector_finished = _connector_finished
        sys.stderr.write('[why] scheduler patched\n')

    # ---------------- worker side (as diag3m/hooks2) ----------------
    _loads = {}
    _loads_lock = threading.Lock()

    def _lrec(rid):
        with _loads_lock:
            record = _loads.get(rid)
            if record is None:
                record = _loads[rid] = {'rid': rid, 'get_s': 0.0, 'get_calls': 0, 'keys': 0}
            return record

    class _TimedStore:
        def __init__(self, store):
            self._store = store
            self._current = threading.local()

        def __getattr__(self, name):
            attr = getattr(self._store, name)
            if name != 'batch_get_into_multi_buffers':
                return attr

            def timed(keys, *args, **kwargs):
                start = time.perf_counter()
                try:
                    return attr(keys, *args, **kwargs)
                finally:
                    try:
                        rid = getattr(self._current, 'rid', None)
                        if rid is not None:
                            record = _lrec(rid)
                            record['get_s'] += time.perf_counter() - start
                            record['get_calls'] += 1
                            record['keys'] += len(keys)
                    except Exception:  # noqa: BLE001
                        pass
            return timed

    def _patch_store_worker(module):
        recv_cls = module.KVCacheStoreRecvingThread
        orig_handle = recv_cls._handle_request
        worker_cls = module.MooncakeStoreWorker
        orig_get_finished = worker_cls.get_finished

        def _handle_request(self, req_meta):
            try:
                if not isinstance(self.store, _TimedStore):
                    self.store = _TimedStore(self.store)
                self.store._current.rid = req_meta.req_id
                record = _lrec(req_meta.req_id)
                record['start'] = _now()
                record['qlen'] = self.request_queue.qsize()
            except Exception:  # noqa: BLE001
                pass
            try:
                return orig_handle(self, req_meta)
            finally:
                try:
                    _lrec(req_meta.req_id)['end'] = _now()
                    self.store._current.rid = None
                except Exception:  # noqa: BLE001
                    pass

        orig_poll_late = worker_cls.__dict__.get('poll_late_recv')

        def _report(worker, rids, late):
            now = _now()
            for rid in rids or ():
                with _loads_lock:
                    record = _loads.pop(rid, None)
                if record is not None:
                    record['reported'] = now
                    record['late'] = late
                    record['tp_rank'] = getattr(worker, 'tp_rank', None)
                    record['pp_rank'] = getattr(worker, 'pp_rank', None)
                    _emit('load', record)

        def get_finished(self, finished_req_ids, meta):
            try:
                now = _now()
                for request in meta.requests:
                    load_spec = request.load_spec
                    if load_spec is not None and load_spec.can_load:
                        _lrec(request.req_id).setdefault('enq', now)
            except Exception:  # noqa: BLE001
                pass
            result = orig_get_finished(self, finished_req_ids, meta)
            try:
                _report(self, result[1], False)
            except Exception:  # noqa: BLE001
                pass
            return result

        # UNIFIED_KV_LATE_RECV_POLL: loads collected again at the end of the step.
        def poll_late_recv(self, wait_s=0.0):
            start = _now()
            result = orig_poll_late(self, wait_s)
            try:
                _report(self, result[0], True)
                if wait_s > 0 and result[0]:
                    _emit('late', {'t0': start, 't1': _now(), 'wait_s': wait_s,
                                   'n': len(result[0]), 'pp_rank': getattr(self, 'pp_rank', None),
                                   'tp_rank': getattr(self, 'tp_rank', None)})
            except Exception:  # noqa: BLE001
                pass
            return result

        recv_cls._handle_request = _handle_request
        worker_cls.get_finished = get_finished
        if orig_poll_late is not None:
            worker_cls.poll_late_recv = poll_late_recv
        sys.stderr.write('[why] store worker patched\n')

    # ---------------- engine loop ----------------
    _eng = {'quiet': 0}

    def _patch_engine_core(module):
        cls = module.EngineCore
        orig_rpc = cls.collective_rpc
        orig_flush = cls._flush_pending_peer_fetch_installs
        orig_step = cls.step_with_batch_queue

        def collective_rpc(self, method, *args, **kwargs):
            t0 = time.time()
            try:
                return orig_rpc(self, method, *args, **kwargs)
            finally:
                _emit('eng', {'k': 'rpc', 'm': method if isinstance(method, str) else repr(method),
                              't0': round(t0, 4), 'dur': round(time.time() - t0, 4)})

        def _flush_pending_peer_fetch_installs(self):
            t0 = time.time()
            try:
                return orig_flush(self)
            finally:
                dur = time.time() - t0
                if dur > 0.002:
                    _emit('eng', {'k': 'flush', 't0': round(t0, 4), 'dur': round(dur, 4)})

        def step_with_batch_queue(self):
            t0 = time.time()
            q0 = len(self.batch_queue) if self.batch_queue is not None else -1
            result = None
            try:
                result = orig_step(self)
                return result
            finally:
                try:
                    dur = time.time() - t0
                    q1 = len(self.batch_queue) if self.batch_queue is not None else -1
                    got = bool(result and result[0])
                    if dur > 0.02 or q1 != q0 or got:
                        _emit('eng', {'k': 'step', 't0': round(t0, 4), 'dur': round(dur, 4),
                                      'q0': q0, 'q1': q1, 'out': got, 'quiet': _eng['quiet']})
                        _eng['quiet'] = 0
                    else:
                        _eng['quiet'] += 1
                except Exception as exc:  # noqa: BLE001
                    _warn('eng step', exc)

        cls.collective_rpc = collective_rpc
        cls._flush_pending_peer_fetch_installs = _flush_pending_peer_fetch_installs
        cls.step_with_batch_queue = step_with_batch_queue
        sys.stderr.write('[why] engine core patched\n')

    _TARGETS = {
        'vllm.v1.engine.core': _patch_engine_core,
        'vllm.v1.core.kv_cache_manager': _patch_kv_cache_manager,
        'vllm.v1.core.sched.scheduler': _patch_scheduler,
        'vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker': _patch_store_worker,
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
                except Exception as exc:  # noqa: BLE001
                    sys.stderr.write(f'[why] patch {_name} failed: {exc!r}\n')

            spec.loader.exec_module = patched_exec
            return spec

    sys.meta_path.insert(0, _PatchFinder())
