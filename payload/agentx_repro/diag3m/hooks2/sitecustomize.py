"""Diagnostics only: per-request timeline of P's Mooncake store loads.

Active when UKV_DIAG_PREFILL=1; every process appends JSON lines to
$UKV_DIAG_OUT/<kind>_<host>_<pid>.jsonl. Wrappers never raise into vLLM.

EngineCore (scheduler) records, kind "sched":
  queries  [t, num_tokens, local_hit, num_preemptions] per get_computed_blocks
  admits   [t, external_tokens, num_preemptions] per update_state_after_alloc
  learned  t the scheduler got the request in finished_recving (all workers)
  promoted t the request left WAITING_FOR_REMOTE_KVS
  work / work_after_preempt / done / prompt as in hooks/
Workers record, kind "load", one line per load request handled:
  enq      t get_finished queued it for the receive thread
  start / end  t the receive thread started / finished _handle_request
  get_s / get_calls / keys / bytes   time inside batch_get_into_multi_buffers
  reported t get_finished first returned it in done_recving
"""

import os

if os.environ.get('UKV_DIAG_PREFILL') == '1':
    import importlib.abc
    import importlib.util
    import json
    import socket
    import sys
    import threading
    import time

    _OUT = os.environ.get('UKV_DIAG_OUT', '/tmp/ukv_diag')
    _HOST = socket.gethostname().split('.')[0] + '_' + os.environ.get('VLLM_HOST_IP', '')
    _sinks = {}
    _lock = threading.Lock()

    def _emit(kind, record):
        try:
            with _lock:
                sink = _sinks.get(kind)
                if sink is None:
                    os.makedirs(_OUT, exist_ok=True)
                    sink = _sinks[kind] = open(
                        os.path.join(_OUT, f'{kind}_{_HOST}_{os.getpid()}.jsonl'), 'a', buffering=1)
                sink.write(json.dumps(record) + '\n')
        except Exception:
            pass

    def _now():
        return round(time.time(), 4)

    # ---------------- scheduler side ----------------
    _sched = {}

    def _srec(rid):
        record = _sched.get(rid)
        if record is None:
            record = _sched[rid] = {'rid': rid, 'queries': [], 'admits': [], 'work': 0,
                                    'work_after_preempt': 0, 'first_seen': _now()}
        return record

    def _patch_kv_cache_manager(module):
        cls = module.KVCacheManager
        orig = cls.get_computed_blocks

        def get_computed_blocks(self, request):
            result = orig(self, request)
            try:
                _srec(request.request_id)['queries'].append(
                    [_now(), request.num_tokens, int(result[1]), request.num_preemptions])
            except Exception:
                pass
            return result

        cls.get_computed_blocks = get_computed_blocks

    def _patch_multi_connector(module):
        cls = module.MultiConnector
        orig = cls.update_state_after_alloc

        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            try:
                _srec(request.request_id)['admits'].append(
                    [_now(), int(num_external_tokens), request.num_preemptions])
            except Exception:
                pass
            return orig(self, request, blocks, num_external_tokens)

        cls.update_state_after_alloc = update_state_after_alloc

    def _patch_scheduler(module):
        cls = module.Scheduler
        orig_schedule = cls.schedule
        orig_finished = cls._update_from_kv_xfer_finished
        orig_promote = cls._update_waiting_for_remote_kv

        def schedule(self, *args, **kwargs):
            output = orig_schedule(self, *args, **kwargs)
            try:
                for rid, count in output.num_scheduled_tokens.items():
                    request = self.requests.get(rid)
                    if request is None:
                        continue
                    record = _srec(rid)
                    record['work'] += count
                    record.setdefault('first_work', _now())
                    if request.num_preemptions:
                        record['work_after_preempt'] += count
                    if request.num_computed_tokens >= request.num_prompt_tokens:
                        record['done'] = _now()
                        record['prompt'] = request.num_prompt_tokens
                        record['preemptions'] = request.num_preemptions
                        _emit('sched', record)
                        _sched.pop(rid, None)
            except Exception:
                pass
            return output

        def _update_from_kv_xfer_finished(self, kv_connector_output):
            try:
                for rid in kv_connector_output.finished_recving or ():
                    _srec(rid).setdefault('learned', _now())
            except Exception:
                pass
            return orig_finished(self, kv_connector_output)

        def _update_waiting_for_remote_kv(self, request):
            try:
                _srec(request.request_id).setdefault('promoted', _now())
            except Exception:
                pass
            return orig_promote(self, request)

        cls.schedule = schedule
        cls._update_from_kv_xfer_finished = _update_from_kv_xfer_finished
        cls._update_waiting_for_remote_kv = _update_waiting_for_remote_kv

    # ---------------- worker side ----------------
    _loads = {}
    _loads_lock = threading.Lock()

    def _lrec(rid):
        with _loads_lock:
            record = _loads.get(rid)
            if record is None:
                record = _loads[rid] = {'rid': rid, 'get_s': 0.0, 'get_calls': 0, 'keys': 0, 'bytes': 0}
            return record

    class _TimedStore:
        """Proxy that times batch_get_into_multi_buffers on the receive thread."""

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
                            sizes = args[1] if len(args) > 1 else kwargs.get('sizes')
                            if sizes is not None:
                                record['bytes'] += sum(sum(s) if isinstance(s, (list, tuple)) else s for s in sizes)
                    except Exception:
                        pass
            return timed

    def _patch_store_worker(module):
        recv_cls = module.KVCacheStoreRecvingThread
        orig_handle = recv_cls._handle_request
        orig_finish = module.KVTransferThread.set_finished_request
        worker_cls = module.MooncakeStoreWorker
        orig_get_finished = worker_cls.get_finished

        def _handle_request(self, req_meta):
            try:
                if not isinstance(self.store, _TimedStore):
                    self.store = _TimedStore(self.store)
                self.store._current.rid = req_meta.req_id
                record = _lrec(req_meta.req_id)
                record['start'] = _now()
                record['token_len'] = getattr(req_meta.load_spec, 'token_len', None)
            except Exception:
                pass
            try:
                return orig_handle(self, req_meta)
            finally:
                try:
                    _lrec(req_meta.req_id)['end'] = _now()
                    self.store._current.rid = None
                except Exception:
                    pass

        def set_finished_request(self, req_id):
            try:
                if isinstance(self, recv_cls):
                    _lrec(req_id).setdefault('finished', _now())
            except Exception:
                pass
            return orig_finish(self, req_id)

        def get_finished(self, finished_req_ids, meta):
            try:
                now = _now()
                for request in meta.requests:
                    load_spec = request.load_spec
                    if load_spec is not None and load_spec.can_load:
                        _lrec(request.req_id).setdefault('enq', now)
            except Exception:
                pass
            result = orig_get_finished(self, finished_req_ids, meta)
            try:
                now = _now()
                for rid in result[1] or ():
                    with _loads_lock:
                        record = _loads.pop(rid, None)
                    if record is not None:
                        record['reported'] = now
                        record['tp_rank'] = getattr(self, 'tp_rank', None)
                        record['pp_rank'] = getattr(self, 'pp_rank', None)
                        _emit('load', record)
            except Exception:
                pass
            return result

        recv_cls._handle_request = _handle_request
        module.KVTransferThread.set_finished_request = set_finished_request
        worker_cls.get_finished = get_finished

    _TARGETS = {
        'vllm.v1.core.kv_cache_manager': _patch_kv_cache_manager,
        'vllm.distributed.kv_transfer.kv_connector.v1.multi_connector': _patch_multi_connector,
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
                except Exception as exc:
                    sys.stderr.write(f'[ukv-diag] patch {_name} failed: {exc!r}\n')

            spec.loader.exec_module = patched_exec
            return spec

    sys.meta_path.insert(0, _PatchFinder())
