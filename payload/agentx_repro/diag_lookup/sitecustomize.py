"""Diagnostics only: Mooncake store prefix lookups on P.

Active when LOOKUP_TRACE=1 (chain it via DIAG_SITE_CHAIN). Every process
appends JSON lines to $UKV_DIAG_OUT/lk_<kind>_<host>_<pid>.jsonl:
  arr  EngineCore: on_new_request of the store scheduler (lookup prefetch)
  q    EngineCore: one get_num_new_matched_tokens call: start, seconds spent
       in it (the scheduler thread), request, result (null = deferred), and
       whether a prefetched lookup existed for the request
  rpc  EngineCore lookup thread: one lookup round trip to worker rank 0 (what
       a synchronous lookup blocks the scheduler for)
  srv  worker rank 0: one MooncakeStoreWorker.lookup (key build + store
       existence query + hit search); with LOOKUP_SHADOW=1 also "ref", the
       hit of checking every candidate block (_lookup_all) right after
  fb   worker rank 0: a lookup that fell back to _lookup_all
Wrappers never raise into vLLM.
"""

import os

if os.environ.get('LOOKUP_TRACE') == '1':
    import importlib.abc
    import importlib.util
    import json
    import socket
    import sys
    import threading
    import time

    _OUT = os.environ.get('UKV_DIAG_OUT', '/tmp/ukv_diag')
    _HOST = socket.gethostname().split('.')[0]
    _sinks = {}
    _lock = threading.Lock()
    _PKG = 'vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store'

    def _emit(kind, record):
        try:
            with _lock:
                sink = _sinks.get(kind)
                if sink is None:
                    os.makedirs(_OUT, exist_ok=True)
                    sink = _sinks[kind] = open(
                        os.path.join(_OUT, f'lk_{kind}_{_HOST}_{os.getpid()}.jsonl'), 'a',
                        buffering=1)
                sink.write(json.dumps(record, separators=(',', ':')) + '\n')
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f'[lk] emit {kind}: {exc!r}\n')

    def _patch(_module):
        sched_cls = sys.modules[f'{_PKG}.scheduler'].MooncakeStoreScheduler
        worker_mod = sys.modules[f'{_PKG}.worker']

        orig_q = sched_cls.get_num_new_matched_tokens

        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            try:
                kept = request.request_id in getattr(self.client, 'kept', {})
            except Exception:  # noqa: BLE001
                kept = None
            t0, p0 = time.time(), time.perf_counter()
            out = orig_q(self, request, num_computed_tokens)
            try:
                _emit('q', {'t': round(t0, 4), 's': round(time.perf_counter() - p0, 5),
                            'rid': request.request_id, 'res': out[0], 'kept': kept,
                            'tok': int(request.num_tokens)})
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write(f'[lk] q: {exc!r}\n')
            return out

        sched_cls.get_num_new_matched_tokens = get_num_new_matched_tokens

        orig_new = getattr(sched_cls, 'on_new_request', None)
        if orig_new is not None:
            def on_new_request(self, request):
                try:
                    _emit('arr', {'t': round(time.time(), 4), 'rid': request.request_id,
                                  'tok': int(request.num_tokens)})
                except Exception as exc:  # noqa: BLE001
                    sys.stderr.write(f'[lk] arr: {exc!r}\n')
                return orig_new(self, request)

            sched_cls.on_new_request = on_new_request

        client_cls = worker_mod.LookupKeyClient
        orig_rpc = client_cls._lookup

        def _lookup(self, token_len, block_hashes):
            t0, p0 = time.time(), time.perf_counter()
            out = orig_rpc(self, token_len, block_hashes)
            _emit('rpc', {'t': round(t0, 4), 's': round(time.perf_counter() - p0, 5),
                          'tok': int(token_len), 'hit': int(out)})
            return out

        client_cls._lookup = _lookup

        worker_cls = worker_mod.MooncakeStoreWorker
        orig_srv = worker_cls.lookup
        orig_all = getattr(worker_cls, '_lookup_all', None)
        shadow = os.environ.get('LOOKUP_SHADOW') == '1' and orig_all is not None

        if orig_all is not None:
            def _lookup_all(self, token_len, block_hashes):
                t0, p0 = time.time(), time.perf_counter()
                out = orig_all(self, token_len, block_hashes)
                _emit('fb', {'t': round(t0, 4), 's': round(time.perf_counter() - p0, 5),
                             'tok': int(token_len), 'hit': int(out)})
                return out

            worker_cls._lookup_all = _lookup_all

        def lookup(self, token_len, block_hashes):
            t0, p0 = time.time(), time.perf_counter()
            out = orig_srv(self, token_len, block_hashes)
            record = {'t': round(t0, 4), 's': round(time.perf_counter() - p0, 5),
                      'tok': int(token_len), 'hit': int(out)}
            if shadow:
                try:
                    ref = (orig_all(self, token_len, block_hashes)
                           if self._first_chunks_exist(token_len, block_hashes) else 0)
                    record['ref'] = int(ref)
                except Exception as exc:  # noqa: BLE001
                    sys.stderr.write(f'[lk] shadow: {exc!r}\n')
            _emit('srv', record)
            return out

        worker_cls.lookup = lookup
        sys.stderr.write('[lk] store lookup patched\n')

    _TARGET = f'{_PKG}.connector'

    class _PatchFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            exec_module = spec.loader.exec_module

            def patched_exec(module, _exec=exec_module):
                _exec(module)
                try:
                    _patch(module)
                except Exception as exc:  # noqa: BLE001
                    sys.stderr.write(f'[lk] patch failed: {exc!r}\n')

            spec.loader.exec_module = patched_exec
            return spec

    sys.meta_path.insert(0, _PatchFinder())
