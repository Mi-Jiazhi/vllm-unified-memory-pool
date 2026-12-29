"""Diagnostics only: per-page x per-group prefix-cache key work on P's main thread.

Active when KEYS_TRACE=1 (chain it via DIAG_SITE_CHAIN). Every process appends
JSON lines to $UKV_DIAG_OUT/keys_<kind>_<host>_<pid>.jsonl:
  ev    KVCacheCoordinator.evict_block_keys: slots, distinct (pool, block)
        blocks, blocks that carried no key before, keys removed from those
        blocks, return value, seconds, histogram {slots per block: blocks}
  agg   UnifiedKVWarmPageWorkerMetadata.aggregate with swapped slots: the two
        sides' len(swapped_blocks), the result's, seconds
  pin   KVCacheCoordinator.pin_export_blocks: tokens, pins, relocated, seconds
  perm  KVCacheCoordinator.permute_unified_kv_pages: swapped slots, seconds
  rst   KVCacheCoordinator.restore_block_keys: keys registered, seconds
KEYS_TRACE_COUNT=0 skips the per-block counting of "ev" (blocks, keyless,
removed, hist), which costs O(slots) outside the timed call.
Every call record also carries cpu (thread CPU seconds) and vcs / ics
(voluntary / involuntary context switches of the calling thread).
  gc    garbage collections of generation >= 1 or >= 1 ms in the process
        that emits the records above: start time, generation, seconds,
        objects collected (tracked from that process's first record on)
Producer processes only (UNIFIED_KV_ROLE, as diag_why).
Wrappers never raise into vLLM.
"""

import os

if (os.environ.get('KEYS_TRACE') == '1'
        and os.environ.get('UNIFIED_KV_ROLE', 'producer') == 'producer'):
    import collections
    import gc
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
    _COUNT = os.environ.get('KEYS_TRACE_COUNT', '1') != '0'
    _sinks = {}
    _lock = threading.Lock()
    _COORD = 'vllm.v1.core.kv_cache_coordinator'
    _WARM = 'vllm.v1.unified_kv.warm_metadata'
    _RUSAGE_THREAD = getattr(resource, 'RUSAGE_THREAD', None)
    # Collections are appended here by the gc callback (no lock, no I/O: a
    # collection can start inside _emit) and written by the next _emit.
    _gc_done = collections.deque()
    _gc_start = [0.0, 0.0]

    def _gc_callback(phase, info):
        if phase == 'start':
            _gc_start[0], _gc_start[1] = time.time(), time.perf_counter()
            return
        spent = time.perf_counter() - _gc_start[1]
        generation = info.get('generation', 0)
        if generation >= 1 or spent >= 0.001:
            _gc_done.append((_gc_start[0], generation, spent, info.get('collected', 0)))

    def _write(kind, record):
        sink = _sinks.get(kind)
        if sink is None:
            os.makedirs(_OUT, exist_ok=True)
            sink = _sinks[kind] = open(
                os.path.join(_OUT, f'keys_{kind}_{_HOST}_{os.getpid()}.jsonl'),
                'a', buffering=1)
        sink.write(json.dumps(record, separators=(',', ':')) + '\n')

    def _emit(kind, record):
        try:
            with _lock:
                if not _sinks:
                    gc.callbacks.append(_gc_callback)
                _write(kind, record)
                while _gc_done:
                    t, generation, spent, collected = _gc_done.popleft()
                    _write('gc', {'t': round(t, 4), 'gen': generation,
                                  's': round(spent, 5), 'collected': collected})
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f'[keys] emit {kind}: {exc!r}\n')

    def _probe():
        if _RUSAGE_THREAD is None:
            return time.thread_time(), 0, 0
        usage = resource.getrusage(_RUSAGE_THREAD)
        return time.thread_time(), usage.ru_nvcsw, usage.ru_nivcsw

    def _since(probe):
        cpu, vcs, ics = _probe()
        return {'cpu': round(cpu - probe[0], 5), 'vcs': vcs - probe[1],
                'ics': ics - probe[2]}

    def _num_keys(pool, block_id):
        block = pool.blocks[block_id]
        return (block.block_hash is not None) + len(
            pool.cached_block_hashes_by_block.get(block_id, ()))

    def _block_census(coord, slots):
        """{(pool id, block): [pool, block id, slots]} for in-range slots."""
        managers = coord.single_type_managers
        blocks = {}
        for group_id, block_id in slots:
            if not 0 <= group_id < len(managers):
                continue
            pool = managers[group_id].block_pool
            if not 0 <= block_id < len(pool.blocks):
                continue
            entry = blocks.get((id(pool), block_id))
            if entry is None:
                blocks[(id(pool), block_id)] = [pool, block_id, 1]
            else:
                entry[2] += 1
        return blocks

    def _patch_coord(module):
        cls = module.KVCacheCoordinator

        orig_evict = cls.evict_block_keys

        def evict_block_keys(self, slots):
            slots = list(slots)
            census = before = None
            if _COUNT:
                try:
                    census = _block_census(self, slots)
                    before = [_num_keys(pool, bid) for pool, bid, _ in census.values()]
                except Exception as exc:  # noqa: BLE001
                    sys.stderr.write(f'[keys] ev census: {exc!r}\n')
                    census = None
            t0, p0, probe = time.time(), time.perf_counter(), _probe()
            out = orig_evict(self, slots)
            spent = time.perf_counter() - p0
            try:
                usage = _since(probe)
                record = {'t': round(t0, 4), 's': round(spent, 5),
                          'slots': len(slots), 'ret': int(out), **usage}
                if census is not None:
                    after = [_num_keys(pool, bid) for pool, bid, _ in census.values()]
                    hist = {}
                    for _, _, n in census.values():
                        hist[n] = hist.get(n, 0) + 1
                    record.update(
                        blocks=len(census),
                        keyless=sum(1 for n in before if n == 0),
                        removed=sum(before) - sum(after),
                        hist={str(k): v for k, v in sorted(hist.items())})
                _emit('ev', record)
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write(f'[keys] ev: {exc!r}\n')
            return out

        cls.evict_block_keys = evict_block_keys

        orig_pin = cls.pin_export_blocks

        def pin_export_blocks(self, request, num_tokens, *args, **kwargs):
            t0, p0, probe = time.time(), time.perf_counter(), _probe()
            out = orig_pin(self, request, num_tokens, *args, **kwargs)
            spent = time.perf_counter() - p0
            try:
                usage = _since(probe)
                _emit('pin', {'t': round(t0, 4), 's': round(spent, 5),
                              'rid': request.request_id, 'tok': int(num_tokens),
                              'pins': len(out[1]), 'reloc': int(out[2]), **usage})
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write(f'[keys] pin: {exc!r}\n')
            return out

        cls.pin_export_blocks = pin_export_blocks

        orig_perm = cls.permute_unified_kv_pages

        def permute_unified_kv_pages(self, request, plan):
            t0, p0, probe = time.time(), time.perf_counter(), _probe()
            out = orig_perm(self, request, plan)
            spent = time.perf_counter() - p0
            try:
                usage = _since(probe)
                _emit('perm', {'t': round(t0, 4), 's': round(spent, 5),
                               'rid': request.request_id,
                               'slots': int(plan.num_swapped_slots), **usage})
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write(f'[keys] perm: {exc!r}\n')
            return out

        cls.permute_unified_kv_pages = permute_unified_kv_pages

        orig_rst = cls.restore_block_keys

        def restore_block_keys(self, request, group_ids):
            t0, p0, probe = time.time(), time.perf_counter(), _probe()
            out = orig_rst(self, request, group_ids)
            spent = time.perf_counter() - p0
            try:
                usage = _since(probe)
                _emit('rst', {'t': round(t0, 4), 's': round(spent, 5),
                              'rid': request.request_id, 'keys': int(out), **usage})
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write(f'[keys] rst: {exc!r}\n')
            return out

        cls.restore_block_keys = restore_block_keys
        sys.stderr.write('[keys] kv_cache_coordinator patched\n')

    def _patch_warm(module):
        cls = module.UnifiedKVWarmPageWorkerMetadata
        orig_agg = cls.aggregate

        def aggregate(self, other):
            t0, p0, probe = time.time(), time.perf_counter(), _probe()
            out = orig_agg(self, other)
            spent = time.perf_counter() - p0
            try:
                usage = _since(probe)
                a = len(self.swapped_blocks)
                b = len(getattr(other, 'swapped_blocks', ()))
                if a or b:
                    _emit('agg', {'t': round(t0, 4), 's': round(spent, 6),
                                  'a': a, 'b': b, 'out': len(out.swapped_blocks),
                                  **usage})
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write(f'[keys] agg: {exc!r}\n')
            return out

        cls.aggregate = aggregate
        sys.stderr.write('[keys] warm_metadata patched\n')

    _TARGETS = {_COORD: _patch_coord, _WARM: _patch_warm}

    class _PatchFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            patch = _TARGETS.get(name)
            if patch is None:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            exec_module = spec.loader.exec_module

            def patched_exec(module, _exec=exec_module, _patch=patch):
                _exec(module)
                try:
                    _patch(module)
                except Exception as exc:  # noqa: BLE001
                    sys.stderr.write(f'[keys] patch {name} failed: {exc!r}\n')

            spec.loader.exec_module = patched_exec
            return spec

    sys.meta_path.insert(0, _PatchFinder())
