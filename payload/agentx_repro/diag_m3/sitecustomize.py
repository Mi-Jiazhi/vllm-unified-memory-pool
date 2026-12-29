"""Diagnostics only: chain other diagnostic sitecustomize files, then record
per-KV-group prefix-cache hits on the producer.

DIAG_SITE_CHAIN: colon-separated sitecustomize.py paths executed first
(e.g. diag_smcut, diag_census). PREFIX_HIT_TRACE=1 on a producer: every
first lookup of a (request, hit) pair appends one JSONL record to
UKV_DIAG_OUT/prefix_hits_<pid>.jsonl with the final hit and the hit each
attention group would reach on its own.
"""
import importlib.abc
import importlib.machinery
import json
import os
import runpy
import sys
import time

for _path in filter(None, os.environ.get('DIAG_SITE_CHAIN', '').split(':')):
    runpy.run_path(_path)

_TARGET = 'vllm.v1.core.kv_cache_manager'
_ENABLED = (os.environ.get('PREFIX_HIT_TRACE') == '1'
            and os.environ.get('UNIFIED_KV_ROLE', 'producer') == 'producer')


def _patch(module):
    manager_cls = module.KVCacheManager
    original = manager_cls.get_computed_blocks
    state = {'seen': set(), 'sink': None, 'labels': None}

    def labels(coordinator):
        groups = coordinator.kv_cache_config.kv_cache_groups
        out = []
        for spec, group_ids, _, _ in coordinator.attention_groups:
            first = groups[group_ids[0]].layer_names[0] if groups[group_ids[0]].layer_names else ''
            out.append({'spec': type(spec).__name__, 'block_size': spec.block_size,
                        'groups': len(group_ids), 'first_layer': first})
        return out

    def get_computed_blocks(self, request):
        blocks, hit = original(self, request)
        coordinator = self.coordinator
        if (not self.enable_caching or request.skip_reading_prefix_cache
                or not hasattr(coordinator, 'find_longest_cache_hit_per_group')):
            return blocks, hit
        key = (request.request_id, hit)
        if key in state['seen']:
            return blocks, hit
        state['seen'].add(key)
        try:
            if state['sink'] is None:
                out = os.environ.get('UKV_DIAG_OUT', '/tmp/ukv_diag')
                os.makedirs(out, exist_ok=True)
                state['sink'] = open(os.path.join(out, f'prefix_hits_{os.getpid()}.jsonl'), 'a',
                                     buffering=1)
                state['labels'] = labels(coordinator)
                state['sink'].write(json.dumps({'labels': state['labels']}) + '\n')
            _, per_group = coordinator.find_longest_cache_hit_per_group(
                request.block_hashes, request.num_tokens - 1)
            group_hits = [per_group[group_ids[0]] for _, group_ids, _, _ in coordinator.attention_groups]
            state['sink'].write(json.dumps({
                't': time.time(), 'rid': request.request_id, 'tokens': request.num_tokens,
                'hit': hit, 'group_hits': group_hits,
                'preemptions': request.num_preemptions}) + '\n')
        except Exception as e:  # noqa: BLE001
            print(f'[prefix-hit-trace] {e!r}', file=sys.stderr, flush=True)
        return blocks, hit

    manager_cls.get_computed_blocks = get_computed_blocks


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def patched_exec(module, _exec=exec_module):
            _exec(module)
            _patch(module)

        spec.loader.exec_module = patched_exec
        return spec


if _ENABLED:
    sys.meta_path.insert(0, _Finder())
