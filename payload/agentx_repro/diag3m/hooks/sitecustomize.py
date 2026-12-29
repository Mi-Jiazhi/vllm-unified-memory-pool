"""Diagnostics only: per-request prefill accounting on P (side study of
PLAN_agentx_pro_3modes_2node.md). Active when UKV_DIAG_PREFILL=1; appends one
JSON line per request whose prefill completes to $UKV_DIAG_OUT/prefill_<pid>.jsonl:

  queries  [t, num_tokens, local_hit_tokens, num_preemptions] per
           KVCacheManager.get_computed_blocks call (every admission attempt,
           including ones that then fail to allocate)
  admits   [t, external_tokens, num_preemptions] per successful allocation
           (MultiConnector.update_state_after_alloc)
  work     prefill tokens actually scheduled for the request (all steps)
  work_after_preempt  the part scheduled after a preemption

Wrappers never raise into vLLM.
"""

import os

if os.environ.get('UKV_DIAG_PREFILL') == '1':
    import importlib.abc
    import importlib.util
    import json
    import sys
    import time

    _OUT = os.environ.get('UKV_DIAG_OUT', '/tmp/ukv_diag')
    _state = {}
    _sink = [None]

    def _emit(record):
        try:
            if _sink[0] is None:
                os.makedirs(_OUT, exist_ok=True)
                _sink[0] = open(os.path.join(_OUT, f'prefill_{os.getpid()}.jsonl'), 'a', buffering=1)
            _sink[0].write(json.dumps(record) + '\n')
        except Exception:
            pass

    def _rec(rid):
        record = _state.get(rid)
        if record is None:
            record = _state[rid] = {'rid': rid, 'queries': [], 'admits': [], 'work': 0,
                                    'work_after_preempt': 0, 'first_seen': round(time.time(), 3)}
        return record

    def _patch_kv_cache_manager(module):
        cls = module.KVCacheManager
        orig = cls.get_computed_blocks

        def get_computed_blocks(self, request):
            result = orig(self, request)
            try:
                _rec(request.request_id)['queries'].append(
                    [round(time.time(), 3), request.num_tokens, int(result[1]), request.num_preemptions])
            except Exception:
                pass
            return result

        cls.get_computed_blocks = get_computed_blocks

    def _patch_multi_connector(module):
        cls = module.MultiConnector
        orig = cls.update_state_after_alloc

        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            try:
                _rec(request.request_id)['admits'].append(
                    [round(time.time(), 3), int(num_external_tokens), request.num_preemptions])
            except Exception:
                pass
            return orig(self, request, blocks, num_external_tokens)

        cls.update_state_after_alloc = update_state_after_alloc

    def _patch_scheduler(module):
        cls = module.Scheduler
        orig = cls.schedule

        def schedule(self, *args, **kwargs):
            output = orig(self, *args, **kwargs)
            try:
                for rid, count in output.num_scheduled_tokens.items():
                    request = self.requests.get(rid)
                    if request is None:
                        continue
                    record = _rec(rid)
                    record['work'] += count
                    if request.num_preemptions:
                        record['work_after_preempt'] += count
                    if request.num_computed_tokens >= request.num_prompt_tokens:
                        record['done'] = round(time.time(), 3)
                        record['prompt'] = request.num_prompt_tokens
                        record['preemptions'] = request.num_preemptions
                        _emit(record)
                        _state.pop(rid, None)
            except Exception:
                pass
            return output

        cls.schedule = schedule

    _TARGETS = {
        'vllm.v1.core.kv_cache_manager': _patch_kv_cache_manager,
        'vllm.distributed.kv_transfer.kv_connector.v1.multi_connector': _patch_multi_connector,
        'vllm.v1.core.sched.scheduler': _patch_scheduler,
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
                except Exception as exc:  # report once, keep vLLM running
                    sys.stderr.write(f'[ukv-diag] patch {_name} failed: {exc!r}\n')

            spec.loader.exec_module = patched_exec
            return spec

    sys.meta_path.insert(0, _PatchFinder())
