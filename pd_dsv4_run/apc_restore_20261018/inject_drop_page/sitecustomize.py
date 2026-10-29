"""Restore fault injection: the consumer plans one page too few per layer.

Put this directory on PYTHONPATH and set UKV_INJECT_RESTORE_DROP=1 for one
launch. Only consumer processes are patched. A page missing from the plan is
still displaced on the producer, so its engine rows disagree with the plan
and the producer must fail the restore closed, registering no keys.
"""

import importlib.abc
import importlib.util
import os
import sys

_MODULE = "vllm.v1.unified_kv.archive"


class _PatchArchive(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _MODULE:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        exec_module = spec.loader.exec_module

        def patched(module):
            exec_module(module)
            plan = module.plan_restore_pages

            def plan_restore_pages(**kwargs):
                return plan(**kwargs)[1:]

            module.plan_restore_pages = plan_restore_pages

        spec.loader.exec_module = patched
        return spec


if (
    os.environ.get("UKV_INJECT_RESTORE_DROP") == "1"
    and os.environ.get("UNIFIED_KV_ROLE") == "consumer"
):
    sys.meta_path.insert(0, _PatchArchive())
