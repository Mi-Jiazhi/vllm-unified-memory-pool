"""Diagnosis only: the consumer never registers archive source mirrors.

Put this directory on PYTHONPATH and set UKV_INJECT_NO_MIRROR=1 for one
launch. Restores then fail closed (no provenance), but the writeback path
keeps its deferred step-end retirement, which a registered mirror disables.
"""

import importlib.abc
import importlib.util
import os
import sys

_MODULE = "vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker"


class _PatchPullWorker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _MODULE:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        exec_module = spec.loader.exec_module

        def patched(module):
            exec_module(module)
            module.NixlPullConnectorWorker._track_archive_source = (
                lambda self, req_id, meta: None
            )

        spec.loader.exec_module = patched
        return spec


if (
    os.environ.get("UKV_INJECT_NO_MIRROR") == "1"
    and os.environ.get("UNIFIED_KV_ROLE") == "consumer"
):
    sys.meta_path.insert(0, _PatchPullWorker())
