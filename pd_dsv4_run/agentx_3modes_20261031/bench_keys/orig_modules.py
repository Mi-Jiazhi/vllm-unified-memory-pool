"""Load the pre-change modules under alias names for old/new comparisons.

ORIG_DIR holds the original files at their repository paths (default: the
snapshot taken before the K1-K5 edits).
"""

import importlib.util
import os
import sys

ORIG_DIR = os.environ.get("KEYS_ORIG_DIR", "/tmp/keys_work/orig/ws")
ORIG_TREE = os.environ.get("KEYS_ORIG_TREE", "/tmp/keys_work/orig/tree")


def load(module: str, alias: str, root: str | None = None):
    path = os.path.join(root or ORIG_DIR, *module.split(".")) + ".py"
    if not os.path.exists(path):
        path = os.path.join(ORIG_TREE, *module.split(".")) + ".py"
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


_utils = None


def old_utils():
    global _utils
    if _utils is None:
        _utils = load("vllm.v1.core.kv_cache_utils", "orig_kv_cache_utils", ORIG_TREE)
    return _utils


def old_block_pool():
    mod = load("vllm.v1.core.block_pool", "orig_block_pool")
    mod.BlockHashListWithBlockSize = old_utils().BlockHashListWithBlockSize
    return mod


def old_coordinator(block_pool_module=None):
    """The original coordinator module; with ``block_pool_module`` its pools
    are built from that module's BlockPool."""
    mod = load("vllm.v1.core.kv_cache_coordinator", "orig_kv_cache_coordinator")
    mod.BlockHashListWithBlockSize = old_utils().BlockHashListWithBlockSize
    if block_pool_module is not None:
        mod.BlockPool = block_pool_module.BlockPool
        mod.BlockPoolNamespace = block_pool_module.BlockPoolNamespace
    return mod
