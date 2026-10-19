"""Diagnostics for MooncakeStoreConnector runs (T0 of the Mooncake plan).

Put this directory first on PYTHONPATH.

UKV_MC_LAYOUT=1   log every registered KV storage (shape, stride, layers,
                  inferred page size) and the KV cache groups, per rank.
UKV_MC_SHA=<dir>  append "op key sha256 nbytes unix_time" for every key put to
                  or got from the store to <dir>/tp<rank>_pid<pid>.tsv, so put
                  and get bytes can be compared per key afterwards.
UKV_MC_RANKSHA=1  with UKV_MC_SHA: every rank also logs "frame key sha" for
                  every key of each save request, not only its striped share,
                  so ranks can be compared per key (are pages replicated?).
"""

import bisect
import hashlib
import importlib.abc
import importlib.util
import os
import sys
import threading
import time

_MODULE = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker"
_LAYOUT = os.environ.get("UKV_MC_LAYOUT") == "1"
_SHA_DIR = os.environ.get("UKV_MC_SHA", "")


class _ShaStore:
    """Forwarding proxy that hashes the bytes of every put / successful get."""

    def __init__(self, store, regions, path):
        self._store = store
        self._regions = regions  # sorted [(base, end, uint8 view)]
        self._bases = [r[0] for r in regions]
        self._lock = threading.Lock()
        self._fh = open(path, "a", buffering=1)  # noqa: SIM115

    def __getattr__(self, name):
        return getattr(self._store, name)

    def _digest(self, addrs, sizes):
        h = hashlib.sha256()
        for addr, size in zip(addrs, sizes):
            i = bisect.bisect_right(self._bases, addr) - 1
            base, end, view = self._regions[i]
            assert base <= addr and addr + size <= end, (addr, size)
            h.update(view[addr - base : addr - base + size].cpu().numpy().tobytes())
        return h.hexdigest()

    def _log(self, op, keys, addrs, sizes, ok):
        now = time.time()
        lines = [
            f"{op}\t{k}\t{self._digest(a, s)}\t{sum(s)}\t{now:.6f}\n"
            for k, a, s, good in zip(keys, addrs, sizes, ok)
            if good
        ]
        with self._lock:
            self._fh.writelines(lines)

    def log_frames(self, req_meta, token_databases, lcm_block_size):
        if req_meta.current_event is not None:
            req_meta.current_event.synchronize()
        token_len = req_meta.token_len_chunk // lcm_block_size * lcm_block_size
        keys, addrs, sizes, pages = [], [], [], []
        for g_idx, db in enumerate(token_databases):
            for start, end, block_hash in db.process_tokens(
                token_len, req_meta.block_hashes
            ):
                addr, size, _ = db.prepare_value(start, end, req_meta.block_ids[g_idx])
                keys.append(db.key_for(block_hash))
                addrs.append(addr)
                sizes.append(size)
                # The group's own bytes; the frame tail is padding for groups
                # whose page is smaller than the largest group's.
                pages.append([min(size[0], self.group_page_bytes[g_idx])])
        ok = [True] * len(keys)
        self._log("frame", keys, addrs, sizes, ok)
        self._log("page", keys, addrs, pages, ok)

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, *args):
        self._log("put", keys, addrs, sizes, [True] * len(keys))
        return self._store.batch_put_from_multi_buffers(keys, addrs, sizes, *args)

    def batch_get_into_multi_buffers(self, keys, addrs, sizes, *args):
        res = self._store.batch_get_into_multi_buffers(keys, addrs, sizes, *args)
        self._log("get", keys, addrs, sizes, [v >= 0 for v in res])
        return res


def _patch(module):
    import torch

    from vllm.logger import init_logger

    logger = init_logger("vllm.ukv_mc_diag")
    original = module.MooncakeStoreWorker.register_kv_caches

    def register_kv_caches(self, kv_caches):
        num_blocks = self.cache_config.num_gpu_blocks
        by_storage = {}
        for name, value in kv_caches.items():
            tensor = value if isinstance(value, torch.Tensor) else value[0]
            storage = tensor.untyped_storage()
            by_storage.setdefault(storage.data_ptr(), []).append((name, tensor))
        regions = []
        for ptr, entries in sorted(by_storage.items()):
            name, tensor = entries[0]
            storage = tensor.untyped_storage()
            nbytes = storage.nbytes()
            if _LAYOUT:
                el = tensor.element_size()
                page = nbytes // num_blocks
                outer = [
                    d
                    for d in range(tensor.ndim)
                    if tensor.stride(d) * el > page
                ]
                offsets = sorted(
                    {t.data_ptr() - ptr for _, t in entries}
                )
                logger.info(
                    "MCDIAG storage rank=%d ptr=%#x nbytes=%d page=%d "
                    "num_blocks=%d layers=%d first=%s shape=%s stride=%s "
                    "dtype=%s storage_offset=%d outer_dims=%s "
                    "distinct_view_offsets=%s",
                    self.tp_rank,
                    ptr,
                    nbytes,
                    page,
                    num_blocks,
                    len(entries),
                    name,
                    tuple(tensor.shape),
                    tuple(tensor.stride()),
                    tensor.dtype,
                    tensor.storage_offset(),
                    outer,
                    offsets[:8] + (["..."] if len(offsets) > 8 else []),
                )
            view = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
                storage
            )
            regions.append((ptr, ptr + nbytes, view))
        if _LAYOUT:
            for g_idx, group in enumerate(self._kv_cache_groups):
                spec = group.kv_cache_spec
                logger.info(
                    "MCDIAG group rank=%d g=%d spec=%s block_size=%d "
                    "page_size_bytes=%s layers=%d first=%s",
                    self.tp_rank,
                    g_idx,
                    type(spec).__name__,
                    spec.block_size,
                    getattr(spec, "page_size_bytes", "?"),
                    len(group.layer_names),
                    group.layer_names[:2],
                )
        if _SHA_DIR:
            os.makedirs(_SHA_DIR, exist_ok=True)
            path = os.path.join(_SHA_DIR, f"tp{self.tp_rank}_pid{os.getpid()}.tsv")
            self.store = _ShaStore(self.store, regions, path)
            self.store.group_page_bytes = [
                g.kv_cache_spec.page_size_bytes for g in self._kv_cache_groups
            ]
        result = original(self, kv_caches)
        if _LAYOUT:
            db = self.token_dbs[0]
            logger.info(
                "MCDIAG registered rank=%d segments=%d block_len=%s put_step=%d "
                "key_tp_rank=%d lcm_block_size=%d",
                self.tp_rank,
                len(db.kv_caches_base_addr),
                sorted(set(db.block_len)),
                self.put_step,
                self.head_or_tp_rank,
                self.coord.lcm_block_size,
            )
        return result

    module.MooncakeStoreWorker.register_kv_caches = register_kv_caches

    if _SHA_DIR and os.environ.get("UKV_MC_RANKSHA") == "1":
        handle = module.KVCacheStoreSendingThread._handle_request

        def _handle_request(self, req_meta):
            if req_meta.req_id in self.stored_requests and isinstance(
                self.store, _ShaStore
            ):
                self.store.log_frames(
                    req_meta, self.token_databases, self.coord.lcm_block_size
                )
            return handle(self, req_meta)

        module.KVCacheStoreSendingThread._handle_request = _handle_request


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _MODULE:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        exec_module = spec.loader.exec_module

        def patched(module):
            exec_module(module)
            _patch(module)

        spec.loader.exec_module = patched
        return spec


if _LAYOUT or _SHA_DIR:
    sys.meta_path.insert(0, _Finder())
